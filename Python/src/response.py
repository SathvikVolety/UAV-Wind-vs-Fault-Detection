"""
Response layer: what the drone DOES after the two-stage pipeline has decided.

    raw flight -> TwoStagePipeline (Stage 1 + Stage 2) -> one decision every event
               -> ResponseSystem:
                    1. confirmation   act only if 4 of the last 5 decisions say FAULT
                                      (one decision can be a false positive)
                    2. diagnosis      confirmed fault -> which fault + severity (Stage 3 RF)
                    3. wind estimate  transient in wind -> wind speed (RF regressor)
                    4. action         CONTINUE / WIND MODE / CONTINUE + MAINTENANCE FLAG /
                                      RETURN TO HOME / LAND NOW
                    5. mission check  in wind: will the drone still arrive on time?

States the drone moves through:
    NORMAL -> SUSPECT (1+ fault decision, not confirmed yet) -> CONFIRMED FAULT
    NORMAL -> WIND MODE (transient decision while the wind estimate is high) -> NORMAL
"""

import numpy as np
import pandas as pd

from features_stage1 import compute_window_stats, detect_events, stage1_matrix
from features_stage2 import event_features
from preprocessing import decompose

FAULT_NAMES = {"F1": "edge cut", "F2": "crack", "F3": "surface cut"}
ACTION_FOR_SEVERITY = {"1": "CONTINUE + MAINTENANCE FLAG", "2": "RETURN TO HOME", "3": "LAND NOW"}
WIND_MODE_MPS = 4.0        # estimated wind above this -> wind mode (moderate or stronger)


class ResponseSystem:
    def __init__(self, pipe, ext: dict, cfg):
        self.pipe, self.cfg = pipe, cfg
        self.type_m, self.sev_m, self.wind_m = ext["fault_type"], ext["severity"], ext["wind_speed"]
        self.k, self.n = ext.get("confirm_k", 4), ext.get("confirm_n", 5)
        self.cols = ext["feature_names"]

    def _events(self, raw):
        c, p = self.cfg, self.pipe
        dec = decompose(raw, c.FS, c.HF_BAND, c.LF_BAND, c.HF_ORDER, c.LF_ORDER, c.FILTER_SETTLE_S)
        st = compute_window_stats(dec, c.FS, c.STAGE1_WINDOW_S, c.STAGE1_HOP_S)
        s1 = p.stage1.score(stage1_matrix(st, p.log_scales, p.stage1_set))
        evs = detect_events(s1 > p.stage1.threshold_, st["starts"], st["win"], len(dec["hf"]), c.FS,
                            c.STAGE2_PRE_S, c.STAGE2_BUFFER_S, c.STAGE1_DEBOUNCE, p.audit_s)
        rows, X = [], []
        for e in evs:
            f = event_features(st, p.log_scales, e["onset"], c.FS, c.STAGE2_PRE_S, c.STAGE2_BUFFER_S,
                               e["triggered"], s1_scores=s1)
            if f is None:
                continue
            X.append([f[n] for n in self.cols])
            # times on the raw-signal clock (filter settle offset added back)
            rows.append({"time_s": (e["onset"] + dec["offset"]) / c.FS + c.STAGE2_BUFFER_S,
                         "triggered": bool(e["triggered"])})
        return pd.DataFrame(rows), np.array(X, dtype=np.float32), s1, st["starts"] / c.FS + c.FILTER_SETTLE_S

    def process_flight(self, raw, mission=None):
        ev, X, s1, s1_t = self._events(raw)
        if len(ev) == 0:
            return {"timeline": ev, "action": "CONTINUE", "summary": "no events"}
        ev["p_fault"] = self.pipe.stage2.predict_proba_fault(X)
        ev["fault"] = ev["p_fault"] >= self.pipe.tau
        ev["wind_mps"] = np.clip(self.wind_m.predict(X), 0, None)
        states, confirmed_at, recent = [], None, []
        for j, r in ev.iterrows():
            recent = (recent + [bool(r.fault)])[-self.n:]
            if confirmed_at is None and sum(recent) >= self.k:
                confirmed_at = j
            if confirmed_at is not None:
                states.append("CONFIRMED FAULT")
            elif r.fault:
                states.append("SUSPECT (not confirmed)")
            elif r.wind_mps >= WIND_MODE_MPS:
                states.append("WIND MODE")
            else:
                states.append("NORMAL")
        ev["state"] = states
        out = {"timeline": ev, "s1_score": s1, "s1_time": s1_t, "s1_threshold": self.pipe.stage1.threshold_,
               "tau": self.pipe.tau}
        if confirmed_at is not None:
            fault_rows = X[ev.index[ev.fault]]
            ftype = pd.Series(self.type_m.predict(fault_rows)).value_counts().index[0]
            sev = pd.Series(self.sev_m.predict(fault_rows)).value_counts().index[0]
            out.update({"action": ACTION_FOR_SEVERITY[str(sev)], "fault_type": FAULT_NAMES.get(ftype, ftype),
                        "severity": int(sev), "confirmed_at_s": float(ev.time_s[confirmed_at]),
                        "summary": f"fault confirmed at {ev.time_s[confirmed_at]:.0f} s "
                                   f"({self.k} of last {self.n} decisions): {FAULT_NAMES.get(ftype, ftype)}, "
                                   f"severity {sev} -> {ACTION_FOR_SEVERITY[str(sev)]}"})
        else:
            n_sus = int(ev.fault.sum())
            wind_rows = ev[ev.state == "WIND MODE"]
            act = "WIND MODE, then CONTINUE" if len(wind_rows) else "CONTINUE"
            out.update({"action": act, "summary": f"no fault confirmed ({n_sus} single fault decisions "
                                                  f"were treated as possible false positives) -> {act}"})
            if len(wind_rows):
                out["wind_estimate_mps"] = float(wind_rows.wind_mps.max())
        if mission is not None and "wind_estimate_mps" in out:
            out["mission"] = mission_check(out["wind_estimate_mps"], **mission)
        return out


def mission_check(wind_mps, distance_m, deadline_s, cruise_mps, max_mps):
    """Worst case: the estimated wind blows straight against the drone (headwind)."""
    gs = cruise_mps - wind_mps
    eta = distance_m / gs if gs > 0.2 else float("inf")
    r = {"wind_mps": wind_mps, "ground_speed_mps": gs, "eta_s": eta, "deadline_s": deadline_s}
    if eta <= deadline_s:
        r["decision"] = f"on time at cruise speed (ETA {eta:.0f} s <= {deadline_s:.0f} s)"
    else:
        need = distance_m / deadline_s + wind_mps
        if need <= max_mps:
            r["decision"] = (f"late at cruise speed (ETA {eta:.0f} s); raise airspeed to {need:.1f} m/s "
                             f"to arrive by {deadline_s:.0f} s")
        else:
            r["decision"] = (f"cannot arrive by {deadline_s:.0f} s even at max {max_mps:.1f} m/s "
                             f"-> report delay / replan")
    return r
