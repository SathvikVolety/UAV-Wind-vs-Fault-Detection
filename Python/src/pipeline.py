"""
TwoStagePipeline - the complete deployable system in one object.

    raw accelerometers (N, 6), m/s^2
        -> causal band split (HF 5-250 Hz, LF 0.3-5 Hz)         preprocessing.decompose
        -> 200 ms window statistics every 100 ms                  features_stage1
        -> Stage 1 Isolation Forest (energy)  -> disturbance flags
        -> events: trigger (2 consecutive flags) or 5 s audit     features_stage1.detect_events
        -> Stage 2: 2 s pre-window + 3 s buffer features          features_stage2
        -> Random Forest -> P(fault) -> decision (tuned threshold)
        -> flight verdict: FAULT if > 50 % of events say fault

Everything is causal, so running it over a recorded flight gives exactly the
decisions an on-board implementation would give, each one available
``buffer_s`` seconds after its event onset.
"""

import numpy as np
import pandas as pd

from evaluation import _stage2_fit_predict, build_events, fit_scaler
from features_stage1 import Stage1Trigger, compute_window_stats, detect_events, stage1_matrix
from features_stage2 import Stage2Classifier, event_features
from preprocessing import GlobalRobustScaler, decompose


class TwoStagePipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.scaler = None
        self.log_scales = None
        self.stage1 = None
        self.stage2 = None
        self.tau = 0.5
        self.stage1_set = "energy"

    # ------------------------------------------------------------------ fit
    def fit(self, meta, versions, train_flights, audit_s=5.0, verbose=True):
        """Fit on pre-processed flight versions (see scenarios.build_all_versions)."""
        cfg = self.cfg
        train_flights = set(train_flights)
        healthy = [i for i in train_flights if not meta.loc[i, "is_faulty"]]
        self.scaler, self.log_scales = fit_scaler(versions, healthy)
        rng = np.random.default_rng(cfg.SEED)
        from evaluation import fit_stage1
        self.stage1 = fit_stage1(versions, healthy, self.log_scales, cfg, self.stage1_set, rng)
        idx = [k for k, v in enumerate(versions) if v["flight"] in train_flights]
        scores = {k: self.stage1.score(stage1_matrix(versions[k]["stats"], self.log_scales,
                                                     self.stage1_set)) for k in idx}
        ev = build_events(versions, idx, scores, self.stage1, self.log_scales, meta, cfg,
                          cfg.STAGE2_BUFFER_S, audit_s)
        self.feature_names = [c for c in ev.columns if not c.startswith("_")]
        self.stage2, _, self.tau = _stage2_fit_predict(ev, ev.iloc[:0], self.feature_names, meta, cfg)
        self.audit_s = audit_s
        if verbose:
            print(f"Pipeline fitted: {len(ev)} training events, Stage 1 threshold "
                  f"{self.stage1.threshold_:.3f}, Stage 2 threshold tau={self.tau:.2f}")
        return self

    # -------------------------------------------------------------- inference
    def process_flight(self, accel_raw: np.ndarray) -> dict:
        """Run the full chain on one raw flight (N, 6) in m/s^2."""
        cfg = self.cfg
        fs = cfg.FS
        dec = decompose(accel_raw, fs, cfg.HF_BAND, cfg.LF_BAND, cfg.HF_ORDER, cfg.LF_ORDER,
                        cfg.FILTER_SETTLE_S)
        stats = compute_window_stats(dec, fs, cfg.STAGE1_WINDOW_S, cfg.STAGE1_HOP_S)
        s1 = self.stage1.score(stage1_matrix(stats, self.log_scales, self.stage1_set))
        flags = s1 > self.stage1.threshold_
        events = detect_events(flags, stats["starts"], stats["win"], len(dec["hf"]), fs,
                               cfg.STAGE2_PRE_S, cfg.STAGE2_BUFFER_S, cfg.STAGE1_DEBOUNCE,
                               self.audit_s)
        rows = []
        for e in events:
            f = event_features(stats, self.log_scales, e["onset"], fs, cfg.STAGE2_PRE_S,
                               cfg.STAGE2_BUFFER_S, e["triggered"], s1_scores=s1)
            if f is None:
                continue
            p = float(self.stage2.predict_proba_fault(
                np.array([[f[n] for n in self.feature_names]], dtype=np.float32))[0])
            rows.append({"onset_s": e["onset"] / fs, "decision_time_s": e["onset"] / fs + cfg.STAGE2_BUFFER_S,
                         "triggered": e["triggered"], "p_fault": p, "fault": p >= self.tau})
        ev = pd.DataFrame(rows)
        frac = float(ev["fault"].mean()) if len(ev) else 0.0
        return {"hf": dec["hf"], "lf": dec["lf"], "window_starts_s": stats["starts"] / fs,
                "stage1_score": s1, "stage1_flags": flags, "stage1_threshold": self.stage1.threshold_,
                "events": ev, "fault_fraction": frac,
                "verdict": "FAULT" if frac > cfg.FLIGHT_FAULT_VOTE else "NO FAULT"}

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        return {"scale": self.scaler.scale_, "stage1_model": self.stage1.model,
                "stage1_threshold": self.stage1.threshold_, "stage2_model": self.stage2.model,
                "feature_names": self.feature_names, "tau": self.tau, "audit_s": self.audit_s,
                "stage1_set": self.stage1_set}

    @classmethod
    def from_dict(cls, d, cfg):
        p = cls(cfg)
        p.scaler = GlobalRobustScaler()
        p.scaler.scale_ = d["scale"]
        p.log_scales = {"hf": np.log(d["scale"]["hf"]), "lf": np.log(d["scale"]["lf"])}
        p.stage1 = Stage1Trigger()
        p.stage1.model, p.stage1.threshold_ = d["stage1_model"], d["stage1_threshold"]
        p.feature_names = d["feature_names"]
        p.stage2 = Stage2Classifier(p.feature_names)
        p.stage2.model = d["stage2_model"]
        p.tau, p.audit_s, p.stage1_set = d["tau"], d["audit_s"], d["stage1_set"]
        return p
