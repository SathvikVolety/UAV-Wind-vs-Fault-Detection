"""
Stage 2 - temporal buffer + root-cause classifier.

When Stage 1 opens an event at sample ``onset`` the system uses
  * a PRE window  [onset - 2 s, onset)      - kept in a ring buffer (costs nothing)
  * a BUFFER      [onset, onset + B)        - B = 3 s by default (ablated 1-5 s)
and summarises how the vibration evolves. Output classes:
  1 = Persistent Mechanical Fault
  2 = Transient Disturbance (wind gust / manoeuvre, no fault)

Feature groups (all computed from the 200 ms window statistics of Stage 1,
so Stage 2 re-uses work that was already done):

A. Temporal decay (original proposal)
   ts_var_hf   Trend slope of the HF variance trace over the buffer, divided by
               its mean (relative change per second). < 0: decaying (transient).
   rrec_hf     Recovery ratio = mean variance of last third / first third.
   ts_var_lf, rrec_lf   same for the low-frequency (rigid-body) band.
B. Onset / persistence (buffer vs. pre-trigger reference)
   d_hf, d_lf  change of log-energy between buffer and pre window
   lvl_*       log-energy relative to the healthy reference (global scaler)
   cv_hf_buf   non-stationarity of the HF energy inside the buffer
C. Wind coupling
   corr_lf_hf  correlation of LF and HF energy traces: wind pushes the airframe
               (LF) AND loads the rotors (HF) at the same time; a fault does not
               touch the LF band.
D. Fault signature (shape, scale-free)
   mean kurtosis / crest / zero-crossing / Hjorth mobility / complexity per
   channel inside the buffer, plus their change vs. the pre window.
E. Per-channel energy distribution (which axis / IMU vibrates).
F. Context: was the event raised by a trigger or by the periodic audit, and
   the maximum Stage 1 score inside the buffer.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from features_stage1 import normalised

SHAPE = ["hf_kurtosis", "hf_crest", "hf_zcr", "hf_mobility", "hf_complexity"]
ORIGINAL_FEATURES = ["ts_var_hf", "rrec_hf"]
EPS = 1e-9


def _slope_per_s(y: np.ndarray, hop_s: float) -> float:
    t = np.arange(len(y)) * hop_s
    t = t - t.mean()
    return float(((y - y.mean()) @ t) / (t @ t + EPS))


def _recovery(v: np.ndarray) -> float:
    k = max(1, len(v) // 3)
    return float(v[-k:].mean() / (v[:k].mean() + EPS))


def event_features(stats: dict, log_scales: dict, onset: int, fs: float, pre_s: float,
                   buffer_s: float, triggered: bool, s1_scores: np.ndarray = None) -> dict:
    """Feature dictionary for one event (see module docstring)."""
    starts, win, hop = stats["starts"], stats["win"], stats["hop"]
    hop_s = hop / fs
    pre_idx = np.where((starts >= onset - int(pre_s * fs)) & (starts + win <= onset))[0]
    buf_idx = np.where((starts >= onset) & (starts + win <= onset + int(buffer_s * fs)))[0]
    if len(pre_idx) < 2 or len(buf_idx) < 3:
        return None

    hf = normalised(stats, "hf_log_rms", log_scales)      # (n, 6) log RMS / healthy reference
    lf = normalised(stats, "lf_log_rms", log_scales)
    hf_agg, lf_agg = hf.mean(axis=1), lf.mean(axis=1)      # channel-averaged log energy
    v_hf = np.exp(2 * hf).mean(axis=1)                     # variance trace (relative to healthy)
    v_lf = np.exp(2 * lf).mean(axis=1)

    vb_hf, vb_lf = v_hf[buf_idx], v_lf[buf_idx]
    f = {
        # A. temporal decay
        "ts_var_hf": _slope_per_s(vb_hf, hop_s) / (vb_hf.mean() + EPS),
        "rrec_hf": _recovery(vb_hf),
        "ts_var_lf": _slope_per_s(vb_lf, hop_s) / (vb_lf.mean() + EPS),
        "rrec_lf": _recovery(vb_lf),
        # B. onset / persistence
        "d_hf": float(hf_agg[buf_idx].mean() - hf_agg[pre_idx].mean()),
        "d_lf": float(lf_agg[buf_idx].mean() - lf_agg[pre_idx].mean()),
        "lvl_hf_pre": float(hf_agg[pre_idx].mean()),
        "lvl_hf_buf": float(hf_agg[buf_idx].mean()),
        "lvl_lf_pre": float(lf_agg[pre_idx].mean()),
        "lvl_lf_buf": float(lf_agg[buf_idx].mean()),
        "cv_hf_buf": float(vb_hf.std() / (vb_hf.mean() + EPS)),
    }
    # C. LF-HF coupling
    a, b = lf_agg[buf_idx], hf_agg[buf_idx]
    f["corr_lf_hf"] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-6 and b.std() > 1e-6 else 0.0
    # D. shape (per channel in buffer) and change vs pre
    for s in SHAPE:
        x = stats[s]
        buf_mean = x[buf_idx].mean(axis=0)
        for c in range(x.shape[1]):
            f[f"{s}_buf_ch{c}"] = float(buf_mean[c])
        f[f"{s}_change"] = float(buf_mean.mean() - x[pre_idx].mean())
    # E. per-channel energy distribution
    for c in range(hf.shape[1]):
        f[f"hf_log_rms_buf_ch{c}"] = float(hf[buf_idx, c].mean())
        f[f"lf_log_rms_buf_ch{c}"] = float(lf[buf_idx, c].mean())
    # F. context
    f["triggered"] = float(triggered)
    f["s1_score_max"] = float(s1_scores[buf_idx].max()) if s1_scores is not None else 0.0
    return f


class Stage2Classifier:
    """Random Forest root-cause classifier (1 = fault, 2 = transient)."""

    def __init__(self, feature_names: list, n_estimators: int = 200, random_state: int = 42):
        self.feature_names = list(feature_names)
        self.model = RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=2,
                                            max_features="sqrt", class_weight="balanced_subsample",
                                            random_state=random_state, n_jobs=-1)

    def _X(self, rows):
        if isinstance(rows, np.ndarray):
            return rows
        return np.array([[r[n] for n in self.feature_names] for r in rows], dtype=np.float32)

    def fit(self, rows, y):
        self.model.fit(self._X(rows), np.asarray(y))
        return self

    def predict(self, rows):
        return self.model.predict(self._X(rows))

    def predict_proba_fault(self, rows):
        proba = self.model.predict_proba(self._X(rows))
        return proba[:, list(self.model.classes_).index(1)] if 1 in self.model.classes_ else np.zeros(len(proba))

    def feature_importances(self) -> dict:
        return dict(sorted(zip(self.feature_names, self.model.feature_importances_),
                           key=lambda kv: -kv[1]))
