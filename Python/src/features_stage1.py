"""
Stage 1 - lightweight anomaly trigger.

Every 100 ms a 200 ms window of all six accelerometer channels is summarised
by cheap statistics and scored by an Isolation Forest trained ONLY on healthy,
wind-free training flights. When the score exceeds a threshold calibrated for
a 1 % per-window false-alarm rate on held-out healthy flights, for
``debounce`` consecutive windows, an EVENT is opened and handed to Stage 2.

Feature sets (both evaluated, see results):
  "energy" (MAIN, = original proposal): log RMS, log variance, log peak-to-peak
           of the HF band + log RMS / peak-to-peak of the LF band, per channel.
  "full"   : energy + five scale-free shape statistics per channel (kurtosis,
           crest, zero-crossing rate, Hjorth mobility / complexity).
Finding: on DronePropA propeller faults change 5-250 Hz RMS by only
-34 % ... +32 %, so NO unsupervised trigger fires reliably on a faulty drone
(both variants flag faulty windows at ~1.5 %, close to the 1 % false-alarm
floor). The energy set detects wind disturbances far better than the full set
(the shape statistics dilute the energy change), so the original energy-only
design is kept as Stage 1 = DISTURBANCE detector.

Because faults are not "surprising" to Stage 1, Stage 2 is additionally
invoked by a periodic audit (every 5 s without a trigger): hybrid
event-driven + periodic monitoring. Stage 2 still runs far less often than a
classifier that evaluates every window.
"""

import numpy as np
from sklearn.ensemble import IsolationForest

from window_stats import frame, stage1_window_features

HF_CHANNEL_STATS = ["hf_log_rms", "hf_log_var", "hf_log_p2p", "hf_kurtosis", "hf_crest",
                    "hf_zcr", "hf_mobility", "hf_complexity"]
LF_CHANNEL_STATS = ["lf_log_rms", "lf_log_p2p"]
ENERGY_STATS = ["hf_log_rms", "hf_log_var", "hf_log_p2p", "lf_log_rms", "lf_log_p2p"]
# how many times the log reference scale must be subtracted (var = scale^2)
_LOG_SCALE_POWER = {"hf_log_rms": 1, "hf_log_var": 2, "hf_log_p2p": 1,
                    "lf_log_rms": 1, "lf_log_p2p": 1}


def compute_window_stats(dec: dict, fs: float, win_s: float = 0.2, hop_s: float = 0.1) -> dict:
    """
    Per-window statistics for one (decomposed, UNscaled) flight.
    Returns dict: stat name -> (n_windows, 6) array, plus 'starts' (sample idx)
    and 'win' (samples). Computed once per flight version and reused by every
    fold (global scaling is applied later as a subtraction in log space).
    """
    win, hop = int(win_s * fs), int(hop_s * fs)
    hf_w, starts = frame(dec["hf"], win, hop)
    lf_w, _ = frame(dec["lf"], win, hop)
    stats = stage1_window_features(hf_w, lf_w)
    stats = {k: v.astype(np.float32) for k, v in stats.items()}
    stats["starts"] = starts
    stats["win"] = win
    stats["hop"] = hop
    return stats


def normalised(stats: dict, name: str, log_scales: dict) -> np.ndarray:
    """Return a stat with the global healthy reference scale removed (log domain)."""
    x = stats[name]
    if name in _LOG_SCALE_POWER:
        band = name[:2]
        x = x - _LOG_SCALE_POWER[name] * log_scales[band][None, :]
    return x


def stage1_matrix(stats: dict, log_scales: dict, feature_set: str = "full") -> np.ndarray:
    """Feature matrix (n_windows, n_features) for the Isolation Forest."""
    names = ENERGY_STATS if feature_set == "energy" else HF_CHANNEL_STATS + LF_CHANNEL_STATS
    return np.hstack([normalised(stats, n, log_scales) for n in names]).astype(np.float32)


def stage1_feature_names(feature_set: str = "full", channels=None) -> list:
    channels = channels or [f"ch{i}" for i in range(6)]
    names = ENERGY_STATS if feature_set == "energy" else HF_CHANNEL_STATS + LF_CHANNEL_STATS
    return [f"{n}_{c}" for n in names for c in channels]


class Stage1Trigger:
    """Isolation Forest novelty detector with a calibrated threshold."""

    def __init__(self, target_far: float = 0.01, n_estimators: int = 100,
                 max_train: int = 30000, random_state: int = 42):
        self.target_far = target_far
        self.max_train = max_train
        self.random_state = random_state
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=256,
                                     contamination="auto", random_state=random_state, n_jobs=1)
        self.threshold_ = None

    def fit(self, X_fit: np.ndarray, X_calibration: np.ndarray):
        """
        X_fit: healthy wind-free windows used to learn "normal".
        X_calibration: healthy wind-free windows from OTHER flights, used to set
        the threshold so that only ``target_far`` of them would fire.
        """
        rng = np.random.default_rng(self.random_state)
        if len(X_fit) > self.max_train:
            X_fit = X_fit[rng.choice(len(X_fit), self.max_train, replace=False)]
        self.model.fit(X_fit)
        cal = self.score(X_calibration)
        self.threshold_ = float(np.quantile(cal, 1.0 - self.target_far))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Anomaly score: higher = more anomalous."""
        return -self.model.score_samples(X)

    def flags(self, X: np.ndarray) -> np.ndarray:
        return self.score(X) > self.threshold_


def detect_events(flags: np.ndarray, starts: np.ndarray, win: int, n_samples: int, fs: float,
                  pre_s: float = 2.0, buffer_s: float = 3.0, debounce: int = 2,
                  audit_s: float = 5.0) -> list:
    """
    Turn per-window anomaly flags into Stage 2 events (causal logic).

    * trigger: ``debounce`` consecutive anomalous windows; the event onset is the
      start of the first anomalous window (the disturbance start).
    * refractory: no new event until the current buffer has been filled.
    * audit: if no event happened for ``audit_s`` seconds, an audit event is
      opened anyway (set audit_s=None to disable).
    Returns a list of dicts {onset, triggered} with onset in samples; only events
    whose pre-window and buffer fit inside the flight are returned.
    """
    pre, buf = int(pre_s * fs), int(buffer_s * fs)
    events, run, busy_until = [], 0, -1
    last_event = 0
    audit = int(audit_s * fs) if audit_s else None
    for i, (f, s) in enumerate(zip(flags, starts)):
        run = run + 1 if f else 0
        now = s + win                               # time the window is complete
        if now < busy_until:
            continue
        onset = None
        if run >= debounce:
            onset, trig = int(starts[i - debounce + 1]), True
        elif audit is not None and now - last_event >= audit:
            onset, trig = int(now), False
        if onset is not None:
            if onset - pre >= 0 and onset + buf <= n_samples:
                events.append({"onset": onset, "triggered": trig})
            last_event = now
            busy_until = onset + buf
            run = 0
    return events
