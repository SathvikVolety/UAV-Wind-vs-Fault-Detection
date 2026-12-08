"""
Stage 2: Root-Cause Classification
- After Stage 1 fires, open a 3-second temporal buffer starting at the
  trigger point.
- Chop that buffer into small sub-windows and track how "energy"
  (variance) evolves over those 3 seconds.
- Extract two decay-shape features:
    Trend Slope of Variance (TS_sigma2) - is energy decaying or persisting?
    Recovery Ratio (R_rec)             - did it return close to baseline?
- Feed these to a Random Forest to classify:
    1 = Persistent Mechanical Fault
    2 = Transient Atmospheric Disturbance
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier


def extract_variance_timeseries(signal_1d: np.ndarray, fs: float,
                                 subwindow_ms: float = 200) -> np.ndarray:
    """
    Chop a signal segment into consecutive sub-windows and compute the
    variance of each. Returns a 1D array: one variance value per sub-window,
    in time order -- this is the "energy over time" trace we analyze for
    decay vs. persistence.
    """
    subwindow_size = int((subwindow_ms / 1000.0) * fs)
    n_samples = len(signal_1d)
    variances = []

    start = 0
    while start + subwindow_size <= n_samples:
        window = signal_1d[start:start + subwindow_size]
        variances.append(np.var(window))
        start += subwindow_size

    return np.array(variances)


def temporal_decay_features(variance_series: np.ndarray) -> dict:
    """
    Given a variance-over-time trace (from extract_variance_timeseries),
    compute the two headline Stage 2 features.

    Trend Slope (TS_sigma2): linear regression slope of variance vs. time
        index. Negative/steep-falling  -> energy is dying down (gust-like).
        Near-zero or positive          -> energy stays up or keeps building
                                           (fault-like, persistent).

    Recovery Ratio (R_rec): mean variance of the LAST third of the buffer
        divided by mean variance of the FIRST third. Close to 0 -> fully
        recovered (gust). Close to 1 (or above) -> never recovered
        (persistent fault).
    """
    n = len(variance_series)
    if n < 3:
        raise ValueError("Need at least 3 sub-windows to compute decay features.")

    # --- Trend slope: simple linear regression, variance ~ time_index ---
    time_idx = np.arange(n)
    slope, _ = np.polyfit(time_idx, variance_series, 1)

    # --- Recovery ratio: last third vs first third ---
    third = max(1, n // 3)
    first_third_mean = variance_series[:third].mean()
    last_third_mean = variance_series[-third:].mean()

    recovery_ratio = last_third_mean / first_third_mean if first_third_mean > 1e-12 else 0.0

    return {
        "trend_slope": slope,
        "recovery_ratio": recovery_ratio,
    }


def extract_stage2_features(signal_1d: np.ndarray, fs: float, trigger_idx: int,
                             buffer_duration_s: float = 3.0,
                             subwindow_ms: float = 200):
    """
    Convenience wrapper: given the FULL preprocessed signal and the sample
    index where Stage 1 triggered, extract the 3-second post-trigger buffer
    and compute its decay features in one call.

    Returns None if there isn't enough signal left after trigger_idx to
    fill a full buffer (e.g. trigger happened near the very end of a flight).
    """
    buffer_size = int(buffer_duration_s * fs)
    end_idx = trigger_idx + buffer_size

    if end_idx > len(signal_1d):
        return None

    buffer_signal = signal_1d[trigger_idx:end_idx]
    variance_series = extract_variance_timeseries(buffer_signal, fs, subwindow_ms)
    return temporal_decay_features(variance_series)


class Stage2Classifier:
    """
    Wraps a RandomForestClassifier trained on [trend_slope, recovery_ratio]
    (plus whatever other features you add later) to output the root-cause
    label: 1 = Persistent Mechanical Fault, 2 = Transient Atmospheric Disturbance.
    """

    def __init__(self, n_estimators: int = 100, random_state: int = 42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight="balanced",
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray):
        """X: shape (n_samples, n_features). y: labels (1 or 2)."""
        self.model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")
        return self.model.predict_proba(X)

    def feature_importances(self) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")
        return self.model.feature_importances_
