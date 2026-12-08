"""
Stage 1: Anomaly Trigger
- Slide a 200ms window across the IMU stream.
- Extract cheap energy-based statistics per window (RMS, variance, peak-to-peak).
- Feed these to an Isolation Forest that flags windows as anomalous.
A flagged window is what opens the 3-second temporal buffer (Stage 2 territory).
"""

import numpy as np
from sklearn.ensemble import IsolationForest


def extract_window_features(window: np.ndarray) -> np.ndarray:
    """
    Compute the three cheap energy statistics for one window of samples.
    Returns a 1D array: [rms, variance, peak_to_peak]
    """
    rms = np.sqrt(np.mean(window ** 2))
    variance = np.var(window)
    peak_to_peak = np.max(window) - np.min(window)
    return np.array([rms, variance, peak_to_peak])


def rolling_window_features(signal_1d: np.ndarray, fs: float,
                             window_ms: float = 200, stride_ms: float = None) -> tuple:
    """
    Slide a window of length `window_ms` across signal_1d, extracting
    [rms, variance, peak_to_peak] from each window.

    stride_ms: how far to move the window each step. Defaults to window_ms
               (non-overlapping windows) if not given.

    Returns:
        features: shape (n_windows, 3)
        window_start_indices: shape (n_windows,) -- sample index each window starts at
                               (useful later for knowing WHEN an anomaly happened)
    """
    window_size = int((window_ms / 1000.0) * fs)
    stride = int(((stride_ms if stride_ms is not None else window_ms) / 1000.0) * fs)

    if window_size < 1 or stride < 1:
        raise ValueError("window_ms/stride_ms too small for the given fs.")

    n_samples = len(signal_1d)
    features = []
    starts = []

    start = 0
    while start + window_size <= n_samples:
        window = signal_1d[start:start + window_size]
        features.append(extract_window_features(window))
        starts.append(start)
        start += stride

    return np.array(features), np.array(starts)


class Stage1Trigger:
    """
    Wraps an IsolationForest trained on 'normal' (healthy, gust-free) window
    features. At inference time, call .predict() on new window features to
    get anomaly flags: -1 = anomaly (trigger), 1 = normal.
    """

    def __init__(self, contamination: float = 0.05, random_state: int = 42):
        # contamination = expected proportion of anomalous windows in training
        # data. 0.05 is a reasonable starting guess for mostly-healthy data;
        # tune this once you see real flag rates on your validation set.
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
        )
        self._is_fitted = False

    def fit(self, healthy_window_features: np.ndarray):
        """
        Train ONLY on windows you know are healthy/normal (no faults, no
        injected gusts). Isolation Forest learns what 'normal' looks like
        and flags anything that doesn't fit that pattern.
        """
        self.model.fit(healthy_window_features)
        self._is_fitted = True
        return self

    def predict(self, window_features: np.ndarray) -> np.ndarray:
        """Returns -1 for anomalous windows, 1 for normal windows."""
        if not self._is_fitted:
            raise RuntimeError("Call .fit() with healthy training data first.")
        return self.model.predict(window_features)

    def anomaly_score(self, window_features: np.ndarray) -> np.ndarray:
        """
        Lower (more negative) = more anomalous. Useful for plotting/debugging
        rather than just the binary -1/1 flag.
        """
        if not self._is_fitted:
            raise RuntimeError("Call .fit() with healthy training data first.")
        return self.model.decision_function(window_features)
