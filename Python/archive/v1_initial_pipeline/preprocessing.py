"""
Signal preprocessing pipeline, matching the baseline paper's Sect. 2.2:
- 5th-order zero-phase Butterworth bandpass (5-250 Hz)
- Trajectory-aware robust scaling using per-trajectory median and IQR
"""

import numpy as np
from scipy import signal


def bandpass_filter(x: np.ndarray, fs: float, low: float = 5.0,
                     high: float = 250.0, order: int = 5) -> np.ndarray:
    """
    Zero-phase Butterworth bandpass filter (filtfilt avoids phase distortion,
    matching the paper's stated approach).
    """
    nyq = 0.5 * fs
    b, a = signal.butter(order, [low / nyq, high / nyq], btype="band")
    return signal.filtfilt(b, a, x)


def trajectory_robust_scale(x: np.ndarray) -> np.ndarray:
    """
    Trajectory-aware robust scaling (paper Eq. 1):
    z = (x - median) / IQR
    Applied per-trajectory so that speed/environment differences between
    flight paths don't bias the fault-indicative features.
    """
    median = np.median(x)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    if iqr == 0:
        iqr = 1e-8  # avoid divide-by-zero on a degenerate/flat segment
    return (x - median) / iqr


def preprocess_signal(x: np.ndarray, fs: float = 1000.0) -> np.ndarray:
    """Convenience wrapper: bandpass filter, then robust-scale."""
    filtered = bandpass_filter(x, fs)
    return trajectory_robust_scale(filtered)