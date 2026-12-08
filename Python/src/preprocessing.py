"""
Preprocessing.

Old version (removed, kept in archive/): zero-phase 5-250 Hz band-pass followed
by PER-FLIGHT median/IQR scaling of the Z axis only. Problems:
  * per-flight scaling uses statistics of the whole flight -> not possible in
    real time, and it rescales a faulty or windy flight by its OWN abnormal
    statistics, partly hiding the abnormality;
  * zero-phase filtering (filtfilt) needs future samples -> not real-time;
  * gravity/rigid-body information below 5 Hz (where wind acts) was thrown away;
  * only one of six accelerometer channels was used.

New version:
  1. All 6 accelerometer channels (2 IMUs x 3 axes), airborne segment only.
  2. Causal (online-capable) Butterworth filters, two bands:
       HF 5-250 Hz  : structural vibration (propeller / motor signature)
       LF 0.3-5 Hz  : rigid-body motion and aerodynamic forcing (wind signature)
     The first second after filtering is dropped (filter settling).
  3. GlobalRobustScaler: per channel and band, scale = median over HEALTHY
     TRAINING flights of the band IQR (the reference paper's median/IQR idea,
     but with a fixed healthy reference learned only from training data, so
     it is leakage-free, usable online, and does not hide faults or wind).
"""

import numpy as np
from scipy import signal as sps

_SOS = {}


def _sos(kind: str, fs: float, band: tuple, order: int):
    key = (kind, fs, band, order)
    if key not in _SOS:
        _SOS[key] = sps.butter(order, band, btype="band", fs=fs, output="sos")
    return _SOS[key]


def decompose(accel_raw: np.ndarray, fs: float, hf_band=(5.0, 250.0), lf_band=(0.3, 5.0),
              hf_order: int = 4, lf_order: int = 2, settle_s: float = 1.0) -> dict:
    """
    Split raw (N, 6) accelerometer data into causal HF and LF bands.
    Returns {"hf": (M, 6) float32, "lf": (M, 6) float32, "offset": settle samples}
    where M = N - settle samples (the first ``settle_s`` seconds are dropped).
    """
    x = np.asarray(accel_raw, dtype=np.float64)
    x = x - x[:1]                          # remove initial offset -> smaller filter start transient
    hf = sps.sosfilt(_sos("hf", fs, tuple(hf_band), hf_order), x, axis=0)
    lf = sps.sosfilt(_sos("lf", fs, tuple(lf_band), lf_order), x, axis=0)
    k = int(settle_s * fs)
    return {"hf": hf[k:].astype(np.float32), "lf": lf[k:].astype(np.float32), "offset": k}


def band_iqr(x: np.ndarray) -> np.ndarray:
    q1, q3 = np.percentile(x, [25, 75], axis=0)
    return np.maximum(q3 - q1, 1e-9)


class GlobalRobustScaler:
    """
    Per-channel, per-band robust scale learned from healthy training flights.

    fit(): for every healthy training flight compute the IQR of each band and
    channel, then take the median across flights -> one reference scale per
    (band, channel). Band-passed signals are zero-mean, so only the scale is used.
    """

    def __init__(self):
        self.scale_ = None

    def fit(self, decomposed_list: list):
        iqr_hf = np.stack([band_iqr(d["hf"]) for d in decomposed_list])
        iqr_lf = np.stack([band_iqr(d["lf"]) for d in decomposed_list])
        self.scale_ = {"hf": np.median(iqr_hf, axis=0), "lf": np.median(iqr_lf, axis=0)}
        return self

    def fit_from_iqrs(self, iqr_hf: np.ndarray, iqr_lf: np.ndarray):
        """Same as fit() when per-flight IQRs were already computed (fast path)."""
        self.scale_ = {"hf": np.median(iqr_hf, axis=0), "lf": np.median(iqr_lf, axis=0)}
        return self

    def transform(self, decomposed: dict) -> dict:
        return {"hf": decomposed["hf"] / self.scale_["hf"],
                "lf": decomposed["lf"] / self.scale_["lf"],
                "offset": decomposed.get("offset", 0)}

    def log_scale(self, band: str) -> np.ndarray:
        """log of the reference scale (used to normalise log-energy features)."""
        return np.log(self.scale_[band])


# ---------------------------------------------------------------------------
# Reference-paper preprocessing (used only by the re-implemented baseline)
# ---------------------------------------------------------------------------
def paper_preprocess(accel_raw: np.ndarray, fs: float, band=(5.0, 250.0), order: int = 5) -> np.ndarray:
    """
    Faithful to the reference paper (Sect. 2.2): de-meaned, 5th-order zero-phase
    Butterworth 5-250 Hz band-pass, then per-flight robust scaling
    z = (x - median) / IQR. Offline (uses the whole flight).
    """
    x = np.asarray(accel_raw, dtype=np.float64)
    x = x - x.mean(axis=0)
    y = sps.sosfiltfilt(_sos("paper", fs, tuple(band), order), x, axis=0)
    med = np.median(y, axis=0)
    return ((y - med) / band_iqr(y)).astype(np.float32)
