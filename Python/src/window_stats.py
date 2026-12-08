"""
Vectorised time-domain window statistics (no Python loops over windows).

All functions take an array of windows with shape (n_windows, n_channels, win)
and return (n_windows, n_channels). The definitions follow Table 2 of the
reference paper (Mohammed et al., Aerospace Systems 2026).
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPS = 1e-12


def frame(x: np.ndarray, win: int, hop: int) -> tuple:
    """(N, C) signal -> (n_windows, C, win) view, plus window start indices."""
    if len(x) < win:
        return np.empty((0, x.shape[1], win), dtype=x.dtype), np.empty(0, dtype=int)
    v = sliding_window_view(x, win, axis=0)[::hop]          # (n, C, win)
    starts = np.arange(v.shape[0]) * hop
    return v, starts


# --- energy -----------------------------------------------------------------
def rms(w):        return np.sqrt(np.mean(np.square(w, dtype=np.float64), axis=-1))
def variance(w):   return np.var(w, axis=-1, dtype=np.float64)
def p2p(w):        return np.ptp(w, axis=-1).astype(np.float64)
def max_abs(w):    return np.max(np.abs(w), axis=-1).astype(np.float64)
def mean_abs(w):   return np.mean(np.abs(w), axis=-1, dtype=np.float64)


# --- shape ------------------------------------------------------------------
def _central_moments(w):
    w = w.astype(np.float64)
    m = w.mean(axis=-1, keepdims=True)
    d = w - m
    m2 = np.mean(d ** 2, axis=-1)
    m3 = np.mean(d ** 3, axis=-1)
    m4 = np.mean(d ** 4, axis=-1)
    return m2, m3, m4


def skewness(w):
    m2, m3, _ = _central_moments(w)
    return m3 / (m2 ** 1.5 + EPS)


def kurtosis(w):
    """Pearson kurtosis (Gaussian = 3)."""
    m2, _, m4 = _central_moments(w)
    return m4 / (m2 ** 2 + EPS)


def crest_factor(w):     return max_abs(w) / (rms(w) + EPS)
def impulse_factor(w):   return max_abs(w) / (mean_abs(w) + EPS)
def shape_factor(w):     return rms(w) / (mean_abs(w) + EPS)


def clearance_factor(w):
    return max_abs(w) / (np.mean(np.sqrt(np.abs(w)), axis=-1, dtype=np.float64) ** 2 + EPS)


def zero_crossing_rate(w):
    s = np.signbit(w)
    return np.mean(s[..., 1:] != s[..., :-1], axis=-1).astype(np.float64)


def peak_count_rate(w):
    c = w[..., 1:-1]
    return np.mean((c > w[..., :-2]) & (c > w[..., 2:]), axis=-1).astype(np.float64)


def mean_abs_derivative(w):
    return np.mean(np.abs(np.diff(w, axis=-1)), axis=-1, dtype=np.float64)


def curve_length(w):
    d = np.diff(w, axis=-1).astype(np.float64)
    return np.mean(np.sqrt(1.0 + d ** 2), axis=-1)          # per-sample (length independent)


def hjorth(w):
    """(mobility, complexity) - time-domain proxies for mean frequency and bandwidth."""
    w = w.astype(np.float64)
    d1 = np.diff(w, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = w.var(axis=-1), d1.var(axis=-1), d2.var(axis=-1)
    mob = np.sqrt(v1 / (v0 + EPS))
    mob_d = np.sqrt(v2 / (v1 + EPS))
    return mob, mob_d / (mob + EPS)


def energy_entropy(w):
    e = np.square(w, dtype=np.float64)
    p = e / (e.sum(axis=-1, keepdims=True) + EPS)
    return -np.sum(p * np.log2(p + EPS), axis=-1) / np.log2(w.shape[-1])   # normalised 0..1


def trend(w):
    """Least-squares slope (per sample) and R^2 of the window against time."""
    w = w.astype(np.float64)
    n = w.shape[-1]
    t = np.arange(n, dtype=np.float64)
    t = t - t.mean()
    y = w - w.mean(axis=-1, keepdims=True)
    slope = (y @ t) / (t @ t)
    ss_tot = np.sum(y ** 2, axis=-1) + EPS
    ss_res = np.sum((y - slope[..., None] * t) ** 2, axis=-1)
    return slope, 1.0 - ss_res / ss_tot


# ---------------------------------------------------------------------------
# Feature groups
# ---------------------------------------------------------------------------
STAGE1_HF_ENERGY = ["log_rms", "log_var", "log_p2p"]
STAGE1_HF_SHAPE = ["kurtosis", "crest", "zcr", "mobility", "complexity"]
STAGE1_LF_ENERGY = ["log_rms", "log_p2p"]


def stage1_window_features(hf_w: np.ndarray, lf_w: np.ndarray) -> dict:
    """Per-window, per-channel statistics used by Stage 1 and the Stage 2 traces."""
    mob, comp = hjorth(hf_w)
    r = rms(hf_w)
    return {
        "hf_log_rms": np.log(r + EPS),
        "hf_log_var": np.log(variance(hf_w) + EPS),
        "hf_log_p2p": np.log(p2p(hf_w) + EPS),
        "hf_kurtosis": kurtosis(hf_w),
        "hf_crest": max_abs(hf_w) / (r + EPS),
        "hf_zcr": zero_crossing_rate(hf_w),
        "hf_mobility": mob,
        "hf_complexity": comp,
        "lf_log_rms": np.log(rms(lf_w) + EPS),
        "lf_log_p2p": np.log(p2p(lf_w) + EPS),
    }


PAPER_FEATURES = ["mean", "variance", "std", "skewness", "kurtosis", "rms", "peak", "p2p",
                  "crest", "impulse", "shape", "clearance", "zero_cross", "peak_count",
                  "mad", "curve_length", "mobility", "complexity", "energy_entropy",
                  "trend_slope", "trend_r2"]


def paper_window_features(w: np.ndarray) -> np.ndarray:
    """21 distinct time-domain descriptors of the reference paper's Table 2 -> (n, C, 21)."""
    w64 = w.astype(np.float64)
    m2, m3, m4 = _central_moments(w64)
    r = rms(w64)
    ma = max_abs(w64)
    mab = mean_abs(w64)
    mob, comp = hjorth(w64)
    slope, r2 = trend(w64)
    feats = [w64.mean(axis=-1), m2, np.sqrt(m2), m3 / (m2 ** 1.5 + EPS), m4 / (m2 ** 2 + EPS),
             r, ma, p2p(w64), ma / (r + EPS), ma / (mab + EPS), r / (mab + EPS),
             clearance_factor(w64), zero_crossing_rate(w64), peak_count_rate(w64),
             mean_abs_derivative(w64), curve_length(w64), mob, comp, energy_entropy(w64),
             slope, r2]
    return np.stack(feats, axis=-1)
