"""
Scenario generation: every flight is used in several VERSIONS

    version 0            clean (as recorded indoors)
    version 1..K         the same flight with one random long wind episode

so the four evaluation scenarios are
    healthy clean | healthy + wind | faulty clean | faulty + wind.
The wind is injected into the RAW m/s^2 signal and every version then goes
through exactly the same preprocessing / feature extraction, so no model can
tell versions apart by processing artefacts.

For each version we keep only compact results (window statistics for the
proposed pipeline, window features for the baseline, wind ground truth), so
the whole study fits comfortably in memory.
"""

import time

import numpy as np

from baseline_paper import paper_features
from dryden_model import add_random_wind
from features_stage1 import compute_window_stats
from preprocessing import band_iqr, decompose

SEVERITIES = ["light", "moderate", "severe"]


def process_version(accel_raw: np.ndarray, cfg, wind_rng=None, severity=None) -> dict:
    fs = cfg.FS
    wind = None
    x = accel_raw
    if wind_rng is not None:
        x, info = add_random_wind(accel_raw, fs, wind_rng, severity=severity, cfg=cfg)
        off = int(cfg.FILTER_SETTLE_S * fs)          # express in post-settle sample indices
        wind = {"start": info["start"] - off, "end": info["end"] - off,
                "severity": info["severity"], "mean_wind_mps": info["mean_wind_mps"],
                "duration_s": info["duration_s"], "k_h": info["k_h"], "k_v": info["k_v"],
                "hf_mod": info["hf_mod"], "hf_noise": info["hf_noise"],
                "n_discrete_gusts": info["n_discrete_gusts"],
                "peak_load_index": float(info["load_index"].max())}
    dec = decompose(x, fs, cfg.HF_BAND, cfg.LF_BAND, cfg.HF_ORDER, cfg.LF_ORDER, cfg.FILTER_SETTLE_S)
    stats = compute_window_stats(dec, fs, cfg.STAGE1_WINDOW_S, cfg.STAGE1_HOP_S)
    Xb, starts_b = paper_features(x, fs, cfg.BASELINE_WINDOW_S, cfg.BASELINE_HOP_S, cfg.FILTER_SETTLE_S)
    return {
        "stats": stats,
        "n_samples": len(dec["hf"]),
        "iqr_hf": band_iqr(dec["hf"]),
        "iqr_lf": band_iqr(dec["lf"]),
        "baseline_X": Xb,
        "baseline_starts": starts_b,
        "baseline_win": int(cfg.BASELINE_WINDOW_S * fs),
        "wind": wind,
    }


def build_all_versions(meta, flights, cfg, n_wind_versions: int = 2, verbose: bool = True) -> list:
    """
    Returns a list of version dicts with keys: flight (row index in meta),
    version, is_windy, plus everything from process_version. Wind seeds are
    deterministic (cfg.SEED, flight, version) and severities are balanced.
    """
    versions = []
    t0 = time.time()
    for i, acc in enumerate(flights):
        for v in range(n_wind_versions + 1):
            if v == 0:
                out = process_version(acc, cfg)
            else:
                rng = np.random.default_rng([cfg.SEED, i, v])
                sev = SEVERITIES[(i * n_wind_versions + v - 1) % 3]
                out = process_version(acc, cfg, wind_rng=rng, severity=sev)
            out.update({"flight": i, "version": v, "is_windy": v > 0})
            versions.append(out)
        if verbose and (i + 1) % 10 == 0:
            print(f"  processed {i + 1}/{len(flights)} flights ({time.time() - t0:.0f}s)", flush=True)
    return versions
