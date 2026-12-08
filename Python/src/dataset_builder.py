"""
Builds a flight index and a compact cache of the airborne accelerometer data.

Loading 130 MATLAB files (~4.5 GB) every run is slow, so ``build_cache`` reads
each file once, keeps only the airborne part of the six accelerometer channels
(float32), and stores everything in a single .npz file (~150-200 MB).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import load_airborne_accel, parse_filename_metadata

META_COLUMNS = ["filename", "fault_class", "severity", "speed_profile", "trajectory",
                "drone", "repeat", "duration_s", "full_duration_s", "mean_motor_cmd",
                "mean_range_m"]


def build_dataset_index(raw_data_dir) -> pd.DataFrame:
    """One row per .mat file with metadata parsed from the file name."""
    rows = []
    for f in sorted(Path(raw_data_dir).glob("*.mat")):
        meta = parse_filename_metadata(f.name)
        meta["filename"] = f.name
        meta["filepath"] = str(f)
        rows.append(meta)
    if not rows:
        raise FileNotFoundError(f"No .mat files found in {raw_data_dir}")
    return pd.DataFrame(rows)


def build_cache(raw_data_dir, cache_file, airborne_kwargs=None, verbose=True) -> Path:
    """Extract airborne accelerometer data for every flight into one .npz file."""
    airborne_kwargs = airborne_kwargs or {}
    index = build_dataset_index(raw_data_dir)
    arrays, meta_rows = [], []
    t_start = time.time()
    for i, row in index.iterrows():
        d = load_airborne_accel(row["filepath"], **airborne_kwargs)
        arrays.append(d["accel"])
        m = {k: row[k] for k in ["filename", "fault_class", "severity", "speed_profile",
                                 "trajectory", "drone", "repeat"]}
        m.update({k: d[k] for k in ["duration_s", "full_duration_s", "mean_motor_cmd",
                                    "mean_range_m"]})
        meta_rows.append(m)
        if verbose:
            print(f"[{i + 1:3d}/{len(index)}] {row['filename']:<28s} airborne "
                  f"{d['duration_s']:5.1f}s of {d['full_duration_s']:5.1f}s "
                  f"({time.time() - t_start:5.0f}s elapsed)", flush=True)

    offsets = np.concatenate([[0], np.cumsum([len(a) for a in arrays])]).astype(np.int64)
    meta = pd.DataFrame(meta_rows)
    cache_file = Path(cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file,
             accel=np.concatenate(arrays, axis=0),
             offsets=offsets,
             **{f"meta_{c}": np.array([str(v) for v in meta[c]], dtype="U") for c in META_COLUMNS})
    if verbose:
        print(f"Saved {cache_file} ({cache_file.stat().st_size / 1e6:.0f} MB)")
    return cache_file


def load_cache(cache_file) -> tuple:
    """
    Returns (meta_df, flights) where flights is a list of float32 arrays
    (N_i, 6) aligned with the rows of meta_df.
    """
    # allow_pickle only matters for caches written by an older version of
    # build_cache (string columns stored as objects); the file is our own.
    z = np.load(cache_file, allow_pickle=True)
    accel, offsets = z["accel"], z["offsets"]
    meta = pd.DataFrame({c: [str(v) for v in z[f"meta_{c}"]] for c in META_COLUMNS})
    for c in ["severity"]:
        meta[c] = meta[c].astype(int)
    for c in ["duration_s", "full_duration_s", "mean_motor_cmd", "mean_range_m"]:
        meta[c] = meta[c].astype(float)
    meta["repeat"] = meta["repeat"].replace("None", "")
    flights = [accel[offsets[i]:offsets[i + 1]] for i in range(len(meta))]
    meta["is_faulty"] = meta["fault_class"] != "F0"
    meta["n_samples"] = [len(f) for f in flights]
    return meta, flights
