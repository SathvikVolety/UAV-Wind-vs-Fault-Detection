"""
Walks the full DronePropA directory, loads every .mat file via
data_loader, and assembles a single labeled index + cache of arrays
for downstream feature extraction.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from data_loader import load_droneprop_file, parse_filename_metadata


def build_dataset_index(raw_data_dir) -> pd.DataFrame:
    """
    Scan raw_data_dir for .mat files and build a metadata table --
    one row per flight file, WITHOUT loading the actual signal arrays
    yet (that happens lazily per-file later, since 130 files loaded
    fully into RAM at once would be wasteful before you even need to).
    """
    raw_data_dir = Path(raw_data_dir)
    records = []

    for mat_file in sorted(raw_data_dir.glob("*.mat")):
        meta = parse_filename_metadata(mat_file.name)
        meta["filepath"] = str(mat_file)
        meta["filename"] = mat_file.name
        records.append(meta)

    df = pd.DataFrame(records)
    print(f"Indexed {len(df)} flight files")
    print(df["fault_class"].value_counts())
    return df


def load_all_signals(index_df: pd.DataFrame, imu: str = "imu0_accel") -> dict:
    """
    Actually load the chosen signal (default: IMU0 tri-axial accel) for
    every file in the index. Returns {filename: array of shape (N, 3)}.

    Call this only once you're ready to extract features -- it reads
    every .mat file into memory (130 files, ~35MB avg = a few GB total,
    fine for your machine's RAM but avoid calling it repeatedly).
    """
    signals = {}
    for _, row in index_df.iterrows():
        data = load_droneprop_file(row["filepath"])
        signals[row["filename"]] = data[imu]
    return signals
