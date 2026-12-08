"""
Step 0 of the pipeline: extract the airborne accelerometer data of all 130
DronePropA flights into one compact cache file (Python/data_cache/*.npz).

Run once:   python build_cache.py
Takes ~2-5 minutes; everything else reads the cache instead of the .mat files.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import config                              # noqa: E402
from dataset_builder import build_cache    # noqa: E402

if __name__ == "__main__":
    config.ensure_dirs()
    build_cache(
        config.RAW_DATA_DIR,
        config.CACHE_FILE,
        airborne_kwargs=dict(range_min=config.AIRBORNE_RANGE_MIN_M,
                             motor_min=config.AIRBORNE_MOTOR_MIN,
                             trim_s=config.AIRBORNE_TRIM_S),
    )
