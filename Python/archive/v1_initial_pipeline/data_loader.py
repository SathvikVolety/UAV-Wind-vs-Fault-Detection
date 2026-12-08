"""
Loads DronePropA .mat flight files and extracts the dual-IMU tri-axial
acceleration + gyro streams used for fault/gust feature extraction.

Row mapping verified against the dataset authors' own MATLAB parsing
scripts (github.com/DrIsmailCode/DronePropA-Motion-Trajectories-Dataset)
and cross-checked empirically (Z-axis accel ~= 9.8 m/s^2 = gravity).
"""

import re
from pathlib import Path
import numpy as np
from scipy.io import loadmat

FS = 1000.0  # Hz, confirmed from timestamp row (dt = 0.001s exactly)

# 0-indexed row slices into QDrone_data
IMU0_GYRO_ROWS = slice(26, 29)   # rows 27-29 (1-indexed): gx, gy, gz  (rad/s)
IMU0_ACCEL_ROWS = slice(29, 32)  # rows 30-32: ax, ay, az              (m/s^2)
IMU1_GYRO_ROWS = slice(32, 35)   # rows 33-35: gx, gy, gz
IMU1_ACCEL_ROWS = slice(35, 38)  # rows 36-38: ax, ay, az


def load_droneprop_file(mat_path) -> dict:
    """
    Load one DronePropA .mat file and return the dual-IMU signals.

    Returns dict with keys:
        't'            : (N,) timestamps, seconds
        'imu0_gyro'    : (N, 3) rad/s  [gx, gy, gz]
        'imu0_accel'   : (N, 3) m/s^2  [ax, ay, az]  (gravity-inclusive)
        'imu1_gyro'    : (N, 3) rad/s
        'imu1_accel'   : (N, 3) m/s^2
        'fs'           : sample rate, Hz
    """
    mat = loadmat(str(mat_path))
    Q = mat["QDrone_data"]  # shape (56, N)

    t = Q[0, :]
    imu0_gyro = Q[IMU0_GYRO_ROWS, :].T    # -> (N, 3), time-major
    imu0_accel = Q[IMU0_ACCEL_ROWS, :].T
    imu1_gyro = Q[IMU1_GYRO_ROWS, :].T
    imu1_accel = Q[IMU1_ACCEL_ROWS, :].T

    return {
        "t": t,
        "imu0_gyro": imu0_gyro,
        "imu0_accel": imu0_accel,
        "imu1_gyro": imu1_gyro,
        "imu1_accel": imu1_accel,
        "fs": FS,
    }


def parse_filename_metadata(filename: str) -> dict:
    """
    Parse the dataset's filename convention into fault/severity/speed/
    trajectory/repeat metadata.

    Pattern examples seen in the dataset:
        F1_SV1_SP1_t1.mat                  (faulty, no repeats)
        F0_SV0_SP1_t4_D1_R1.mat            (healthy, drone D1, repeat R1)
        F0_SV0_SP1_t1_D2.mat               (healthy, drone D2, single run)

    Returns dict: fault_class, severity, speed_profile, trajectory,
                  drone (or None), repeat (or None)
    """
    name = Path(filename).stem

    fault = re.search(r"F(\d)", name)
    severity = re.search(r"SV(\d)", name)
    speed = re.search(r"SP(\d)", name)
    traj = re.search(r"t(\d)", name)
    drone = re.search(r"D(\d)", name)
    repeat = re.search(r"R(\d)", name)

    return {
        "fault_class": f"F{fault.group(1)}" if fault else None,
        "severity": int(severity.group(1)) if severity else None,
        "speed_profile": f"SP{speed.group(1)}" if speed else None,
        "trajectory": f"t{traj.group(1)}" if traj else None,
        "drone": f"D{drone.group(1)}" if drone else None,
        "repeat": f"R{repeat.group(1)}" if repeat else None,
    }
