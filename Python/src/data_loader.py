"""
DronePropA loader.

Each .mat file is one flight recorded on a Quanser QDrone2. The variable
``QDrone_data`` is a (56, N) matrix: channels are ROWS, time is COLUMNS.
Row layout (1-indexed, from the dataset authors' MATLAB script
plot_daq_qdrone2.m, cross-checked empirically on the data):

    1        timestamp (s)                 -> dt = 1 ms exactly (1 kHz)
    2-10     IMU_0 body-frame estimates (orientation, rate, angular accel)
    11-19    IMU_1 body-frame estimates
    20-23    motor commands (4 motors, 0..1)
    24       battery voltage
    25       electronics current
    26       motor current
    27-29    IMU_0 gyroscope x, y, z      (rad/s)
    30-32    IMU_0 accelerometer x, y, z  (m/s^2, gravity included; z mean ~ 9.8)
    33-35    IMU_1 gyroscope x, y, z
    36-38    IMU_1 accelerometer x, y, z
    39-45    optical flow
    46       downward range sensor (m)    -> used to detect the airborne phase
    47-54    telemetry
    55-56    timing

Only the six accelerometer channels are used for modelling (the reference
paper uses accelerometers only). Gyroscopes are deliberately NOT used,
because the synthetic wind model perturbs accelerations only; using an
unperturbed gyro next to a perturbed accelerometer would let a classifier
detect the *simulation* instead of the physics.
"""

import re
from pathlib import Path

import numpy as np
from scipy.io import loadmat

FS = 1000.0

ROW_TIME = 0
ROWS_MOTOR = slice(19, 23)
ROWS_IMU0_GYRO = slice(26, 29)
ROWS_IMU0_ACCEL = slice(29, 32)
ROWS_IMU1_GYRO = slice(32, 35)
ROWS_IMU1_ACCEL = slice(35, 38)
ROW_RANGE = 45


def load_droneprop_file(mat_path) -> dict:
    """Load one flight and return time, accelerometers, gyros, motor command and range."""
    mat = loadmat(str(mat_path))
    Q = mat["QDrone_data"]
    return {
        "t": Q[ROW_TIME, :],
        "imu0_accel": Q[ROWS_IMU0_ACCEL, :].T,     # (N, 3)
        "imu1_accel": Q[ROWS_IMU1_ACCEL, :].T,     # (N, 3)
        "imu0_gyro": Q[ROWS_IMU0_GYRO, :].T,
        "imu1_gyro": Q[ROWS_IMU1_GYRO, :].T,
        "motor_cmd": Q[ROWS_MOTOR, :].T,           # (N, 4)
        "range_m": Q[ROW_RANGE, :],
        "fs": FS,
    }


def _moving_average(x: np.ndarray, n: int) -> np.ndarray:
    """Centered moving average (length-preserving) using a cumulative sum."""
    n = max(1, int(n))
    c = np.cumsum(np.insert(x.astype(np.float64), 0, 0.0))
    out = (c[n:] - c[:-n]) / n
    pad_left = (n - 1) // 2
    pad_right = len(x) - len(out) - pad_left
    return np.concatenate([np.full(pad_left, out[0]), out, np.full(pad_right, out[-1])])


def detect_airborne_segment(range_m: np.ndarray, motor_cmd: np.ndarray, fs: float = FS,
                            range_min: float = 0.12, motor_min: float = 0.35,
                            trim_s: float = 1.0) -> tuple:
    """
    Return (start_idx, end_idx) of the longest contiguous airborne phase.

    Airborne = smoothed range sensor above ``range_min`` AND smoothed mean motor
    command above ``motor_min``. ``trim_s`` seconds are removed at both ends so
    take-off and landing transients are excluded.
    """
    rng_s = _moving_average(range_m, int(0.2 * fs))
    mot_s = _moving_average(motor_cmd.mean(axis=1), int(0.2 * fs))
    mask = (rng_s > range_min) & (mot_s > motor_min)
    if not mask.any():
        raise ValueError("No airborne segment found")
    # longest run of True values
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    k = int(np.argmax(ends - starts))
    s, e = starts[k] + int(trim_s * fs), ends[k] - int(trim_s * fs)
    if e - s < int(5 * fs):
        raise ValueError("Airborne segment shorter than 5 s")
    return int(s), int(e)


def load_airborne_accel(mat_path, fs: float = FS, **airborne_kwargs) -> dict:
    """
    Load a flight and return only the airborne part of the six accelerometer
    channels as float32 (N, 6): [imu0 ax, ay, az, imu1 ax, ay, az].
    """
    d = load_droneprop_file(mat_path)
    s, e = detect_airborne_segment(d["range_m"], d["motor_cmd"], fs=fs, **airborne_kwargs)
    accel = np.hstack([d["imu0_accel"][s:e], d["imu1_accel"][s:e]]).astype(np.float32)
    return {
        "accel": accel,
        "t0": float(d["t"][s]),
        "duration_s": (e - s) / fs,
        "full_duration_s": float(d["t"][-1] - d["t"][0]),
        "mean_motor_cmd": float(d["motor_cmd"][s:e].mean()),
        "mean_range_m": float(d["range_m"][s:e].mean()),
    }


def parse_filename_metadata(filename: str) -> dict:
    """
    Parse DronePropA file names, e.g.
        F1_SV2_SP1_t3.mat          faulty: fault type 1, severity 2, speed 1, trajectory 3
        F0_SV0_SP1_t4_D1_R1.mat    healthy: drone D1, repeat R1
        F0_SV0_SP1_t1_D2.mat       healthy: drone D2 (single run)
    Faulty flights were all flown on drone D1.
    """
    name = Path(filename).stem
    fault = re.search(r"F(\d)", name)
    severity = re.search(r"SV(\d)", name)
    speed = re.search(r"SP(\d)", name)
    traj = re.search(r"_t(\d)", name)
    drone = re.search(r"_D(\d)", name)
    repeat = re.search(r"_R(\d)", name)
    return {
        "fault_class": f"F{fault.group(1)}" if fault else None,
        "severity": int(severity.group(1)) if severity else None,
        "speed_profile": f"SP{speed.group(1)}" if speed else None,
        "trajectory": f"t{traj.group(1)}" if traj else None,
        "drone": f"D{drone.group(1)}" if drone else "D1",
        "repeat": f"R{repeat.group(1)}" if repeat else None,
    }
