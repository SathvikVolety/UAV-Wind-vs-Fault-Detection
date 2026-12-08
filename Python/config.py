"""
Central configuration for the UAV wind-robust fault detection project.

Every number used anywhere in the pipeline lives here, so experiments are
reproducible and easy to explain in the report.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PYTHON_ROOT = Path(__file__).resolve().parent            # .../Endsem_Project/Python
PROJECT_ROOT = PYTHON_ROOT.parent                         # .../Endsem_Project
RAW_DATA_DIR = (PROJECT_ROOT / "raw_data"
                / "DronePropA Motion Trajectories Dataset for Commercial Drones with Defective Propellers"
                / "DronePropA Motion Trajectories Dataset")
CACHE_DIR = PYTHON_ROOT / "data_cache"
CACHE_FILE = CACHE_DIR / "droneprop_airborne_accel.npz"   # compact extracted dataset
MODELS_DIR = PYTHON_ROOT / "models_saved"
RESULTS_DIR = PYTHON_ROOT / "results"
PLOTS_DIR = PROJECT_ROOT / "Plots"
EXCEL_DIR = PROJECT_ROOT / "Data"

# ---------------------------------------------------------------------------
# Sensor / dataset
# ---------------------------------------------------------------------------
FS = 1000.0                                    # IMU sample rate (Hz), verified from timestamps
ACCEL_CHANNELS = ["imu0_ax", "imu0_ay", "imu0_az", "imu1_ax", "imu1_ay", "imu1_az"]

# Airborne-segment detection (removes idle, spin-up, take-off and landing)
AIRBORNE_RANGE_MIN_M = 0.12     # downward range sensor must read above this (ground ~0.06 m)
AIRBORNE_MOTOR_MIN = 0.35       # mean motor command must exceed this (idle spin ~0.2-0.3)
AIRBORNE_TRIM_S = 1.0           # extra seconds removed after take-off / before landing
FILTER_SETTLE_S = 1.0           # seconds discarded at the start after causal filtering

# Main experiments use drone D1 only (all faulty flights are D1).
# Healthy flights of drones D2/D3 are kept aside as an unseen-airframe test.
MAIN_DRONE = "D1"

# ---------------------------------------------------------------------------
# Preprocessing (multi-band decomposition, causal filters = deployable online)
# ---------------------------------------------------------------------------
HF_BAND = (5.0, 250.0)          # structural vibration band (same as baseline paper)
LF_BAND = (0.3, 5.0)            # rigid-body / aerodynamic band (where wind forcing lives)
HF_ORDER = 4
LF_ORDER = 2

# ---------------------------------------------------------------------------
# Wind model (Dryden turbulence + discrete gusts, applied as physical forces)
# ---------------------------------------------------------------------------
WIND_EPISODE_S = (6.0, 20.0)        # real gust episodes last seconds to tens of seconds
WIND_RAMP_ON_S = (0.5, 3.0)
WIND_RAMP_OFF_S = (1.0, 5.0)
WIND_MEAN_MPS = {                    # mean wind speed bins (Beaufort ~2-5)
    "light": (2.0, 4.0),
    "moderate": (4.0, 6.5),
    "severe": (6.5, 9.0),
}
WIND_ALTITUDE_M = 1.0               # DronePropA flights are 0.2-0.9 m above ground
WIND_N_DISCRETE_GUSTS = (0, 3)      # "1-cosine" gusts (MIL-F-8785C) inside an episode
WIND_DISCRETE_AMP_MPS = (1.0, 4.0)
WIND_DISCRETE_LEN_S = (0.5, 3.0)
# Aerodynamic coupling (drag / mass). Linear rotor-drag model for small quadrotors.
WIND_KH = (0.25, 0.60)              # horizontal drag coefficient D/m  [1/s]
WIND_KV = (0.60, 1.20)              # vertical thrust sensitivity to axial gusts [1/s]
# Rotor-loading effect on structural vibration. Calibrated from the data:
# DronePropA faults change 5-250 Hz RMS by -34 % ... +32 % (see results/
# flight_level_rms_exploration.csv), so wind at load index ~1 changes it by
# +15 % ... +60 % (same order as a fault, larger in severe wind).
WIND_HF_MOD = (0.15, 0.60)          # amplitude modulation gain of real recorded vibration
WIND_HF_NOISE = (0.05, 0.30)        # broadband blade-loading turbulence, relative to vibration RMS
WIND_LOAD_REF_MPS = 6.0             # wind speed that corresponds to load index = 1
WIND_VERSIONS_PER_FLIGHT = 2        # wind-augmented copies generated per flight

# ---------------------------------------------------------------------------
# Stage 1: anomaly trigger
# ---------------------------------------------------------------------------
STAGE1_WINDOW_S = 0.2           # 200 ms windows
STAGE1_HOP_S = 0.1              # 100 ms hop (50 % overlap)
STAGE1_TARGET_FAR = 0.01        # per-window false-alarm rate on held-out healthy windows
STAGE1_DEBOUNCE = 2             # consecutive anomalous windows needed to fire
STAGE1_N_ESTIMATORS = 100
STAGE1_MAX_TRAIN_WINDOWS = 30000

# ---------------------------------------------------------------------------
# Stage 2: temporal buffer + root-cause classifier
# ---------------------------------------------------------------------------
STAGE2_PRE_S = 2.0              # reference window kept in a ring buffer before the trigger
STAGE2_BUFFER_S = 3.0           # post-trigger temporal buffer (ablated: 1, 2, 3, 5 s)
STAGE2_SUBWIN_S = 0.2           # sub-window for variance traces
STAGE2_N_ESTIMATORS = 200
STAGE2_BUFFER_ABLATION = [1.0, 2.0, 3.0, 5.0]
FLIGHT_FAULT_VOTE = 0.5         # flight declared faulty if > this fraction of events say "fault"

LABEL_FAULT = 1                 # Persistent Mechanical Fault
LABEL_TRANSIENT = 2             # Transient / non-fault disturbance (wind, manoeuvre)
LABEL_NAMES = {LABEL_FAULT: "Persistent Mechanical Fault",
               LABEL_TRANSIENT: "Transient Disturbance"}

# ---------------------------------------------------------------------------
# Baseline (re-implementation of the reference paper's approach)
# ---------------------------------------------------------------------------
BASELINE_WINDOW_S = 2.0         # paper: 2-s windows
BASELINE_HOP_S = 2.0            # non-overlapping

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
TRAJECTORIES = ["t1", "t2", "t3", "t4", "t5"]   # Leave-One-Trajectory-Out folds (as in paper)
SEED = 42

CLASS_LABELS = {"F0": "Healthy", "F1": "Edge Cut", "F2": "Crack", "F3": "Surface Cut"}
TRAJECTORY_NAMES = {"t1": "Diagonal", "t2": "Square", "t3": "Stepped climb",
                    "t4": "Direct climb", "t5": "Yawing"}
SPEED_NAMES = {"SP1": "High speed (2.0 m/s)", "SP2": "Low speed (0.33 m/s)"}


def ensure_dirs():
    for d in (CACHE_DIR, MODELS_DIR, RESULTS_DIR, PLOTS_DIR, EXCEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
