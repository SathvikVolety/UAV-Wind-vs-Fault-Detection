"""
Shared constants for the UAV anomaly detection pipeline.
Import from here everywhere else instead of hardcoding numbers.
"""

from pathlib import Path

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data_cache"
MODELS_DIR = PROJECT_ROOT / "models_saved"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# --- Signal parameters (from the baseline paper, Sect. 2.1-2.2) ---
FS = 1000.0                # IMU sample rate, Hz
BANDPASS_LOW = 5.0          # Hz
BANDPASS_HIGH = 250.0       # Hz
BANDPASS_ORDER = 5

# --- Fault class labels ---
CLASS_LABELS = {
    "F0": "Healthy",
    "F1": "Edge Cut",
    "F2": "Crack",
    "F3": "Surface Cut",
}

# --- Your new classes (Stage 2 root-cause output) ---
DISTURBANCE_CLASSES = {
    1: "Persistent Mechanical Fault",
    2: "Transient Atmospheric Disturbance",
}

# --- Dryden gust defaults (tune these once you calibrate against real data) ---
DEFAULT_AIRSPEED_MPS = 2.0
DEFAULT_ALTITUDE_M = 1.0
DEFAULT_TURBULENCE_LEVEL = "moderate"   # "light" | "moderate" | "severe"

# --- Stage 1 rolling window (defined now, used in Step 2) ---
STAGE1_WINDOW_MS = 200

# --- Stage 2 temporal buffer (defined now, used in Step 3) ---
STAGE2_BUFFER_S = 3.0