import sys
from pathlib import Path

# Python/Notebooks/00_setup_check.py -> parent = Notebooks -> parent.parent = Python
PYTHON_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PYTHON_ROOT / "src"

sys.path.append(str(PYTHON_ROOT))   # so "import config" finds Python/config.py
sys.path.append(str(SRC_PATH))       # so "import dryden_model" finds Python/src/dryden_model.py

from dryden_model import generate_dryden_gust, inject_gust_burst
from preprocessing import preprocess_signal
import config

print("FS:", config.FS)
print("Dryden gust generated OK:", generate_dryden_gust(1.0, 1000, 2.0)["w_acc"].shape)