"""Generates the three project notebooks in Python/Notebooks/ (then run them in Jupyter)."""

from pathlib import Path

import nbformat as nbf

NB_DIR = Path(__file__).resolve().parent / "Notebooks"

SETUP = """import sys
from pathlib import Path
# works whether Jupyter was started in Python/ or in Python/Notebooks/
PYTHON_ROOT = Path.cwd().parent if Path.cwd().name.lower() == "notebooks" else Path.cwd()
sys.path.insert(0, str(PYTHON_ROOT))
sys.path.insert(0, str(PYTHON_ROOT / "src"))

import numpy as np, pandas as pd, matplotlib.pyplot as plt
import config as C
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
print("Project folder:", PYTHON_ROOT)"""


def md(s):
    return nbf.v4.new_markdown_cell(s.strip())


def code(s):
    return nbf.v4.new_code_cell(s.strip())


def nb01():
    return [
        md("""
# 01 - Data exploration: DronePropA

**What this notebook shows**
1. What is inside the dataset (130 indoor flights of a Quanser QDrone2, 1 kHz IMU).
2. How the airborne part of each flight is found (idle, spin-up, take-off and landing removed).
3. The key finding that shaped the whole design: **propeller faults barely change vibration energy** -
   they change its *shape*. An energy-only detector therefore cannot see these faults.

Before running: `python build_cache.py` once (creates `data_cache/droneprop_airborne_accel.npz`).
"""),
        code(SETUP),
        md("""
## 1. The flight index
File names encode everything: `F1_SV2_SP1_t3.mat` = fault type 1 (edge cut), severity 2, speed profile 1
(high speed, 2 m/s), trajectory 3 (stepped climb). Healthy flights (`F0`) exist for drone D1 (3 repeats)
and for two other drones D2, D3. All faulty flights are drone D1.
"""),
        code("""
from dataset_builder import load_cache
meta, flights = load_cache(C.CACHE_FILE)
print(meta.groupby(["drone", "fault_class"]).size().unstack(fill_value=0))
meta[["filename", "fault_class", "severity", "speed_profile", "trajectory", "drone", "repeat",
      "full_duration_s", "duration_s"]].head(10)
"""),
        md("""
## 2. Where the useful data is: the airborne segment
Each `.mat` file stores a 56 x N matrix (`QDrone_data`). Rows 30-32 and 36-38 are the accelerometers of
the two IMUs (m/s^2, gravity included). Row 46 is a downward range sensor and rows 20-23 are motor commands;
together they tell us when the drone is really flying.
"""),
        code("""
from data_loader import load_droneprop_file, detect_airborne_segment
f = C.RAW_DATA_DIR / "F0_SV0_SP1_t4_D1_R1.mat"
if f.exists():
    d = load_droneprop_file(f)
    s, e = detect_airborne_segment(d["range_m"], d["motor_cmd"], trim_s=C.AIRBORNE_TRIM_S)
    t = d["t"] - d["t"][0]
    fig, ax = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(t, d["imu0_accel"][:, 2], lw=0.3); ax[0].set_ylabel("IMU0 a_z (m/s^2)")
    ax[1].plot(t, d["range_m"]); ax[1].set_ylabel("range (m)")
    ax[2].plot(t, d["motor_cmd"].mean(1)); ax[2].set_ylabel("motor cmd"); ax[2].set_xlabel("time (s)")
    for a in ax: a.axvspan(t[s], t[e], color="tab:green", alpha=0.12)
    ax[0].set_title("Green = airborne segment kept for analysis"); plt.show()
else:
    print("Raw .mat files not found at", C.RAW_DATA_DIR, "- skipping this plot.")
print("Airborne duration: median %.1f s (min %.1f, max %.1f)" %
      (meta.duration_s.median(), meta.duration_s.min(), meta.duration_s.max()))
"""),
        md("""
## 3. Do faults change vibration energy?
We split each flight into the vibration band (5-250 Hz, like the reference paper) and compare the RMS of
faulty and healthy flights, channel by channel. A ratio of 1.0 means "no change".
"""),
        code("""
from preprocessing import decompose
rows = []
for i, x in enumerate(flights):
    dec = decompose(x, C.FS)
    r = dict(meta.loc[i, ["fault_class", "speed_profile", "trajectory", "drone"]])
    for k, ch in enumerate(C.ACCEL_CHANNELS):
        r[ch] = np.sqrt(np.mean(dec["hf"][:, k] ** 2))
    rows.append(r)
rms = pd.DataFrame(rows)
d1 = rms[rms.drone == "D1"]
ratio = {}
for sp in ["SP1", "SP2"]:
    h = d1[(d1.speed_profile == sp) & (d1.fault_class == "F0")][C.ACCEL_CHANNELS].mean()
    for fc in ["F1", "F2", "F3"]:
        ratio[(sp, C.CLASS_LABELS[fc])] = d1[(d1.speed_profile == sp) & (d1.fault_class == fc)][C.ACCEL_CHANNELS].mean() / h
ratio = pd.DataFrame(ratio).T.round(2)
ratio
"""),
        md("""
**Reading the table:** values range from about 0.66 to 1.32. Cracks and surface cuts often vibrate *less*
than a healthy propeller. So:
* an unsupervised **energy** trigger (Stage 1) cannot reliably detect these faults on its own;
* fault evidence has to come from the **shape** of the vibration (kurtosis, crest factor, zero crossings,
  Hjorth parameters, ...), which is what the reference paper's 30 features capture;
* wind, which clearly adds energy, is exactly the kind of event an energy trigger *does* detect.
This is why the final design uses Stage 1 as a **disturbance detector** plus a periodic audit, and gives
Stage 2 both temporal (transient vs persistent) and shape (fault signature) features.
"""),
        code("""
from IPython.display import Image, display
p = C.PLOTS_DIR / "fig01_fault_vs_healthy_energy.png"
display(Image(filename=str(p))) if p.exists() else print("Run make_report.py to create the figures.")
"""),
    ]


def nb02():
    return [
        md("""
# 02 - The wind model and its validation

DronePropA is recorded indoors, so wind has to be simulated. This notebook shows the model, validates it
against the MIL-F-8785C Dryden specification, and shows exactly what one wind episode does to a real flight.

**Physics in three lines**
1. Wind velocity = episode envelope x (mean wind + Dryden turbulence) + discrete 1-cosine gusts (m/s).
2. Rigid-body effect (low frequency): body accelerometer sees drag / thrust change:
   `a_x = k_h u,  a_y = k_h v,  a_z = k_v w (+ tilt term)`.
3. Rotor-loading effect (5-250 Hz): the drone's *own recorded vibration* is amplitude-modulated by an
   aerodynamic load index, plus a small broadband blade-loading term.
Everything is added to the **raw** m/s^2 signal *before* preprocessing, so wind and real data go through
identical processing (the first version of this project added the gust after normalisation, in the wrong
units - that is what produced the unrealistic 100 % accuracy).
"""),
        code(SETUP),
        md("## 1. Dryden turbulence matches the specification"),
        code("""
from scipy import signal as sps
from dryden_model import dryden_velocity, dryden_scales
for U in [3.0, 5.0, 8.0]:
    v = dryden_velocity(1200, 100.0, U, 1.0, rng=1)
    sc = dryden_scales(1.0, U)
    print(f"mean wind {U} m/s: sigma_u theory {sc['sigma_u']:.2f} generated {v[:,0].std():.2f} | "
          f"sigma_w theory {sc['sigma_w']:.2f} generated {v[:,2].std():.2f}   "
          f"(L_u = {sc['L_u']:.1f} m, L_w = {sc['L_w']:.1f} m)")
from IPython.display import Image, display
p = C.PLOTS_DIR / "fig03_dryden_model_validation.png"
display(Image(filename=str(p))) if p.exists() else None
"""),
        md("## 2. One wind episode injected into a real healthy flight"),
        code("""
from dataset_builder import load_cache
from dryden_model import add_random_wind
from preprocessing import decompose
meta, flights = load_cache(C.CACHE_FILE)
i = int(meta.index[meta.filename == "F0_SV0_SP1_t1_D1_R1.mat"][0])
x = flights[i]
xw, info = add_random_wind(x, C.FS, np.random.default_rng(7), severity="severe")
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in info.items()
       if k not in ("wind_velocity", "load_index")})
t = np.arange(len(x)) / C.FS
d0, d1 = decompose(x, C.FS), decompose(xw, C.FS)
th = C.FILTER_SETTLE_S + np.arange(len(d0["hf"])) / C.FS
fig, ax = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
tw = info["start"] / C.FS + np.arange(len(info["wind_velocity"])) / C.FS
ax[0].plot(tw, np.linalg.norm(info["wind_velocity"], axis=1)); ax[0].set_ylabel("wind |v| (m/s)")
ax[1].plot(t, xw[:, 0], lw=0.3, label="with wind"); ax[1].plot(t, x[:, 0], lw=0.3, label="clean")
ax[1].legend(loc="upper right"); ax[1].set_ylabel("IMU0 a_x raw")
ax[2].plot(th, d1["lf"][:, 0], label="with wind"); ax[2].plot(th, d0["lf"][:, 0], label="clean")
ax[2].set_ylabel("LF 0.3-5 Hz"); ax[2].legend(loc="upper right")
ax[3].plot(th, d1["hf"][:, 0], lw=0.3, label="with wind"); ax[3].plot(th, d0["hf"][:, 0], lw=0.3, label="clean")
ax[3].set_ylabel("HF 5-250 Hz"); ax[3].set_xlabel("time (s)")
for a in ax: a.axvspan(info["start"] / C.FS, info["end"] / C.FS, color="gold", alpha=0.15)
plt.show()
"""),
        md("""
## 3. Calibration: is the wind effect the same size as a fault effect?
Faults change the 5-250 Hz RMS by -34 % ... +32 % (notebook 01). The wind should be comparable (a fair,
hard test), not ten times bigger (the old, trivial test).
"""),
        code("""
s, e = info["start"] - int(C.FILTER_SETTLE_S * C.FS), info["end"] - int(C.FILTER_SETTLE_S * C.FS)
ratio_hf = np.sqrt((d1["hf"][s:e] ** 2).mean(0) / (d0["hf"][s:e] ** 2).mean(0))
ratio_lf = np.sqrt((d1["lf"][s:e] ** 2).mean(0) / (d0["lf"][s:e] ** 2).mean(0))
pd.DataFrame({"HF RMS ratio (wind/clean)": ratio_hf, "LF RMS ratio (wind/clean)": ratio_lf},
             index=C.ACCEL_CHANNELS).round(2)
"""),
        code("""
w = pd.read_csv(C.RESULTS_DIR / "wind_episodes.csv") if (C.RESULTS_DIR / "wind_episodes.csv").exists() else None
if w is not None:
    display(w.groupby("severity")[["mean_wind_mps", "duration_s", "peak_load_index", "hf_mod",
                                   "n_discrete_gusts"]].describe().T.round(2))
"""),
    ]


def nb03():
    return [
        md("""
# 03 - Full two-stage pipeline: walkthrough and results

```
raw accelerometers (6 ch, 1 kHz)
  -> causal band split: HF 5-250 Hz (vibration) | LF 0.3-5 Hz (rigid body / wind)
  -> every 100 ms: 200 ms window energy statistics -> STAGE 1 Isolation Forest (disturbance detector)
  -> event = 2 consecutive Stage 1 flags, or a periodic audit every 5 s
  -> 2 s pre-window + 3 s temporal buffer -> 61 features
       (TS_var, R_rec, onset change, LF-HF coupling, vibration shape, per-channel energy)
  -> STAGE 2 Random Forest -> P(fault) -> FAULT / TRANSIENT (threshold tuned by nested LOTO)
  -> flight verdict = FAULT if > 50 % of events say fault
```
Evaluation = Leave-One-Trajectory-Out (train on 4 trajectories, test on the unseen 5th), four scenarios:
healthy/faulty x clean/wind. Baseline = re-implementation of the reference paper.

Run order (from the `Python/` folder): `build_cache.py` -> `run_experiments.py` -> `train_final.py` ->
`make_report.py` -> `export_excel.py`.
"""),
        code(SETUP),
        md("## 1. Run the trained pipeline on a flight with wind"),
        code("""
from dataset_builder import load_cache
from dryden_model import add_random_wind
from models import load_pipeline
meta, flights = load_cache(C.CACHE_FILE)
pipe = load_pipeline(C.MODELS_DIR / "two_stage_pipeline.joblib", C)
print(f"Stage 1 threshold {pipe.stage1.threshold_:.3f}, Stage 2 decision threshold tau = {pipe.tau:.2f}")
for fname in ["F0_SV0_SP2_t2_D1_R2.mat", "F3_SV2_SP2_t2.mat"]:
    i = int(meta.index[meta.filename == fname][0])
    raw, info = add_random_wind(flights[i], C.FS, np.random.default_rng(3), severity="severe")
    out = pipe.process_flight(raw)
    ev = out["events"]
    print(f"\\n{fname} ({C.CLASS_LABELS[meta.fault_class[i]]}) + severe wind "
          f"{info['start']/C.FS:.0f}-{info['end']/C.FS:.0f} s -> {out['verdict']} "
          f"({out['fault_fraction']:.0%} of {len(ev)} events say fault; "
          f"{int(ev.triggered.sum())} events opened by Stage 1 triggers)")
    display(ev.head(8).round(3))
print("(These flights were in the final model's training data - illustration only; the unbiased numbers are below.)")
"""),
        code("""
from IPython.display import Image, display
for f in ["fig09_demo_healthy_wind.png", "fig09_demo_faulty_wind.png"]:
    p = C.PLOTS_DIR / f
    if p.exists(): display(Image(filename=str(p)))
"""),
        md("## 2. Main results (leave-one-trajectory-out, decision level)"),
        code("""
T = C.RESULTS_DIR / "tables"
main = pd.read_csv(T / "01_main_results_decision_level.csv").set_index("method")
(main[["false_alarm_healthy_clean", "false_alarm_healthy_during_wind", "wind_induced_false_alarm_increase",
       "detection_faulty_clean", "detection_faulty_during_wind", "balanced_accuracy_clean",
       "balanced_accuracy_wind", "auc_clean", "auc_during_wind"]] * 1).T.round(3)
"""),
        code("""
display(Image(filename=str(C.PLOTS_DIR / "fig02_headline_false_alarms_and_detection.png")))
pd.read_csv(T / "02_main_results_flight_level.csv").set_index("method").T.round(3)
"""),
        md("## 3. Why the reference paper's 97.9 % is optimistic (evaluation protocol study)"),
        code("""
display(pd.read_csv(T / "08_evaluation_protocol_study.csv").round(3))
display(Image(filename=str(C.PLOTS_DIR / "fig07_evaluation_protocol_leakage.png")))
"""),
        md("## 4. Ablations: Stage 1 features, audit, buffer length, original two features"),
        code("""
ab = pd.read_csv(T / "05_ablations.csv")
display(ab[["method", "false_alarm_healthy_clean", "false_alarm_healthy_during_wind",
            "detection_faulty_clean", "detection_faulty_during_wind", "balanced_accuracy_clean",
            "balanced_accuracy_wind"]].round(3))
display(pd.read_csv(T / "06_stage1_trigger_behaviour.csv").round(3))
for f in ["fig04_stage1_trigger_behaviour.png", "fig05_buffer_length_ablation.png",
          "fig06_stage2_feature_importance.png", "fig08_false_alarms_by_wind_severity.png"]:
    display(Image(filename=str(C.PLOTS_DIR / f)))
"""),
        md("## 5. Unseen airframes (drones D2, D3) and latency"),
        code("""
for f in ["12_final_unseen_airframe_summary.csv", "12_latency.csv"]:
    if (T / f).exists(): display(pd.read_csv(T / f).round(3))
"""),
    ]


if __name__ == "__main__":
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in [("01_data_exploration.ipynb", nb01()),
                        ("02_wind_model_validation.ipynb", nb02()),
                        ("03_full_pipeline_and_results.ipynb", nb03())]:
        nb = nbf.v4.new_notebook()
        nb["cells"] = cells
        nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nbf.write(nb, NB_DIR / name)
        print("wrote", NB_DIR / name)
