"""
Excel deliverable for the course: the dataset and every preprocessing step in
a form that opens directly in Excel.

    python export_excel.py            -> Data/DronePropA_dataset_and_preprocessing.xlsx
    python export_excel.py --raw-csv  -> additionally one CSV per flight in Data/raw_csv/
                                         (airborne raw accelerometers, ~5 MB each, 130 files)

The full raw signals (~9 million samples x 6 channels) cannot fit in one Excel
workbook (1,048,576-row limit per sheet), so the workbook contains the flight
index, per-flight statistics before and after preprocessing, a raw-signal
sample, the preprocessing recipe, the 2-s window feature table used by the
baseline, and the wind scenarios. --raw-csv writes the complete signals.
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

import config as C                                            # noqa: E402
from baseline_paper import paper_feature_names                # noqa: E402
from dataset_builder import load_cache                        # noqa: E402
from preprocessing import GlobalRobustScaler, decompose       # noqa: E402

STEPS = [
    ("0", "Load", "Read QDrone_data from each .mat file; rows 30-32 and 36-38 are the two IMUs' "
     "accelerometers (m/s^2). Row map verified against the dataset authors' MATLAB script and the "
     "gravity check (z-axis mean = 9.8 m/s^2).", "1 kHz, 6 channels"),
    ("1", "Airborne segment", "Keep only the longest period where the downward range sensor reads > 0.12 m "
     "and the mean motor command is > 0.35, minus 1 s at each end. Removes idle, spin-up, take-off, landing.",
     "range > 0.12 m, motor > 0.35, trim 1 s"),
    ("2", "Wind injection (wind scenarios only)", "Dryden turbulence (MIL-F-8785C) + 1-cosine gusts in a "
     "6-20 s episode, converted to body accelerations with a linear drag model (low frequency) and to rotor-"
     "loading vibration modulation (high frequency). Added to the RAW signal before any other step.",
     "mean wind 2-9 m/s, k_h 0.25-0.6 1/s, k_v 0.6-1.2 1/s"),
    ("3", "Band split (causal)", "4th-order Butterworth band-pass 5-250 Hz (HF: structural vibration, same band "
     "as the reference paper) and 2nd-order 0.3-5 Hz (LF: rigid-body / aerodynamic). Causal filters so the "
     "same code can run on board. First 1 s after filtering discarded.", "HF 5-250 Hz, LF 0.3-5 Hz"),
    ("4", "Global robust scaling", "Divide each band/channel by the median IQR of HEALTHY TRAINING flights "
     "(reference paper's median/IQR idea, but a fixed healthy reference instead of per-flight statistics: "
     "no leakage, usable in real time, does not hide faults or wind).", "fit on training folds only"),
    ("5", "Stage 1 windows", "200 ms windows every 100 ms: log RMS, log variance, log peak-to-peak (HF) and log "
     "RMS, log peak-to-peak (LF) per channel -> Isolation Forest.", "30 features"),
    ("6", "Stage 2 events", "Triggered by 2 consecutive Stage 1 flags or a 5 s audit; 2 s pre-window + 3 s buffer; "
     "temporal decay (TS, R_rec), onset, LF/HF coupling, vibration shape, per-channel energy -> Random Forest.",
     "61 features"),
    ("7", "Baseline (reference paper)", "Zero-phase 5th-order 5-250 Hz, per-flight median/IQR scaling, 2-s "
     "windows, 21 time-domain features x 6 channels -> stacked SVM + Random Forest.", "126 features"),
]


def main():
    C.ensure_dirs()
    meta, flights = load_cache(C.CACHE_FILE)
    out = C.EXCEL_DIR / "DronePropA_dataset_and_preprocessing.xlsx"

    idx = meta.drop(columns=["is_faulty", "n_samples"]).copy()
    idx.insert(2, "fault_name", idx.fault_class.map(C.CLASS_LABELS))
    idx["trajectory_name"] = idx.trajectory.map(C.TRAJECTORY_NAMES)
    idx["speed_name"] = idx.speed_profile.map(C.SPEED_NAMES)
    idx["airborne_samples"] = [len(f) for f in flights]

    raw_rows, pre_rows, decs = [], [], []
    for i, x in enumerate(flights):
        r = {"filename": meta.filename[i]}
        for k, ch in enumerate(C.ACCEL_CHANNELS):
            r.update({f"{ch}_mean": x[:, k].mean(), f"{ch}_std": x[:, k].std(),
                      f"{ch}_min": x[:, k].min(), f"{ch}_max": x[:, k].max()})
        raw_rows.append(r)
        d = decompose(x, C.FS, C.HF_BAND, C.LF_BAND, C.HF_ORDER, C.LF_ORDER, C.FILTER_SETTLE_S)
        decs.append(d)
    healthy = [i for i in range(len(flights)) if meta.fault_class[i] == "F0" and meta.drone[i] == "D1"]
    scaler = GlobalRobustScaler().fit([decs[i] for i in healthy])
    for i, d in enumerate(decs):
        z = scaler.transform(d)
        r = {"filename": meta.filename[i]}
        for k, ch in enumerate(C.ACCEL_CHANNELS):
            r.update({f"{ch}_HF_rms_ms2": float(np.sqrt(np.mean(d["hf"][:, k] ** 2))),
                      f"{ch}_LF_rms_ms2": float(np.sqrt(np.mean(d["lf"][:, k] ** 2))),
                      f"{ch}_HF_rms_scaled": float(np.sqrt(np.mean(z["hf"][:, k] ** 2)))})
        pre_rows.append(r)
    scale_tab = pd.DataFrame({"channel": C.ACCEL_CHANNELS, "HF_reference_IQR_ms2": scaler.scale_["hf"],
                              "LF_reference_IQR_ms2": scaler.scale_["lf"]})

    # raw sample: first 1 s of the airborne phase of a healthy and a faulty flight
    samp = {}
    for fn in ["F0_SV0_SP1_t1_D1_R1.mat", "F2_SV3_SP1_t1.mat"]:
        i = int(meta.index[meta.filename == fn][0])
        for k, ch in enumerate(C.ACCEL_CHANNELS):
            samp[f"{fn[:-4]}__{ch}"] = flights[i][:1000, k]
    samp = pd.DataFrame(samp)
    samp.insert(0, "time_s", np.arange(1000) / C.FS)

    sheets = {"Flight_Index": idx, "Raw_Channel_Stats": pd.DataFrame(raw_rows),
              "Preprocessed_Stats": pd.DataFrame(pre_rows), "Scaler_Reference": scale_tab,
              "Raw_Sample_1s": samp,
              "Preprocessing_Steps": pd.DataFrame(STEPS, columns=["step", "name", "what and why", "parameters"])}

    vpath = C.RESULTS_DIR / "versions.pkl"
    if vpath.exists():
        with open(vpath, "rb") as f:
            versions = pickle.load(f)
        names = paper_feature_names(C.ACCEL_CHANNELS)
        parts = []
        for v in versions:
            if v["is_windy"] or len(v["baseline_X"]) == 0:
                continue
            m = meta.loc[v["flight"]]
            df = pd.DataFrame(v["baseline_X"], columns=names)
            df.insert(0, "window_start_s", v["baseline_starts"] / C.FS)
            for c in ["trajectory", "speed_profile", "fault_class", "filename"][::-1]:
                df.insert(0, c, m[c])
            parts.append(df)
        sheets["Window_Features_2s"] = pd.concat(parts, ignore_index=True)
        wind = pd.DataFrame([dict(filename=meta.filename[v["flight"]], version=v["version"], **v["wind"])
                             for v in versions if v["wind"] is not None])
        wind[["start", "end"]] = wind[["start", "end"]] / C.FS
        sheets["Wind_Scenarios"] = wind.rename(columns={"start": "start_s", "end": "end_s"})
    tdir = C.RESULTS_DIR / "tables"
    for name, f in [("Results_Main", "01_main_results_decision_level.csv"),
                    ("Results_Flight_Level", "02_main_results_flight_level.csv"),
                    ("Results_Ablations", "05_ablations.csv"),
                    ("Results_Protocol_Study", "08_evaluation_protocol_study.csv"),
                    ("Results_Control_5s_Baseline", "13_control_5s_baseline.csv"),
                    ("Results_Unseen_Airframes", "12_final_unseen_airframe_summary.csv"),
                    ("Results_Latency", "12_latency.csv")]:
        if (tdir / f).exists():
            sheets[name] = pd.read_csv(tdir / f)

    readme = pd.DataFrame({"sheet": list(sheets), "content": [
        "One row per flight (130): fault type, severity, speed, trajectory, drone, durations",
        "Raw accelerometer statistics per channel during the airborne phase (m/s^2)",
        "After band split: HF (5-250 Hz) and LF (0.3-5 Hz) RMS in m/s^2, and HF RMS after global robust scaling",
        "Reference IQR per channel used by the global robust scaler (healthy D1 flights)",
        "First second of raw airborne data of one healthy and one faulty flight (1000 samples)",
        "Preprocessing recipe, step by step",
        "Reference-paper feature table: 2-s windows x 126 time-domain features (clean flights)",
        "Parameters of every simulated wind episode (2 per flight)",
        "Main results (decision level, leave-one-trajectory-out)",
        "Main results (flight level)", "Ablation studies", "Evaluation-protocol study",
        "Fairness control: baseline with 5-s windows", "Unseen airframes (drones D2, D3)",
        "Latency and compute",
    ][:len(sheets)]})
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "B2"
            for col in ws.columns:
                w = max(len(str(col[0].value or "")), 10)
                ws.column_dimensions[col[0].column_letter].width = min(w + 2, 60)
    print(f"Saved {out}")

    if "--raw-csv" in sys.argv:
        d = C.EXCEL_DIR / "raw_csv"
        d.mkdir(exist_ok=True)
        for i, x in enumerate(flights):
            df = pd.DataFrame(x, columns=[f"{c}_ms2" for c in C.ACCEL_CHANNELS])
            df.insert(0, "time_s", np.arange(len(x)) / C.FS)
            df.to_csv(d / meta.filename[i].replace(".mat", ".csv"), index=False, float_format="%.5f")
        print(f"Wrote {len(flights)} CSV files to {d}")


if __name__ == "__main__":
    main()
