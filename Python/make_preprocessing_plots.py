"""
Graphs that show every preprocessing step on a real flight (about 30 s to run).

    python make_preprocessing_plots.py

Writes 4 figures to ../Plots/:
  pre01_airborne_cut.png      raw flight, height sensor and motors: what we keep and what we cut
  pre02_wind_injection.png    the same flight before and after we add a wind episode
  pre03_band_split.png        raw signal -> 5-250 Hz vibration band and 0.3-5 Hz motion band
  pre04_scaling.png           the 6 channels before and after scaling against healthy flights
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402

import config as C                                           # noqa: E402
from data_loader import detect_airborne_segment, load_droneprop_file   # noqa: E402
from dataset_builder import load_cache                       # noqa: E402
from dryden_model import add_random_wind                     # noqa: E402
from preprocessing import GlobalRobustScaler, decompose      # noqa: E402

FLIGHT = "F0_SV0_SP1_t1_D1_R1.mat"
OUT = C.PLOTS_DIR
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
KEEP = dict(color="tab:green", alpha=0.10)
WIND = dict(color="tab:blue", alpha=0.12)


def fig1_airborne_cut():
    path = next(Path(C.RAW_DATA_DIR).rglob(FLIGHT))
    d = load_droneprop_file(path)
    acc = np.hstack([d["imu0_accel"], d["imu1_accel"]])
    s, e = detect_airborne_segment(d["range_m"], d["motor_cmd"], C.FS, C.AIRBORNE_RANGE_MIN_M,
                                   C.AIRBORNE_MOTOR_MIN, C.AIRBORNE_TRIM_S)
    t = np.arange(len(acc)) / C.FS
    fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    ax[0].plot(t, d["range_m"], color="0.25", lw=1)
    ax[0].axhline(C.AIRBORNE_RANGE_MIN_M, ls="--", color="tab:red", lw=1)
    ax[0].set_ylabel("height (m)")
    ax[1].plot(t, d["motor_cmd"].mean(axis=1), color="0.25", lw=1)
    ax[1].axhline(C.AIRBORNE_MOTOR_MIN, ls="--", color="tab:red", lw=1)
    ax[1].set_ylabel("mean motor\ncommand")
    ax[2].plot(t, acc[:, 2], color="0.25", lw=0.3)
    ax[2].set_ylabel("IMU0 z accel\n(m/s$^2$)")
    ax[2].set_xlabel("time (s)")
    for a in ax:
        a.axvspan(s / C.FS, e / C.FS, **KEEP)
    ax[0].set_title(f"{FLIGHT}: raw flight = 56 signals x {len(acc):,} samples. "
                    f"Kept: green part only ({(e - s) / C.FS:.0f} of {len(acc) / C.FS:.0f} s)")
    ax[1].text(0.28, 0.12, "red dashed = thresholds (height > 0.12 m, motors > 0.35); then 1 s trimmed each end",
               transform=ax[1].transAxes, fontsize=10, color="tab:red")
    fig.tight_layout()
    fig.savefig(OUT / "pre01_airborne_cut.png", dpi=130)
    plt.close(fig)


def fig2_wind(raw):
    raw_w, info = add_random_wind(raw, C.FS, np.random.default_rng(7), severity="severe", cfg=C)
    t = np.arange(len(raw)) / C.FS
    wv = np.asarray(info["wind_velocity"])
    wv = np.linalg.norm(wv, axis=1) if wv.ndim == 2 else wv
    fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    wfull = np.zeros(len(t))
    wfull[info["start"]:info["start"] + len(wv)] = wv[: len(t) - info["start"]]
    ax[0].plot(t, wfull, color="tab:blue", lw=1)
    ax[0].set_ylabel("wind speed\n(m/s)")
    ax[1].plot(t, raw[:, 0], color="0.25", lw=0.3)
    ax[1].set_ylabel("clean x accel\n(m/s$^2$)")
    ax[2].plot(t, raw_w[:, 0], color="0.25", lw=0.3)
    ax[2].set_ylabel("with wind\n(m/s$^2$)")
    ax[2].set_xlabel("time (s)")
    ylim = (min(raw[:, 0].min(), raw_w[:, 0].min()), max(raw[:, 0].max(), raw_w[:, 0].max()))
    for a in ax[1:]:
        a.set_ylim(ylim)
    for a in ax:
        a.axvspan(info["start"] / C.FS, info["end"] / C.FS, **WIND)
    ax[0].set_title(f"Adding wind: one severe episode ({info['mean_wind_mps']:.1f} m/s mean, "
                    f"{(info['end'] - info['start']) / C.FS:.0f} s, Dryden turbulence + gusts) added to the raw signal")
    fig.tight_layout()
    fig.savefig(OUT / "pre02_wind_injection.png", dpi=130)
    plt.close(fig)
    return raw_w, info


def fig3_bands(raw_w, info):
    dec = decompose(raw_w, C.FS, C.HF_BAND, C.LF_BAND, C.HF_ORDER, C.LF_ORDER, C.FILTER_SETTLE_S)
    off = dec["offset"]
    t = (np.arange(len(dec["hf"])) + off) / C.FS
    fig, ax = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    ax[0].plot(np.arange(len(raw_w)) / C.FS, raw_w[:, 0], color="0.25", lw=0.3)
    ax[0].set_ylabel("raw x accel\n(m/s$^2$)")
    ax[1].plot(t, dec["hf"][:, 0], color="tab:orange", lw=0.3)
    ax[1].set_ylabel("5-250 Hz band\n(vibration)")
    ax[2].plot(t, dec["lf"][:, 0], color="tab:blue", lw=0.8)
    ax[2].set_ylabel("0.3-5 Hz band\n(drone pushed)")
    ax[2].set_xlabel("time (s)")
    for a in ax:
        a.axvspan(info["start"] / C.FS, info["end"] / C.FS, **WIND)
    ax[0].set_title("Band split with causal Butterworth filters: faults live in the vibration band, "
                    "wind shows up strongly in the slow band")
    fig.tight_layout()
    fig.savefig(OUT / "pre03_band_split.png", dpi=130)
    plt.close(fig)


def fig4_scaling(meta, flights, i_demo):
    healthy = [i for i in range(len(flights)) if meta.fault_class[i] == "F0" and meta.drone[i] == "D1"]
    decs = [decompose(flights[i], C.FS, C.HF_BAND, C.LF_BAND, C.HF_ORDER, C.LF_ORDER, C.FILTER_SETTLE_S)
            for i in healthy]
    scaler = GlobalRobustScaler().fit(decs)
    i_fault = int(meta.index[meta.filename == "F2_SV3_SP1_t1.mat"][0])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    names = C.ACCEL_CHANNELS
    xx = np.arange(len(names))
    for k, (i, lab, col) in enumerate([(i_demo, "healthy flight", "tab:green"), (i_fault, "crack flight (F2)", "tab:red")]):
        d = decompose(flights[i], C.FS, C.HF_BAND, C.LF_BAND, C.HF_ORDER, C.LF_ORDER, C.FILTER_SETTLE_S)
        z = scaler.transform(d)
        before = np.sqrt((d["hf"] ** 2).mean(axis=0))
        after = np.sqrt((z["hf"] ** 2).mean(axis=0))
        ax[0].bar(xx + (k - 0.5) * 0.38, before, 0.38, color=col, label=lab)
        ax[1].bar(xx + (k - 0.5) * 0.38, after, 0.38, color=col, label=lab)
    ax[0].set_title("Before scaling: vibration RMS in m/s$^2$\n(channels on very different scales)")
    ax[1].set_title("After dividing by the healthy reference spread\n(all 6 channels now on the same scale)")
    for a in ax:
        a.set_xticks(xx)
        a.set_xticklabels(names, fontsize=10)
        a.legend(frameon=False, fontsize=10)
    ax[0].set_ylabel("RMS of 5-250 Hz band")
    fig.tight_layout()
    fig.savefig(OUT / "pre04_scaling.png", dpi=130)
    plt.close(fig)


def main():
    C.ensure_dirs()
    meta, flights = load_cache(C.CACHE_FILE)
    i = int(meta.index[meta.filename == FLIGHT][0])
    fig1_airborne_cut()
    raw_w, info = fig2_wind(flights[i])
    fig3_bands(raw_w, info)
    fig4_scaling(meta, flights, i)
    print("Saved pre01 ... pre04 in", OUT)


if __name__ == "__main__":
    main()
