"""
LIVE DEMO (runs in ~20 seconds): the trained two-stage pipeline on real flights,
with and without simulated wind.

    python demo_live.py                         default: one healthy + one faulty flight, severe wind
    python demo_live.py F2_SV3_SP1_t3.mat moderate   any flight file name + wind level (light/moderate/severe)

What it does for each flight:
  1. loads the airborne accelerometer data from the cache (data_cache/)
  2. runs the pipeline on the clean flight -> verdict
  3. adds one simulated wind episode (Dryden turbulence + gusts) -> runs it again -> verdict
  4. draws a figure: raw signal with the wind episode shaded, Stage 1 anomaly score,
     and Stage 2 fault probability for every event (saved in ../Plots/demo_live_*.png)

Note: the saved final model was trained on all drone-D1 flights, so this demo shows
HOW the pipeline works. The accuracy numbers come from leave-one-trajectory-out
testing (run_experiments.py / results/tables).
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=UserWarning)   # hides sklearn version notes

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt                           # noqa: E402
import numpy as np                                        # noqa: E402

import config as C                                        # noqa: E402
from dataset_builder import load_cache                    # noqa: E402
from dryden_model import add_random_wind                  # noqa: E402
from models import load_pipeline                          # noqa: E402

NAMES = {"F0": "healthy", "F1": "edge cut", "F2": "crack", "F3": "surface cut"}


def run_one(pipe, meta, flights, fname, severity, seed):
    i = int(meta.index[meta.filename == fname][0])
    raw = flights[i]
    truth = "FAULTY (" + NAMES.get(fname[:2], fname[:2]) + ")" if fname[:2] != "F0" else "HEALTHY"
    clean = pipe.process_flight(raw)
    raw_w, info = add_random_wind(raw, C.FS, np.random.default_rng(seed), severity=severity, cfg=C)
    windy = pipe.process_flight(raw_w)

    print(f"\n=== {fname}   true state: {truth}   ({len(raw) / C.FS:.0f} s airborne) ===")
    for tag, out in [("clean air", clean),
                     (f"{severity} wind {info['mean_wind_mps']:.1f} m/s, "
                      f"{info['start'] / C.FS:.0f}-{info['end'] / C.FS:.0f} s", windy)]:
        ev = out["events"]
        print(f"  {tag:38s} -> {len(ev):3d} decisions, {int(ev['fault'].sum()):3d} say fault "
              f"({out['fault_fraction']:.0%})  =>  VERDICT: {out['verdict']}")

    t = np.arange(len(raw_w)) / C.FS
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    ax[0].plot(t, raw_w[:, 0], lw=0.4, color="0.3", label="IMU0 x-accel with wind")
    for a in ax:
        a.axvspan(info["start"] / C.FS, info["end"] / C.FS, color="tab:blue", alpha=0.12)
    ax[0].set_ylabel("m/s$^2$")
    ax[0].set_title(f"{fname}  ({truth})  +  {severity} wind (shaded)   ->   verdict: {windy['verdict']}")
    ax[1].plot(windy["window_starts_s"], windy["stage1_score"], lw=0.7, color="tab:orange")
    ax[1].axhline(windy["stage1_threshold"], ls="--", color="k", lw=1)
    ax[1].set_ylabel("Stage 1\nanomaly score")
    ev = windy["events"]
    if len(ev):
        col = np.where(ev["fault"], "tab:red", "tab:green")
        ax[2].scatter(ev["decision_time_s"], ev["p_fault"], c=col, s=40, zorder=3)
    ax[2].axhline(pipe.tau, ls="--", color="k", lw=1)
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("Stage 2\nP(fault)")
    ax[2].set_xlabel("time (s)   red = says FAULT, green = says transient / OK, dashed = threshold")
    fig.tight_layout()
    out_png = Path(__file__).resolve().parent.parent / "Plots" / f"demo_live_{fname[:-4]}.png"
    fig.savefig(out_png, dpi=120)
    print(f"  figure saved: {out_png}")


def main():
    meta, flights = load_cache(C.CACHE_FILE)
    pipe = load_pipeline(C.MODELS_DIR / "two_stage_pipeline.joblib", C)
    pipe.audit_s = getattr(pipe, "audit_s", 5.0) or 5.0
    print(f"Loaded two-stage pipeline: Stage 2 threshold tau = {pipe.tau:.2f}")
    if len(sys.argv) > 1:
        sev = sys.argv[2] if len(sys.argv) > 2 else "severe"
        run_one(pipe, meta, flights, sys.argv[1], sev, 7)
    else:
        run_one(pipe, meta, flights, "F0_SV0_SP1_t1_D1_R1.mat", "severe", 7)
        run_one(pipe, meta, flights, "F1_SV2_SP1_t1.mat", "severe", 11)
    plt.show()


if __name__ == "__main__":
    main()
