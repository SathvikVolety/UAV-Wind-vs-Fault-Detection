"""
LIVE DEMO of the full system: detection -> confirmation -> diagnosis -> wind estimate -> action.

    python demo_response.py                              healthy + faulty flight, severe wind
    python demo_response.py F3_SV3_SP1_t2.mat moderate    any flight + wind level (light/moderate/severe)

For each flight it prints the decision timeline (one line per Stage 2 decision) and the
final action, runs the wind-aware mission check, and saves a figure to
../Plots/response_<flight>.png.

Needs models_saved/two_stage_pipeline.joblib and models_saved/extension_models.joblib
(made by train_final.py and run_extension.py). The saved models were trained on all
drone-D1 flights, so this shows HOW the system responds; accuracy comes from the
leave-one-trajectory-out results (results/extension/).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import joblib                                              # noqa: E402
import matplotlib.pyplot as plt                            # noqa: E402
import numpy as np                                         # noqa: E402

import config as C                                         # noqa: E402
from dataset_builder import load_cache                     # noqa: E402
from dryden_model import add_random_wind                   # noqa: E402
from models import load_pipeline                           # noqa: E402
from response import ResponseSystem                        # noqa: E402

COL = {"NORMAL": "tab:green", "WIND MODE": "tab:blue", "SUSPECT (not confirmed)": "tab:orange",
       "CONFIRMED FAULT": "tab:red"}
MISSION = {"distance_m": 1200.0, "deadline_s": 200.0, "cruise_mps": 10.0, "max_mps": 15.0}


def run(sysm, meta, flights, fname, severity, seed):
    i = int(meta.index[meta.filename == fname][0])
    raw, info = add_random_wind(flights[i], C.FS, np.random.default_rng(seed), severity=severity, cfg=C)
    truth = "HEALTHY" if fname.startswith("F0") else f"FAULTY ({C.CLASS_LABELS[fname[:2]]}, severity {fname[5]})"
    out = sysm.process_flight(raw, mission=MISSION)
    tl = out["timeline"]
    print(f"\n=== {fname}   true: {truth}   + {severity} wind {info['mean_wind_mps']:.1f} m/s "
          f"from {info['start'] / C.FS:.0f} to {info['end'] / C.FS:.0f} s ===")
    print("  time(s)  P(fault)  decision    wind est.  state")
    for _, r in tl.iterrows():
        print(f"  {r.time_s:6.1f}   {r.p_fault:6.2f}    {'FAULT' if r.fault else 'transient':9s}  "
              f"{r.wind_mps:5.1f} m/s  {r.state}")
    print(f"  RESULT: {out['summary']}")
    print(f"  ACTION: {out['action']}")
    if "mission" in out:
        print(f"  MISSION CHECK (1.2 km to go, 200 s deadline, cruise 10 m/s, max 15 m/s): {out['mission']['decision']}")

    t = np.arange(len(raw)) / C.FS
    fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    ax[0].plot(t, raw[:, 0], lw=0.3, color="0.3")
    ax[0].set_ylabel("x accel\n(m/s$^2$)")
    ax[1].plot(out["s1_time"], out["s1_score"], lw=0.6, color="tab:orange")
    ax[1].axhline(out["s1_threshold"], ls="--", color="k", lw=1)
    ax[1].set_ylabel("Stage 1\nanomaly score")
    for st, c in COL.items():
        m = tl.state == st
        ax[2].scatter(tl.time_s[m], tl.p_fault[m], c=c, s=45, label=st, zorder=3)
    ax[2].axhline(out["tau"], ls="--", color="k", lw=1)
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("Stage 2\nP(fault)")
    ax[2].legend(fontsize=8, ncol=4, loc="upper left", frameon=False)
    ax[3].plot(tl.time_s, tl.wind_mps, "o-", color="tab:blue", ms=4)
    ax[3].axhline(info["mean_wind_mps"], ls=":", color="tab:blue", lw=1)
    ax[3].set_ylabel("estimated\nwind (m/s)")
    ax[3].set_xlabel("time (s)   dotted line = true mean wind of the episode")
    for a in ax:
        a.axvspan(info["start"] / C.FS, info["end"] / C.FS, color="tab:blue", alpha=0.10)
    ax[0].set_title(f"{fname} ({truth}) + {severity} wind  ->  {out['action']}")
    fig.tight_layout()
    p = C.PLOTS_DIR / f"response_{fname[:-4]}.png"
    fig.savefig(p, dpi=120)
    print(f"  figure saved: {p}")


def main():
    meta, flights = load_cache(C.CACHE_FILE)
    pipe = load_pipeline(C.MODELS_DIR / "two_stage_pipeline.joblib", C)
    sysm = ResponseSystem(pipe, joblib.load(C.MODELS_DIR / "extension_models.joblib"), C)
    if len(sys.argv) > 1:
        run(sysm, meta, flights, sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "severe", 7)
    else:
        run(sysm, meta, flights, "F0_SV0_SP1_t1_D1_R1.mat", "severe", 7)
        run(sysm, meta, flights, "F2_SV3_SP1_t1.mat", "severe", 11)
    plt.show()


if __name__ == "__main__":
    main()
