"""
Final models + unseen-airframe test + latency benchmark + demo flights.

  * trains the two-stage pipeline and the reference-paper baseline on ALL
    drone-D1 flights (clean + wind versions), thresholds tuned by nested LOTO
  * tests both on drones D2 and D3 (healthy, never seen, different airframes),
    clean and with wind -> false-alarm rates on an unseen airframe
  * measures single-decision latency of every component
  * runs the full pipeline on two demo flights for the figures / notebook
Outputs: models_saved/*.joblib, results/final_*.csv, results/demo_*.npz
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import joblib                                              # noqa: E402
import numpy as np                                         # noqa: E402
import pandas as pd                                        # noqa: E402

import config as C                                         # noqa: E402
from baseline_paper import make_baseline_classifier        # noqa: E402
from dataset_builder import load_cache                     # noqa: E402
from dryden_model import add_random_wind                   # noqa: E402
from evaluation import _baseline_xy, _overlap_frac, tune_threshold  # noqa: E402
from models import benchmark_latency, save_pipeline        # noqa: E402
from pipeline import TwoStagePipeline                      # noqa: E402

def latency_only():
    """python train_final.py --latency-only : re-measure latency with the saved models."""
    from models import load_pipeline
    meta, flights = load_cache(C.CACHE_FILE)
    pipe = load_pipeline(C.MODELS_DIR / "two_stage_pipeline.joblib", C)
    pipe.audit_s = 5.0
    clf_b = joblib.load(C.MODELS_DIR / "baseline_clean.joblib")["model"]
    clf_b.named_estimators_["rf"].n_jobs = 1
    i = int(meta.index[(meta.filename == "F0_SV0_SP1_t1_D1_R1.mat")][0])
    lat = pd.DataFrame(benchmark_latency(pipe, clf_b, flights[i], C))
    lat.to_csv(C.RESULTS_DIR / "latency.csv", index=False)
    print(lat.round(4).to_string(index=False))


if __name__ == "__main__" and "--latency-only" in sys.argv:
    latency_only()
    sys.exit(0)

if __name__ == "__main__":
    C.ensure_dirs()
    meta, flights = load_cache(C.CACHE_FILE)
    with open(C.RESULTS_DIR / "versions.pkl", "rb") as f:
        versions = pickle.load(f)
    d1 = set(meta.index[meta.drone == C.MAIN_DRONE])
    other = set(meta.index[meta.drone != C.MAIN_DRONE])

    # ---------------------------------------------------------------- pipeline
    pipe = TwoStagePipeline(C).fit(meta, versions, d1)
    save_pipeline(pipe, C.MODELS_DIR / "two_stage_pipeline.joblib")

    # ---------------------------------------------------------------- baseline
    idx_d1 = [k for k, v in enumerate(versions) if v["flight"] in d1]
    idx_d1_clean = [k for k in idx_d1 if not versions[k]["is_windy"]]
    baselines = {}
    for name, idx in [("baseline_clean", idx_d1_clean), ("baseline_wind_aug", idx_d1)]:
        X, y, g = _baseline_xy(versions, idx, meta, "binary")
        oof = np.full(len(y), np.nan)
        for t in np.unique(g):
            m = g != t
            oof[~m] = make_baseline_classifier(C.SEED).fit(X[m], y[m]).predict_proba(X[~m])[:, 1]
        tau = tune_threshold(oof, y == 1)
        clf = make_baseline_classifier(C.SEED).fit(X, y)
        baselines[name] = (clf, tau)
        joblib.dump({"model": clf, "tau": tau}, C.MODELS_DIR / f"{name}.joblib", compress=3)
        print(f"{name}: tau={tau:.2f}")

    # ------------------------------------------------- unseen airframes D2 / D3
    rows = []
    for k, v in enumerate(versions):
        if v["flight"] not in other:
            continue
        raw = flights[v["flight"]]
        if v["is_windy"]:                     # regenerate the identical wind version from its seed
            rng = np.random.default_rng([C.SEED, v["flight"], v["version"]])
            from scenarios import SEVERITIES
            sev = SEVERITIES[(v["flight"] * C.WIND_VERSIONS_PER_FLIGHT + v["version"] - 1) % 3]
            raw, _ = add_random_wind(raw, C.FS, rng, severity=sev, cfg=C)
        out = pipe.process_flight(raw)
        ev = out["events"]
        for _, e in ev.iterrows():
            s = int(e["onset_s"] * C.FS)
            inw = v["wind"] is not None and _overlap_frac(s, s + int(C.STAGE2_BUFFER_S * C.FS),
                                                          v["wind"]["start"], v["wind"]["end"]) >= 0.5
            rows.append({"method": "two_stage_pipeline", "flight": v["flight"], "version": v["version"],
                         "drone": meta.loc[v["flight"], "drone"], "is_windy": v["is_windy"],
                         "in_wind": inw, "pred_fault": bool(e["fault"])})
        for name, (clf, tau) in baselines.items():
            p = clf.predict_proba(v["baseline_X"])[:, 1]
            for a, pf in zip(v["baseline_starts"], p):
                inw = v["wind"] is not None and _overlap_frac(a, a + v["baseline_win"], v["wind"]["start"],
                                                              v["wind"]["end"]) >= 0.5
                rows.append({"method": name, "flight": v["flight"], "version": v["version"],
                             "drone": meta.loc[v["flight"], "drone"], "is_windy": v["is_windy"],
                             "in_wind": inw, "pred_fault": bool(pf >= tau)})
    un = pd.DataFrame(rows)
    un.to_csv(C.RESULTS_DIR / "final_unseen_airframe_records.csv", index=False)
    summ = []
    for m, g in un.groupby("method"):
        for label, gg in [("clean", g[~g.is_windy]), ("wind - during episode", g[g.in_wind]),
                          ("wind - outside episode", g[g.is_windy & ~g.in_wind])]:
            summ.append({"method": m, "condition": label, "n_decisions": len(gg),
                         "false_alarm_rate": gg.pred_fault.mean()})
    summ = pd.DataFrame(summ)
    summ.to_csv(C.RESULTS_DIR / "final_unseen_airframe_summary.csv", index=False)
    print("\nUnseen airframes (D2, D3 - healthy):\n", summ.round(3).to_string(index=False))

    # ---------------------------------------------------------------- latency
    clf_b = baselines["baseline_clean"][0]
    clf_b.named_estimators_["rf"].n_jobs = 1
    demo_idx = int(meta.index[(meta.filename == "F0_SV0_SP1_t1_D1_R1.mat")][0])
    lat = pd.DataFrame(benchmark_latency(pipe, clf_b, flights[demo_idx], C))
    lat.to_csv(C.RESULTS_DIR / "latency.csv", index=False)
    print("\nLatency:\n", lat.round(3).to_string(index=False))

    # ------------------------------------------------------------ demo flights
    # NOTE: demo flights are part of the training data of these final models;
    # they illustrate the mechanics only. Unbiased numbers come from LOTO.
    for tag, fname, sev, seed in [("healthy_wind", "F0_SV0_SP1_t1_D1_R1.mat", "severe", 7),
                                  ("faulty_wind", "F1_SV2_SP1_t1.mat", "moderate", 11)]:
        i = int(meta.index[meta.filename == fname][0])
        raw_w, info = add_random_wind(flights[i], C.FS, np.random.default_rng(seed), severity=sev, cfg=C)
        out = pipe.process_flight(raw_w)
        np.savez_compressed(C.RESULTS_DIR / f"demo_{tag}.npz",
                            raw_clean=flights[i][:, [0, 2]], raw_wind=raw_w[:, [0, 2]],
                            hf=out["hf"][:, [0, 2]], lf=out["lf"][:, [0, 2]],
                            win_t=out["window_starts_s"], s1=out["stage1_score"],
                            s1_thr=out["stage1_threshold"], wind_v=info["wind_velocity"],
                            wind_start=info["start"], wind_end=info["end"],
                            ev_onset=out["events"]["onset_s"].values,
                            ev_p=out["events"]["p_fault"].values,
                            ev_trig=out["events"]["triggered"].values,
                            tau=pipe.tau, verdict=out["verdict"], fname=fname,
                            severity=sev, mean_wind=info["mean_wind_mps"])
        print(f"demo {tag}: {fname} + {sev} wind -> verdict {out['verdict']} "
              f"({out['fault_fraction']:.0%} of {len(out['events'])} events say fault)")
    print("Final models saved in", C.MODELS_DIR)
