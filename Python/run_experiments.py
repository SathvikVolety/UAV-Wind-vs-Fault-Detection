"""
Runs the complete study and saves every raw result to Python/results/.

    python build_cache.py        # once (extracts the 130 flights)
    python run_experiments.py    # ~30-40 min on 2 CPU cores, much faster on a Ryzen 7
    python make_report.py        # tables + figures from the saved results
    python train_final.py        # final models (all D1 data), unseen-airframe test, latency

Steps
  1. build clean + wind versions of all flights (cached in results/versions.pkl)
  2. Leave-One-Trajectory-Out cross-validation (5 folds) of
       - proposed two-stage pipeline (+ ablations: Stage 1 features, buffer
         length 1/2/3/5 s, periodic audit on/off, Stage 2 with only TS/R_rec)
       - reference-paper baseline trained on clean data
       - reference-paper baseline trained on clean + wind-augmented data
       - reference-paper 4-class classifier on clean data (sanity check)
  3. evaluation-protocol study: random-window CV vs flight-grouped CV vs LOTO
"""

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np                                        # noqa: E402
import pandas as pd                                       # noqa: E402

import config as C                                        # noqa: E402
from dataset_builder import load_cache                    # noqa: E402
from evaluation import run_fold                           # noqa: E402
from scenarios import build_all_versions                  # noqa: E402


def get_versions(meta, flights, rebuild=False):
    path = C.RESULTS_DIR / "versions.pkl"
    if path.exists() and not rebuild:
        print(f"Loading cached flight versions from {path}")
        with open(path, "rb") as f:
            return pickle.load(f)
    print("Building clean + wind versions of every flight ...")
    versions = build_all_versions(meta, flights, C, n_wind_versions=C.WIND_VERSIONS_PER_FLIGHT)
    with open(path, "wb") as f:
        pickle.dump(versions, f, protocol=4)
    return versions


def protocol_study(meta, versions):
    """Why the published 97.9 % is optimistic: same features, three CV protocols."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    clean = [v for v in versions if not v["is_windy"] and meta.loc[v["flight"], "drone"] == C.MAIN_DRONE]
    rows = []
    for sp in ["SP1", "all"]:
        X, y, g, fl = [], [], [], []
        for v in clean:
            m = meta.loc[v["flight"]]
            if sp != "all" and m.speed_profile != sp:
                continue
            n = len(v["baseline_X"])
            X.append(v["baseline_X"]); y += [m.fault_class] * n
            g += [m.trajectory] * n; fl += [v["flight"]] * n
        X, y, g, fl = np.vstack(X), np.array(y), np.array(g), np.array(fl)
        for task, yy in [("4-class", y), ("binary", (y != "F0").astype(int))]:
            def cv(splits):
                acc = []
                for tr, te in splits:
                    m = RandomForestClassifier(300, n_jobs=-1, random_state=C.SEED,
                                               class_weight="balanced_subsample").fit(X[tr], yy[tr])
                    acc.append(balanced_accuracy_score(yy[te], m.predict(X[te])))
                return float(np.mean(acc)), float(np.std(acc))
            r1 = cv(StratifiedKFold(5, shuffle=True, random_state=C.SEED).split(X, yy))
            r2 = cv(GroupKFold(5).split(X, yy, fl))
            r3 = cv([(np.where(g != t)[0], np.where(g == t)[0]) for t in C.TRAJECTORIES])
            for name, (mu, sd) in [("random window 5-fold (leaky)", r1),
                                   ("flight-grouped 5-fold", r2),
                                   ("leave-one-trajectory-out", r3)]:
                rows.append({"speed_profiles": sp, "task": task, "protocol": name,
                             "balanced_accuracy_mean": mu, "balanced_accuracy_std": sd,
                             "n_windows": len(X)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    C.ensure_dirs()
    t0 = time.time()
    meta, flights = load_cache(C.CACHE_FILE)
    versions = get_versions(meta, flights, rebuild="--rebuild" in sys.argv)
    del flights

    all_res = {"s1_windows": [], "events": [], "baseline": [], "importances": []}
    for traj in C.TRAJECTORIES:
        print(f"\n=== Fold: test trajectory {traj} ({C.TRAJECTORY_NAMES[traj]}) "
              f"[{time.time() - t0:.0f}s]", flush=True)
        res = run_fold(meta, versions, traj, C, buffers=tuple(C.STAGE2_BUFFER_ABLATION),
                       stage1_sets=("energy", "full"), audit_s=5.0, run_baselines=True)
        for k in all_res:
            all_res[k].append(res[k])
        with open(C.RESULTS_DIR / f"fold_{traj}.pkl", "wb") as f:
            pickle.dump(res, f, protocol=4)

    out = {k: pd.concat(v, ignore_index=True) for k, v in all_res.items()}
    for k, df in out.items():
        df.to_csv(C.RESULTS_DIR / f"records_{k}.csv.gz", index=False)
    print(f"\nLOTO done [{time.time() - t0:.0f}s]. Running protocol study ...", flush=True)
    protocol_study(meta, versions).to_csv(C.RESULTS_DIR / "protocol_study.csv", index=False)
    wind = pd.DataFrame([dict(flight=v["flight"], version=v["version"], **v["wind"])
                         for v in versions if v["wind"] is not None])
    wind.to_csv(C.RESULTS_DIR / "wind_episodes.csv", index=False)
    meta.to_csv(C.RESULTS_DIR / "flight_index.csv", index=False)
    print(f"All done in {time.time() - t0:.0f}s. Results in {C.RESULTS_DIR}")
