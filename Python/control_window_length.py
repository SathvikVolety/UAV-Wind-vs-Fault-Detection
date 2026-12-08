"""
Fairness control: is the pipeline better only because it sees more data?

The two-stage pipeline decides from 5 s of signal (2 s pre-window + 3 s buffer),
the reference-paper baseline from 2-s windows. Here the wind-augmented baseline
is re-run with 5-s windows (hop 2.5 s), same features, same stacked classifier,
same nested-LOTO threshold tuning, same wind scenarios (regenerated from the
same seeds). If it matches the pipeline, the gain comes from temporal context,
not from the two-stage design.

    python control_window_length.py   (~10 min)  -> results/tables/13_control_5s_baseline.csv
"""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np                                             # noqa: E402
import pandas as pd                                            # noqa: E402

import config as C                                             # noqa: E402
from baseline_paper import paper_features                      # noqa: E402
from dataset_builder import load_cache                         # noqa: E402
from dryden_model import add_random_wind                       # noqa: E402
from evaluation import _baseline_records                       # noqa: E402
from scenarios import SEVERITIES                               # noqa: E402

WIN_S, HOP_S = 5.0, 2.5

if __name__ == "__main__":
    import make_report as MR
    meta, flights = load_cache(C.CACHE_FILE)
    with open(C.RESULTS_DIR / "versions.pkl", "rb") as f:
        versions = pickle.load(f)
    d1 = set(meta.index[meta.drone == C.MAIN_DRONE])
    vs = []
    for v in versions:
        if v["flight"] not in d1:
            continue
        raw = flights[v["flight"]]
        if v["is_windy"]:
            rng = np.random.default_rng([C.SEED, v["flight"], v["version"]])
            sev = SEVERITIES[(v["flight"] * C.WIND_VERSIONS_PER_FLIGHT + v["version"] - 1) % 3]
            raw, info = add_random_wind(raw, C.FS, rng, severity=sev, cfg=C)
            assert info["start"] - int(C.FILTER_SETTLE_S * C.FS) == v["wind"]["start"]   # identical wind
        X, starts = paper_features(raw, C.FS, WIN_S, HOP_S, C.FILTER_SETTLE_S)
        vs.append({"flight": v["flight"], "version": v["version"], "is_windy": v["is_windy"],
                   "wind": v["wind"], "baseline_X": X, "baseline_starts": starts,
                   "baseline_win": int(WIN_S * C.FS)})
    print(f"features for {len(vs)} versions ready", flush=True)
    recs = []
    for traj in C.TRAJECTORIES:
        tr = [k for k, v in enumerate(vs) if meta.loc[v["flight"], "trajectory"] != traj]
        te = [k for k, v in enumerate(vs) if meta.loc[v["flight"], "trajectory"] == traj]
        _, r = _baseline_records(vs, tr, te, meta, traj, "baseline_wind_aug_5s", C)
        recs.append(r)
        print(f"  fold {traj} done", flush=True)
    rec = pd.concat(recs, ignore_index=True)
    rec.to_csv(C.RESULTS_DIR / "records_control_5s.csv.gz", index=False)
    rec = MR.attach(rec, meta)
    rec["proba_fault"] = rec["proba_fault"].astype(float)
    row = MR.metrics_block(rec, "Baseline + wind augmentation, 5-s windows (control)")
    row.update(MR.flight_level(rec, row["method"]))
    main = pd.read_csv(C.RESULTS_DIR / "tables" / "01_main_results_decision_level.csv")
    out = pd.concat([main, pd.DataFrame([row])[main.columns]], ignore_index=True)
    out.to_csv(C.RESULTS_DIR / "tables" / "13_control_5s_baseline.csv", index=False)
    print(out.set_index("method").T.round(3).to_string())
