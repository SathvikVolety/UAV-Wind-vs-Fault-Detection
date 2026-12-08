"""
EXTENSION: what happens AFTER the two-stage pipeline makes a decision.

    python run_extension.py        (~15-25 min on 2 cores; results in results/extension/)

The base project answers "is this disturbance a persistent fault or a transient?".
A drone then has to ACT on that answer. This script adds and evaluates (all with the
same leave-one-trajectory-out protocol as the main study, so nothing is tested on a
flight path it was trained on):

  E1  Model comparison for Stage 2 - same 61 features, same folds, same threshold
      tuning: Logistic Regression, k-NN, SVM (RBF), MLP, Gradient Boosting, Random
      Forest. Shows with data why we use a Random Forest.
  E2  Fault confirmation (k-of-n voting). A single "fault" decision may be a false
      positive, so the drone only acts when k of the last n decisions say fault.
      Measures false confirmations on healthy flights vs time-to-confirm on faulty ones.
  E3  Stage 3 diagnosis: once a fault is confirmed, WHICH fault (edge cut / crack /
      surface cut) and HOW SEVERE (SV1-SV3). Random Forest, per event and per flight.
  E4  Wind estimation: when Stage 2 says "transient", HOW STRONG is the wind?
      Random Forest regressor on the same 61 features -> mean wind speed (m/s).
      Feeds the wind-aware mission check (will the drone still arrive on time?).
  E5  End-to-end response policy on whole test flights: continue / wind mode /
      return-to-home / land now, and how often each flight gets the right action.

Also trains the final Stage 3 + wind models on all drone-D1 data for demo_live.py
(models_saved/extension_models.joblib).
"""

import pickle
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore")

import joblib                                                    # noqa: E402
import numpy as np                                               # noqa: E402
import pandas as pd                                              # noqa: E402
from sklearn.ensemble import (HistGradientBoostingClassifier,   # noqa: E402
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.linear_model import LogisticRegression              # noqa: E402
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,  # noqa: E402
                             mean_absolute_error, r2_score, roc_auc_score)
from sklearn.neighbors import KNeighborsClassifier               # noqa: E402
from sklearn.neural_network import MLPClassifier                 # noqa: E402
from sklearn.pipeline import make_pipeline                       # noqa: E402
from sklearn.preprocessing import StandardScaler                 # noqa: E402
from sklearn.svm import SVC                                      # noqa: E402

import config as C                                               # noqa: E402
from dataset_builder import load_cache                           # noqa: E402
from dryden_model import add_random_wind                         # noqa: E402
from evaluation import build_events, fit_scaler, fit_stage1, tune_threshold  # noqa: E402
from features_stage1 import compute_window_stats, stage1_matrix  # noqa: E402
from preprocessing import band_iqr, decompose                    # noqa: E402
from scenarios import SEVERITIES                                 # noqa: E402

OUT = C.RESULTS_DIR / "extension"
FAULT_NAMES = {"F1": "Edge cut", "F2": "Crack", "F3": "Surface cut"}
_G = {}


# ----------------------------------------------------------------- versions
def _one_version(args):
    i, v = args
    acc = _G["flights"][i]
    wind, x = None, acc
    if v > 0:
        rng = np.random.default_rng([C.SEED, i, v])          # same seeds as run_experiments.py
        sev = SEVERITIES[(i * C.WIND_VERSIONS_PER_FLIGHT + v - 1) % 3]
        x, info = add_random_wind(acc, C.FS, rng, severity=sev, cfg=C)
        off = int(C.FILTER_SETTLE_S * C.FS)
        wind = {"start": info["start"] - off, "end": info["end"] - off, "severity": info["severity"],
                "mean_wind_mps": info["mean_wind_mps"]}
    dec = decompose(x, C.FS, C.HF_BAND, C.LF_BAND, C.HF_ORDER, C.LF_ORDER, C.FILTER_SETTLE_S)
    return {"stats": compute_window_stats(dec, C.FS, C.STAGE1_WINDOW_S, C.STAGE1_HOP_S),
            "n_samples": len(dec["hf"]), "iqr_hf": band_iqr(dec["hf"]), "iqr_lf": band_iqr(dec["lf"]),
            "wind": wind, "flight": i, "version": v, "is_windy": v > 0}


def _init(flights):
    _G["flights"] = flights


def get_versions(meta, flights):
    path = C.RESULTS_DIR / "versions_light.pkl"
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    jobs = [(i, v) for i in range(len(flights)) for v in range(C.WIND_VERSIONS_PER_FLIGHT + 1)]
    t0 = time.time()
    with Pool(2, initializer=_init, initargs=(flights,)) as p:
        versions = p.map(_one_version, jobs, chunksize=6)
    print(f"built {len(versions)} flight versions in {time.time() - t0:.0f}s", flush=True)
    with open(path, "wb") as f:
        pickle.dump(versions, f, protocol=4)
    return versions


def add_wind_truth(ev, versions, vidx):
    """Attach mean wind speed / severity of the version each event came from."""
    ev["_mean_wind"] = [versions[vidx[(f, v)]]["wind"]["mean_wind_mps"] if versions[vidx[(f, v)]]["wind"] else 0.0
                        for f, v in zip(ev["_flight"], ev["_version"])]
    ev["_wind_sev"] = [versions[vidx[(f, v)]]["wind"]["severity"] if versions[vidx[(f, v)]]["wind"] else "none"
                       for f, v in zip(ev["_flight"], ev["_version"])]
    return ev


# ------------------------------------------------------------- event tables
def fold_events(meta, versions, vidx):
    main = meta[meta.drone == C.MAIN_DRONE]
    folds = {}
    for t in C.TRAJECTORIES:
        t0 = time.time()
        train_f = set(main.index[main.trajectory != t])
        test_f = set(main.index[main.trajectory == t])
        healthy = [i for i in train_f if not meta.loc[i, "is_faulty"]]
        _, log_scales = fit_scaler(versions, healthy)
        rng = np.random.default_rng([C.SEED, C.TRAJECTORIES.index(t)])
        trig = fit_stage1(versions, healthy, log_scales, C, "energy", rng)
        idx_tr = [k for k, v in enumerate(versions) if v["flight"] in train_f]
        idx_te = [k for k, v in enumerate(versions) if v["flight"] in test_f]
        scores = {k: trig.score(stage1_matrix(versions[k]["stats"], log_scales, "energy")) for k in idx_tr + idx_te}
        ev_tr = add_wind_truth(build_events(versions, idx_tr, scores, trig, log_scales, meta, C, 3.0, 5.0), versions, vidx)
        ev_te = add_wind_truth(build_events(versions, idx_te, scores, trig, log_scales, meta, C, 3.0, 5.0), versions, vidx)
        folds[t] = (ev_tr, ev_te)
        print(f"  fold {t}: {len(ev_tr)} train / {len(ev_te)} test events ({time.time() - t0:.0f}s)", flush=True)
    return folds


# ---------------------------------------------------------------- E1 models
def make_models():
    return {
        "Logistic Regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(
            max_iter=3000, class_weight="balanced", C=1.0)),
        "k-NN (k=15)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(15, weights="distance")),
        "SVM (RBF)": lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True,
                                                                 class_weight="balanced", random_state=C.SEED)),
        "MLP neural net": lambda: make_pipeline(StandardScaler(), MLPClassifier(
            (64, 32), alpha=1e-3, max_iter=600, early_stopping=True, random_state=C.SEED)),
        "Gradient Boosting": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                                     class_weight="balanced", random_state=C.SEED),
        "Random Forest (ours)": lambda: RandomForestClassifier(200, min_samples_leaf=2, max_features="sqrt",
                                                               class_weight="balanced_subsample",
                                                               random_state=C.SEED, n_jobs=2),
    }


def _p_fault(model, X):
    cls = list(model.classes_)
    return model.predict_proba(X)[:, cls.index(1)]


def decision_metrics(df, p_col="p", pred_col="pred"):
    fault = df._label == C.LABEL_FAULT
    calm, wind = ~df._is_windy, df._in_wind
    r = {}
    for name, m in [("calm", calm), ("wind", wind)]:
        far = df.loc[m & ~fault, pred_col].mean()
        det = df.loc[m & fault, pred_col].mean()
        r[f"FAR_{name}"] = far
        r[f"detection_{name}"] = det
        r[f"bal_acc_{name}"] = 0.5 * (det + 1 - far)
        r[f"AUC_{name}"] = roc_auc_score(fault[m], df.loc[m, p_col])
    return r


def e1_model_comparison(meta, folds, cols):
    rows, preds = [], []
    for name, mk in make_models().items():
        t0 = time.time()
        parts = []
        for t, (tr, te) in folds.items():
            Xtr, ytr = tr[cols].values.astype(np.float32), tr._label.values
            g = meta.loc[tr._flight.values, "trajectory"].values
            oof = np.full(len(ytr), np.nan)
            for tt in np.unique(g):                     # nested LOTO -> threshold, same as main study
                m = g != tt
                oof[~m] = _p_fault(mk().fit(Xtr[m], (ytr[m] == 1).astype(int)), Xtr[~m])
            tau = tune_threshold(oof, ytr == 1)
            mdl = mk().fit(Xtr, (ytr == 1).astype(int))
            t1 = time.perf_counter()
            p = _p_fault(mdl, te[cols].values.astype(np.float32))
            infer_ms = 1000 * (time.perf_counter() - t1) / max(1, len(te))
            d = te[["_flight", "_version", "_is_windy", "_in_wind", "_label", "_onset"]].copy()
            d["p"], d["tau"], d["pred"], d["fold"], d["model"] = p, tau, p >= tau, t, name
            d["infer_ms"] = infer_ms
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        preds.append(d)
        r = decision_metrics(d)
        r.update({"model": name, "infer_ms_per_event": d.infer_ms.mean(), "total_time_s": time.time() - t0})
        rows.append(r)
        print(f"  E1 {name:22s} bal.acc calm {r['bal_acc_calm']:.3f} wind {r['bal_acc_wind']:.3f} "
              f"FAR wind {r['FAR_wind']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows)[["model", "bal_acc_calm", "bal_acc_wind", "AUC_calm", "AUC_wind", "FAR_calm",
                              "FAR_wind", "detection_calm", "detection_wind", "infer_ms_per_event", "total_time_s"]]
    return res, pd.concat(preds, ignore_index=True)


# ------------------------------------------------------- E2 k-of-n confirm
KN = [(1, 1), (2, 2), (2, 3), (3, 3), (3, 4), (3, 5), (4, 5)]


def confirm_time(decisions, times, k, n):
    """Time of the first decision at which >= k of the last n decisions say fault (None = never)."""
    d = np.asarray(decisions, int)
    for j in range(len(d)):
        if d[max(0, j - n + 1): j + 1].sum() >= k:
            return float(times[j])
    return None


def e2_confirmation(rf_preds, meta):
    rows = []
    rf_preds = rf_preds.sort_values(["_flight", "_version", "_onset"])
    for k, n in KN:
        per = []
        for (f, v), g in rf_preds.groupby(["_flight", "_version"]):
            t = g._onset.values / C.FS + C.STAGE2_BUFFER_S
            ct = confirm_time(g.pred.values, t, k, n)
            per.append({"flight": f, "version": v, "faulty": bool(meta.loc[f, "is_faulty"]), "windy": v > 0,
                        "confirmed": ct is not None, "t_confirm": ct})
        per = pd.DataFrame(per)
        h, fa = per[~per.faulty], per[per.faulty]
        rows.append({"rule": f"{k} of {n}", "k": k, "n": n,
                     "false_confirm_healthy_calm": h[~h.windy].confirmed.mean(),
                     "false_confirm_healthy_wind": h[h.windy].confirmed.mean(),
                     "fault_confirmed_calm": fa[~fa.windy].confirmed.mean(),
                     "fault_confirmed_wind": fa[fa.windy].confirmed.mean(),
                     "median_time_to_confirm_s": fa.t_confirm.median()})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- E3 diagnosis
def rf_clf():
    return RandomForestClassifier(300, min_samples_leaf=2, max_features="sqrt", class_weight="balanced",
                                  random_state=C.SEED, n_jobs=2)


def e3_diagnosis(meta, folds, cols):
    out = {}
    for target in ["fault_class", "severity"]:
        parts = []
        for t, (tr, te) in folds.items():
            trf, tef = tr[tr._label == C.LABEL_FAULT], te[te._label == C.LABEL_FAULT]
            ytr = meta.loc[trf._flight.values, target].astype(str).values
            mdl = rf_clf().fit(trf[cols].values.astype(np.float32), ytr)
            d = tef[["_flight", "_version", "_is_windy"]].copy()
            d["true"] = meta.loc[tef._flight.values, target].astype(str).values
            d["pred"] = mdl.predict(tef[cols].values.astype(np.float32))
            d["fold"] = t
            parts.append(d)
        d = pd.concat(parts, ignore_index=True)
        fl = d.groupby(["_flight", "_version"]).agg(true=("true", "first"),
                                                    pred=("pred", lambda s: s.value_counts().index[0])).reset_index()
        labels = sorted(d.true.unique())
        out[target] = {
            "event_bal_acc": balanced_accuracy_score(d.true, d.pred),
            "event_bal_acc_calm": balanced_accuracy_score(d[~d._is_windy].true, d[~d._is_windy].pred),
            "event_bal_acc_wind": balanced_accuracy_score(d[d._is_windy].true, d[d._is_windy].pred),
            "flight_bal_acc": balanced_accuracy_score(fl.true, fl.pred),
            "chance": 1 / len(labels), "labels": labels,
            "cm_flight": confusion_matrix(fl.true, fl.pred, labels=labels),
            "cm_event": confusion_matrix(d.true, d.pred, labels=labels),
            "n_events": len(d), "n_flight_versions": len(fl),
        }
        print(f"  E3 {target}: event bal.acc {out[target]['event_bal_acc']:.3f}, flight-vote "
              f"{out[target]['flight_bal_acc']:.3f} (chance {1 / len(labels):.2f})", flush=True)
    return out


# ---------------------------------------------------------- E4 wind speed
def wind_target(ev):
    """Wind speed felt during the event: the episode's mean wind if the event is in it, else 0."""
    return np.where(ev._in_wind, ev._mean_wind, 0.0)


def e4_wind(folds, cols):
    parts, calm_pred = [], []
    for t, (tr, te) in folds.items():
        tew = te[te._in_wind]
        mdl = RandomForestRegressor(300, min_samples_leaf=3, max_features="sqrt", random_state=C.SEED, n_jobs=2)
        mdl.fit(tr[cols].values.astype(np.float32), wind_target(tr))   # calm events -> 0 m/s
        d = tew[["_flight", "_version", "_label", "_wind_sev", "_mean_wind"]].copy()
        d["pred"] = mdl.predict(tew[cols].values.astype(np.float32))
        calm = te[~te._is_windy]
        calm_pred.append(mdl.predict(calm[cols].values.astype(np.float32)))
        d["fold"] = t
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    sev_pred = pd.cut(d.pred, [-1, 4.0, 6.5, 99], labels=["light", "moderate", "severe"]).astype(str)
    r = {"MAE_mps": mean_absolute_error(d._mean_wind, d.pred), "R2": r2_score(d._mean_wind, d.pred),
         "severity_bal_acc": balanced_accuracy_score(d._wind_sev, sev_pred), "n_events": len(d),
         "MAE_healthy": mean_absolute_error(d[d._label == 2]._mean_wind, d[d._label == 2].pred),
         "MAE_faulty": mean_absolute_error(d[d._label == 1]._mean_wind, d[d._label == 1].pred),
         "mean_estimate_calm_mps": float(np.concatenate(calm_pred).mean())}
    print(f"  E4 wind speed: MAE {r['MAE_mps']:.2f} m/s, R2 {r['R2']:.2f}, "
          f"severity bal.acc {r['severity_bal_acc']:.2f}, calm estimate {r['mean_estimate_calm_mps']:.2f} m/s", flush=True)
    return r, d


# ------------------------------------------------------- E5 response policy
def policy_actions(g, k, n, sev_pred=None):
    """Response policy for one flight. Returns final action and the time it was taken."""
    t = g._onset.values / C.FS + C.STAGE2_BUFFER_S
    ct = confirm_time(g.pred.values, t, k, n)
    if ct is not None:
        sev = sev_pred if sev_pred is not None else "2"
        return ("LAND NOW" if sev == "3" else "RETURN TO HOME" if sev == "2" else "CONTINUE + MAINTENANCE FLAG"), ct
    if (~g.pred & g._in_wind).any():
        return "WIND MODE (continue)", None
    return "CONTINUE", None


def e5_policy(meta, rf_preds, diag_preds_by_flight, k, n):
    rows = []
    for (f, v), g in rf_preds.sort_values("_onset").groupby(["_flight", "_version"]):
        sev = diag_preds_by_flight.get((f, v))
        act, ct = policy_actions(g, k, n, sev)
        faulty = bool(meta.loc[f, "is_faulty"])
        right = (act.startswith(("LAND", "RETURN", "CONTINUE +")) if faulty
                 else act in ("CONTINUE", "WIND MODE (continue)"))
        rows.append({"flight": f, "version": v, "faulty": faulty, "windy": v > 0,
                     "true_severity": int(meta.loc[f, "severity"]), "action": act, "t_action_s": ct, "correct": right})
    return pd.DataFrame(rows)


# ------------------------------------------------------------- final models
def train_final(meta, versions, vidx, cols):
    from models import load_pipeline
    pipe = load_pipeline(C.MODELS_DIR / "two_stage_pipeline.joblib", C)
    d1 = set(meta.index[meta.drone == C.MAIN_DRONE])
    idx = [k for k, v in enumerate(versions) if v["flight"] in d1]
    scores = {k: pipe.stage1.score(stage1_matrix(versions[k]["stats"], pipe.log_scales, "energy")) for k in idx}
    ev = add_wind_truth(build_events(versions, idx, scores, pipe.stage1, pipe.log_scales, meta, C, 3.0, 5.0),
                        versions, vidx)
    cols = pipe.feature_names
    evf = ev[ev._label == C.LABEL_FAULT]
    X = evf[cols].values.astype(np.float32)
    type_m = rf_clf().fit(X, meta.loc[evf._flight.values, "fault_class"].values)
    sev_m = rf_clf().fit(X, meta.loc[evf._flight.values, "severity"].astype(str).values)
    evw = ev[ev._in_wind]
    wind_m = RandomForestRegressor(300, min_samples_leaf=3, max_features="sqrt", random_state=C.SEED, n_jobs=2)
    wind_m.fit(ev[cols].values.astype(np.float32), wind_target(ev))
    joblib.dump({"feature_names": cols, "fault_type": type_m, "severity": sev_m, "wind_speed": wind_m,
                 "confirm_k": 4, "confirm_n": 5}, C.MODELS_DIR / "extension_models.joblib", compress=3)
    print(f"  final extension models trained on {len(evf)} fault events and {len(evw)} wind events", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta, flights = load_cache(C.CACHE_FILE)
    versions = get_versions(meta, flights)
    vidx = {(v["flight"], v["version"]): k for k, v in enumerate(versions)}
    print("building Stage 2 event tables per fold ...", flush=True)
    fpath = OUT / "fold_events.pkl"
    if fpath.exists():
        folds = pickle.load(open(fpath, "rb"))
    else:
        folds = fold_events(meta, versions, vidx)
        pickle.dump(folds, open(fpath, "wb"), protocol=4)
    cols = [c for c in folds["t1"][0].columns if not c.startswith("_")]
    print(f"{len(cols)} Stage 2 features", flush=True)

    print("E1 model comparison ...", flush=True)
    e1, preds = e1_model_comparison(meta, folds, cols)
    e1.to_csv(OUT / "E1_model_comparison.csv", index=False)
    preds.to_csv(OUT / "E1_predictions.csv.gz", index=False)
    rf = preds[preds.model == "Random Forest (ours)"].copy()

    print("E2 confirmation ...", flush=True)
    e2 = e2_confirmation(rf, meta)
    e2.to_csv(OUT / "E2_confirmation_k_of_n.csv", index=False)
    print(e2.round(3).to_string(index=False), flush=True)

    print("E3 diagnosis ...", flush=True)
    e3 = e3_diagnosis(meta, folds, cols)
    with open(OUT / "E3_diagnosis.pkl", "wb") as f:
        pickle.dump(e3, f)
    pd.DataFrame([{"target": k, **{kk: vv for kk, vv in v.items() if not kk.startswith(("cm", "labels"))}}
                  for k, v in e3.items()]).to_csv(OUT / "E3_diagnosis.csv", index=False)

    print("E4 wind estimation ...", flush=True)
    e4, e4p = e4_wind(folds, cols)
    pd.DataFrame([e4]).to_csv(OUT / "E4_wind_estimation.csv", index=False)
    e4p.to_csv(OUT / "E4_wind_predictions.csv", index=False)

    print("E5 response policy ...", flush=True)
    # severity per flight version from Stage 3 (LOTO), majority vote over its fault events
    sev_parts = []
    for t, (tr, te) in folds.items():
        trf = tr[tr._label == C.LABEL_FAULT]
        m = rf_clf().fit(trf[cols].values.astype(np.float32), meta.loc[trf._flight.values, "severity"].astype(str).values)
        d = te[["_flight", "_version"]].copy()
        d["sev"] = m.predict(te[cols].values.astype(np.float32))
        sev_parts.append(d)
    sev = pd.concat(sev_parts).groupby(["_flight", "_version"]).sev.agg(lambda s: s.value_counts().index[0]).to_dict()
    e5 = e5_policy(meta, rf, sev, 4, 5)
    e5.to_csv(OUT / "E5_policy_per_flight.csv", index=False)
    summ = e5.groupby(["faulty", "windy"]).agg(n=("correct", "size"), correct=("correct", "mean"),
                                               median_t_action=("t_action_s", "median")).reset_index()
    summ.to_csv(OUT / "E5_policy_summary.csv", index=False)
    print(summ.round(3).to_string(index=False), flush=True)
    print(pd.crosstab([e5.faulty, e5.true_severity], e5.action).to_string(), flush=True)

    print("training final Stage 3 + wind models for the demo ...", flush=True)
    train_final(meta, versions, vidx, cols)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
