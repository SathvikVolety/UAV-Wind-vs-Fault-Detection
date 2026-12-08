"""
Experiment engine: Leave-One-Trajectory-Out (LOTO) cross-validation.

For every fold (test trajectory = one of t1..t5, as in the reference paper):
  1. fit the global robust scaler on healthy CLEAN training flights
  2. Stage 1: fit the Isolation Forest on 70 % of healthy clean training flights,
     calibrate its threshold on the other 30 % (1 % per-window false alarms)
  3. Stage 1 -> events (triggers + periodic audits) on every flight version
  4. Stage 2: Random Forest trained on events of training flights (all four
     scenarios), evaluated on events of the unseen test trajectory
  5. Baselines (reference-paper method): trained on clean data only, and on
     clean + wind-augmented data; evaluated on the same test flights
Every prediction is stored as a row ("decision record"); all metrics are
computed afterwards from the pooled records of the five folds.
"""

import time

import numpy as np
import pandas as pd

from baseline_paper import make_baseline_classifier
from features_stage1 import Stage1Trigger, detect_events, stage1_matrix
from features_stage2 import ORIGINAL_FEATURES, Stage2Classifier, event_features
from preprocessing import GlobalRobustScaler


def _overlap_frac(s, e, ws, we):
    """Fraction of [s, e) that lies inside [ws, we)."""
    return max(0, min(e, we) - max(s, ws)) / max(1, e - s)


def fit_scaler(versions, flight_ids):
    vs = [v for v in versions if v["flight"] in flight_ids and not v["is_windy"]]
    sc = GlobalRobustScaler().fit_from_iqrs(np.stack([v["iqr_hf"] for v in vs]),
                                            np.stack([v["iqr_lf"] for v in vs]))
    return sc, {"hf": sc.log_scale("hf"), "lf": sc.log_scale("lf")}


def fit_stage1(versions, healthy_train_flights, log_scales, cfg, feature_set, rng):
    ids = np.array(sorted(healthy_train_flights))
    rng.shuffle(ids)
    n_cal = max(2, int(round(0.3 * len(ids))))
    cal_ids, fit_ids = set(ids[:n_cal]), set(ids[n_cal:])
    clean = [v for v in versions if not v["is_windy"]]
    X_fit = np.vstack([stage1_matrix(v["stats"], log_scales, feature_set) for v in clean if v["flight"] in fit_ids])
    X_cal = np.vstack([stage1_matrix(v["stats"], log_scales, feature_set) for v in clean if v["flight"] in cal_ids])
    trig = Stage1Trigger(target_far=cfg.STAGE1_TARGET_FAR, n_estimators=cfg.STAGE1_N_ESTIMATORS,
                         max_train=cfg.STAGE1_MAX_TRAIN_WINDOWS, random_state=cfg.SEED).fit(X_fit, X_cal)
    return trig


def stage1_window_records(versions, trig, log_scales, feature_set, fold, flights_in_test, meta):
    """Per-window Stage 1 flags for all versions (kept for window-level metrics)."""
    out_scores, rows = {}, []
    for k, v in enumerate(versions):
        X = stage1_matrix(v["stats"], log_scales, feature_set)
        s = trig.score(X)
        out_scores[k] = s
        if v["flight"] not in flights_in_test:
            continue
        starts, win = v["stats"]["starts"], v["stats"]["win"]
        flags = s > trig.threshold_
        if v["wind"] is not None:
            ws, we = v["wind"]["start"], v["wind"]["end"]
            inw = np.array([_overlap_frac(a, a + win, ws, we) >= 0.5 for a in starts])
        else:
            inw = np.zeros(len(starts), bool)
        rows.append(pd.DataFrame({"fold": fold, "feature_set": feature_set, "flight": v["flight"],
                                  "version": v["version"], "is_windy": v["is_windy"],
                                  "in_wind": inw, "flag": flags}))
    return out_scores, pd.concat(rows, ignore_index=True)


def build_events(versions, idx_list, scores, trig, log_scales, meta, cfg, buffer_s, audit_s):
    """Stage 2 feature rows for every event of the selected versions."""
    fs = cfg.FS
    rows = []
    for k in idx_list:
        v = versions[k]
        st = v["stats"]
        flags = scores[k] > trig.threshold_
        evs = detect_events(flags, st["starts"], st["win"], v["n_samples"], fs,
                            pre_s=cfg.STAGE2_PRE_S, buffer_s=buffer_s,
                            debounce=cfg.STAGE1_DEBOUNCE, audit_s=audit_s)
        is_faulty = bool(meta.loc[v["flight"], "is_faulty"])
        for ev in evs:
            f = event_features(st, log_scales, ev["onset"], fs, cfg.STAGE2_PRE_S, buffer_s,
                               ev["triggered"], s1_scores=scores[k])
            if f is None:
                continue
            b0, b1 = ev["onset"], ev["onset"] + int(buffer_s * fs)
            in_wind = (v["wind"] is not None and
                       _overlap_frac(b0, b1, v["wind"]["start"], v["wind"]["end"]) >= 0.5)
            f.update({"_flight": v["flight"], "_version": v["version"], "_is_windy": v["is_windy"],
                      "_in_wind": in_wind, "_triggered": ev["triggered"], "_onset": ev["onset"],
                      "_label": cfg.LABEL_FAULT if is_faulty else cfg.LABEL_TRANSIENT})
            rows.append(f)
    return pd.DataFrame(rows)


def tune_threshold(proba: np.ndarray, is_fault: np.ndarray) -> float:
    """Decision threshold maximising balanced accuracy (0.5 * (TPR + TNR))."""
    proba, is_fault = np.asarray(proba), np.asarray(is_fault, bool)
    if is_fault.all() or (~is_fault).all():
        return 0.5
    cands = np.unique(np.concatenate([np.quantile(proba, np.linspace(0.005, 0.995, 199)), [0.5]]))
    tpr = np.array([(proba[is_fault] >= t).mean() for t in cands])
    tnr = np.array([(proba[~is_fault] < t).mean() for t in cands])
    return float(cands[np.argmax(tpr + tnr)])


def _baseline_xy(versions, idx, meta, labels):
    X = np.vstack([versions[k]["baseline_X"] for k in idx])
    col = "is_faulty" if labels == "binary" else "fault_class"
    y = np.concatenate([np.full(len(versions[k]["baseline_X"]), meta.loc[versions[k]["flight"], col])
                        for k in idx])
    g = np.concatenate([np.full(len(versions[k]["baseline_X"]), meta.loc[versions[k]["flight"], "trajectory"])
                        for k in idx])
    return X, (y.astype(int) if labels == "binary" else y), g


def _baseline_records(versions, idx_train, idx_test, meta, fold, method, cfg, labels="binary",
                      tune=True):
    Xtr, ytr, gtr = _baseline_xy(versions, idx_train, meta, labels)
    tau = 0.5
    if labels == "binary" and tune:
        # nested leave-one-trajectory-out inside the training trajectories
        oof = np.full(len(ytr), np.nan)
        for t in np.unique(gtr):
            m = gtr != t
            clf_in = make_baseline_classifier(cfg.SEED).fit(Xtr[m], ytr[m])
            oof[~m] = clf_in.predict_proba(Xtr[~m])[:, 1]
        tau = tune_threshold(oof, ytr == 1)
    clf = make_baseline_classifier(cfg.SEED).fit(Xtr, ytr)
    rows = []
    for k in idx_test:
        v = versions[k]
        X = v["baseline_X"]
        if len(X) == 0:
            continue
        win = v["baseline_win"]
        if v["wind"] is not None:
            inw = [_overlap_frac(a, a + win, v["wind"]["start"], v["wind"]["end"]) >= 0.5
                   for a in v["baseline_starts"]]
        else:
            inw = [False] * len(X)
        d = {"fold": fold, "method": method, "flight": v["flight"], "version": v["version"],
             "is_windy": v["is_windy"], "in_wind": inw,
             "true": meta.loc[v["flight"], "is_faulty" if labels == "binary" else "fault_class"]}
        if labels == "binary":
            p = clf.predict_proba(X)[:, 1]
            d.update({"proba_fault": p, "tau": tau, "pred_fault": p >= tau, "pred_fault_05": p >= 0.5})
        else:
            d["pred"] = clf.predict(X)
        rows.append(pd.DataFrame(d))
    return clf, pd.concat(rows, ignore_index=True)


def _stage2_fit_predict(ev_tr, ev_te, cols, meta, cfg, tune=True):
    """Stage 2 with a nested-LOTO-tuned decision threshold. Returns (clf, proba_test, tau)."""
    Xtr = ev_tr[cols].values.astype(np.float32)
    ytr = ev_tr["_label"].values
    tau = 0.5
    if tune:
        g = meta.loc[ev_tr["_flight"].values, "trajectory"].values
        oof = np.full(len(ytr), np.nan)
        for t in np.unique(g):
            m = g != t
            c = Stage2Classifier(cols, cfg.STAGE2_N_ESTIMATORS, cfg.SEED).fit(Xtr[m], ytr[m])
            oof[~m] = c.predict_proba_fault(Xtr[~m])
        tau = tune_threshold(oof, ytr == cfg.LABEL_FAULT)
    clf = Stage2Classifier(cols, cfg.STAGE2_N_ESTIMATORS, cfg.SEED).fit(Xtr, ytr)
    p = clf.predict_proba_fault(ev_te[cols].values.astype(np.float32)) if len(ev_te) else np.array([])
    return clf, p, tau


def run_fold(meta, versions, test_traj, cfg, buffers=(3.0,), stage1_sets=("energy", "full"),
             audit_s=5.0, run_baselines=True, verbose=True):
    t0 = time.time()
    fold = test_traj
    main = meta[meta["drone"] == cfg.MAIN_DRONE]
    train_f = set(main.index[main["trajectory"] != test_traj])
    test_f = set(main.index[main["trajectory"] == test_traj])
    healthy_train = [i for i in train_f if not meta.loc[i, "is_faulty"]]
    idx_train = [k for k, v in enumerate(versions) if v["flight"] in train_f]
    idx_test = [k for k, v in enumerate(versions) if v["flight"] in test_f]
    rng = np.random.default_rng([cfg.SEED, cfg.TRAJECTORIES.index(test_traj)])

    scaler, log_scales = fit_scaler(versions, healthy_train)
    out = {"s1_windows": [], "events": [], "baseline": [], "importances": []}

    for fs_name in stage1_sets:
        trig = fit_stage1(versions, healthy_train, log_scales, cfg, fs_name, rng)
        sub = [versions[k] for k in idx_train + idx_test]
        scores_sub, s1_rows = stage1_window_records(sub, trig, log_scales, fs_name, fold, test_f, meta)
        scores = {k: scores_sub[j] for j, k in enumerate(idx_train + idx_test)}
        out["s1_windows"].append(s1_rows)
        buffer_list = buffers if fs_name == stage1_sets[0] else (cfg.STAGE2_BUFFER_S,)
        audit_list = (audit_s, None) if fs_name == stage1_sets[0] else (audit_s,)
        for b in buffer_list:
            for aud in audit_list:
                if aud is None and b != cfg.STAGE2_BUFFER_S:
                    continue
                ev_tr = build_events(versions, idx_train, scores, trig, log_scales, meta, cfg, b, aud)
                ev_te = build_events(versions, idx_test, scores, trig, log_scales, meta, cfg, b, aud)
                feat_cols = [c for c in ev_tr.columns if not c.startswith("_")]
                variants = [("full", feat_cols)]
                if fs_name == stage1_sets[0] and b == cfg.STAGE2_BUFFER_S and aud == audit_s:
                    variants.append(("original_ts_rrec", ORIGINAL_FEATURES))
                for vname, cols in variants:
                    clf, p, tau = _stage2_fit_predict(ev_tr, ev_te, cols, meta, cfg)
                    rec = ev_te[[c for c in ev_te.columns if c.startswith("_")]].copy()
                    rec.columns = [c[1:] for c in rec.columns]
                    rec["proba_fault"] = p
                    rec["tau"] = tau
                    rec["pred_fault"] = rec["proba_fault"] >= tau
                    rec["pred_fault_05"] = rec["proba_fault"] >= 0.5
                    rec["fold"], rec["stage1_set"], rec["buffer_s"] = fold, fs_name, b
                    rec["audit"] = aud is not None
                    rec["stage2_features"] = vname
                    rec["n_train_events"] = len(ev_tr)
                    out["events"].append(rec)
                    if vname == "full" and fs_name == stage1_sets[0] and b == cfg.STAGE2_BUFFER_S and aud == audit_s:
                        imp = clf.feature_importances()
                        out["importances"].append(pd.DataFrame({"fold": fold, "feature": list(imp),
                                                                "importance": list(imp.values())}))
        if verbose:
            print(f"   [{fold}] stage1={fs_name}: threshold={trig.threshold_:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    if run_baselines:
        idx_train_clean = [k for k in idx_train if not versions[k]["is_windy"]]
        idx_test_clean = [k for k in idx_test if not versions[k]["is_windy"]]
        _, r1 = _baseline_records(versions, idx_train_clean, idx_test, meta, fold, "baseline_clean", cfg)
        _, r2 = _baseline_records(versions, idx_train, idx_test, meta, fold, "baseline_wind_aug", cfg)
        _, r3 = _baseline_records(versions, idx_train_clean, idx_test_clean, meta, fold,
                                  "baseline_clean_4class", cfg, labels="4class", tune=False)
        out["baseline"] += [r1, r2, r3]
        if verbose:
            print(f"   [{fold}] baselines done ({time.time() - t0:.0f}s)", flush=True)
    return {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in out.items()}


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
SCENARIOS = [("healthy", False), ("healthy", True), ("faulty", False), ("faulty", True)]


def scenario_name(is_faulty, is_windy):
    return f"{'faulty' if is_faulty else 'healthy'} + {'wind' if is_windy else 'clean'}"


def decision_rates(df, pred_col, meta):
    """Fraction of decisions that say FAULT, split by scenario and by wind exposure."""
    d = df.copy()
    d["is_faulty"] = meta.loc[d["flight"], "is_faulty"].values
    rows = []
    for (f, w), g in d.groupby(["is_faulty", "is_windy"]):
        rows.append({"scenario": scenario_name(f, w), "subset": "all decisions",
                     "n": len(g), "fault_rate": g[pred_col].mean()})
        if w:
            for inw, gg in g.groupby("in_wind"):
                rows.append({"scenario": scenario_name(f, w),
                             "subset": "during wind" if inw else "outside wind",
                             "n": len(gg), "fault_rate": gg[pred_col].mean()})
    return pd.DataFrame(rows)


def flight_decisions(df, pred_col, meta, vote=0.5):
    """Flight-level decision: FAULT if more than ``vote`` of its decisions say fault."""
    g = df.groupby(["flight", "version", "is_windy"])[pred_col].agg(["mean", "size"]).reset_index()
    g["flight_pred_fault"] = g["mean"] > vote
    g["is_faulty"] = meta.loc[g["flight"], "is_faulty"].values
    g["scenario"] = [scenario_name(f, w) for f, w in zip(g["is_faulty"], g["is_windy"])]
    return g


def flight_summary(fd):
    rows = []
    for sc, g in fd.groupby("scenario"):
        rows.append({"scenario": sc, "n_flights": len(g), "declared_faulty": g["flight_pred_fault"].mean()})
    return pd.DataFrame(rows)
