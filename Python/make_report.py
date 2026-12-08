"""
Builds every results table (results/tables/*.csv) and figure (../Plots/*.png)
from the raw records saved by run_experiments.py and train_final.py.

    python make_report.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib                                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402
import numpy as np                                          # noqa: E402
import pandas as pd                                         # noqa: E402
from sklearn.metrics import roc_auc_score                   # noqa: E402

import config as C                                          # noqa: E402

R = C.RESULTS_DIR
T = R / "tables"
P = C.PLOTS_DIR

# ---- style (validated reference palette, light mode) ----------------------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
METHOD_COLORS = {"Baseline (paper, clean-trained)": S2,
                 "Baseline + wind augmentation": S4,
                 "Two-stage pipeline (proposed)": S1}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "font.size": 10, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight"})

METHOD_NAMES = {"baseline_clean": "Baseline (paper, clean-trained)",
                "baseline_wind_aug": "Baseline + wind augmentation",
                "pipeline": "Two-stage pipeline (proposed)"}


def pct(x):
    return f"{100 * x:.1f}%"


def load():
    ev = pd.read_csv(R / "records_events.csv.gz")
    bl = pd.read_csv(R / "records_baseline.csv.gz", low_memory=False)
    s1 = pd.read_csv(R / "records_s1_windows.csv.gz")
    imp = pd.read_csv(R / "records_importances.csv.gz")
    meta = pd.read_csv(R / "flight_index.csv")
    meta["is_faulty"] = meta["fault_class"] != "F0"
    return ev, bl, s1, imp, meta


def attach(df, meta):
    d = df.copy()
    d["is_faulty"] = meta.loc[d["flight"], "is_faulty"].values
    d["trajectory"] = meta.loc[d["flight"], "trajectory"].values
    d["speed_profile"] = meta.loc[d["flight"], "speed_profile"].values
    d["fault_class"] = meta.loc[d["flight"], "fault_class"].values
    for c in ["is_windy", "in_wind", "pred_fault", "triggered", "audit"]:
        if c in d.columns:
            d[c] = d[c].astype(str).str.lower().isin(["true", "1"])
    return d


def main_event_subset(ev, stage1_set="energy", buffer_s=None, audit=True, feats="full"):
    buffer_s = buffer_s or C.STAGE2_BUFFER_S
    return ev[(ev.stage1_set == stage1_set) & (np.isclose(ev.buffer_s, buffer_s)) &
              (ev.audit == audit) & (ev.stage2_features == feats)]


def metrics_block(d, method):
    """Decision-level metrics for one method (d has is_faulty, is_windy, in_wind, pred_fault, proba_fault)."""
    hc = d[~d.is_faulty & ~d.is_windy]
    hw = d[~d.is_faulty & d.is_windy & d.in_wind]
    ho = d[~d.is_faulty & d.is_windy & ~d.in_wind]
    fc = d[d.is_faulty & ~d.is_windy]
    fw = d[d.is_faulty & d.is_windy]
    fwi = d[d.is_faulty & d.is_windy & d.in_wind]
    far_c, far_w, far_o = hc.pred_fault.mean(), hw.pred_fault.mean(), ho.pred_fault.mean()
    det_c, det_w, det_wi = fc.pred_fault.mean(), fw.pred_fault.mean(), fwi.pred_fault.mean()

    def auc(a, b):
        y = np.r_[np.zeros(len(a)), np.ones(len(b))]
        return roc_auc_score(y, np.r_[a.proba_fault, b.proba_fault])
    return {"method": method,
            "false_alarm_healthy_clean": far_c,
            "false_alarm_healthy_during_wind": far_w,
            "false_alarm_healthy_wind_outside_episode": far_o,
            "wind_induced_false_alarm_increase": far_w - far_c,
            "detection_faulty_clean": det_c,
            "detection_faulty_windy_all": det_w,
            "detection_faulty_during_wind": det_wi,
            "balanced_accuracy_clean": 0.5 * (det_c + 1 - far_c),
            "balanced_accuracy_wind": 0.5 * (det_wi + 1 - far_w),
            "auc_clean": auc(hc, fc), "auc_during_wind": auc(hw, fwi),
            "n_decisions": len(d)}


def flight_level(d, method):
    g = d.groupby(["flight", "version", "is_windy", "is_faulty"]).pred_fault.mean().reset_index()
    g["declared_faulty"] = g.pred_fault > C.FLIGHT_FAULT_VOTE
    out = {"method": method}
    for (f, w), gg in g.groupby(["is_faulty", "is_windy"]):
        key = f"{'faulty' if f else 'healthy'}_{'wind' if w else 'clean'}_declared_faulty"
        out[key] = gg.declared_faulty.mean()
        out[key.replace("declared_faulty", "n_flights")] = len(gg)
    return out


def bars(ax, labels, values, colors, fmt=pct, horizontal=False):
    idx = np.arange(len(values))
    if horizontal:
        ax.barh(idx, values, color=colors, height=0.62, edgecolor=SURFACE, linewidth=2)
        ax.set_yticks(idx, labels)
        for i, v in enumerate(values):
            ax.text(v, i, " " + fmt(v), va="center", color=INK, fontsize=9)
    else:
        ax.bar(idx, values, color=colors, width=0.62, edgecolor=SURFACE, linewidth=2)
        ax.set_xticks(idx, labels)
        for i, v in enumerate(values):
            ax.text(i, v, fmt(v), ha="center", va="bottom", color=INK, fontsize=9)


def grouped(ax, groups, series, data, colors, fmt=pct, ylim=None):
    """data[s][g] -> grouped vertical bars, direct value labels, legend below."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for j, s in enumerate(series):
        vals = [data[s][g] for g in groups]
        pos = x - 0.4 + w / 2 + j * w
        ax.bar(pos, vals, width=w, color=colors[j], label=s, edgecolor=SURFACE, linewidth=2)
        if fmt is not None:
            for p_, v in zip(pos, vals):
                ax.text(p_, v, fmt(v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, groups)
    if ylim:
        ax.set_ylim(*ylim)


def main():
    T.mkdir(parents=True, exist_ok=True)
    P.mkdir(parents=True, exist_ok=True)
    ev, bl, s1, imp, meta = load()
    ev, bl, s1 = attach(ev, meta), attach(bl, meta), attach(s1, meta)
    bl2 = bl[bl.method.isin(["baseline_clean", "baseline_wind_aug"])].copy()
    bl2["proba_fault"] = bl2["proba_fault"].astype(float)
    summary = {}

    # ---------------------------------------------------------------- 1. main
    main_ev = main_event_subset(ev)
    rows = [metrics_block(main_ev, METHOD_NAMES["pipeline"])]
    for m in ["baseline_clean", "baseline_wind_aug"]:
        rows.append(metrics_block(bl2[bl2.method == m], METHOD_NAMES[m]))
    main_tab = pd.DataFrame(rows)
    main_tab.to_csv(T / "01_main_results_decision_level.csv", index=False)
    fl = pd.DataFrame([flight_level(main_ev, METHOD_NAMES["pipeline"])] +
                      [flight_level(bl2[bl2.method == m], METHOD_NAMES[m])
                       for m in ["baseline_clean", "baseline_wind_aug"]])
    fl.to_csv(T / "02_main_results_flight_level.csv", index=False)
    summary["main_decision_level"] = main_tab.set_index("method").round(4).to_dict(orient="index")
    summary["main_flight_level"] = fl.set_index("method").round(4).to_dict(orient="index")

    # per-fold (per unseen trajectory)
    pf = []
    for traj in C.TRAJECTORIES:
        for name, d in [(METHOD_NAMES["pipeline"], main_ev[main_ev.fold == traj])] + \
                       [(METHOD_NAMES[m], bl2[(bl2.method == m) & (bl2.fold == traj)])
                        for m in ["baseline_clean", "baseline_wind_aug"]]:
            r = metrics_block(d, name)
            r["test_trajectory"] = f"{traj} ({C.TRAJECTORY_NAMES[traj]})"
            pf.append(r)
    pd.DataFrame(pf).to_csv(T / "03_results_per_test_trajectory.csv", index=False)

    # wind severity breakdown
    wind = pd.read_csv(R / "wind_episodes.csv")
    sev = wind.set_index(["flight", "version"])["severity"]
    sv_rows = []
    for name, d in [(METHOD_NAMES["pipeline"], main_ev)] + [(METHOD_NAMES[m], bl2[bl2.method == m])
                                                           for m in ["baseline_clean", "baseline_wind_aug"]]:
        dw = d[d.is_windy & d.in_wind].copy()
        dw["severity"] = [sev.loc[(f, v)] for f, v in zip(dw.flight, dw.version)]
        for s, g in dw.groupby("severity"):
            sv_rows.append({"method": name, "severity": s,
                            "false_alarm_healthy": g[~g.is_faulty].pred_fault.mean(),
                            "detection_faulty": g[g.is_faulty].pred_fault.mean()})
    sv = pd.DataFrame(sv_rows)
    sv.to_csv(T / "04_results_by_wind_severity.csv", index=False)

    # ------------------------------------------------------------ 2. ablations
    ab = []
    for label, d in [("Stage 1 energy + audit, Stage 2 all features (MAIN)", main_ev),
                     ("Stage 2 with only TS_var + R_rec (original proposal)",
                      main_event_subset(ev, feats="original_ts_rrec")),
                     ("Stage 1 energy + shape features", main_event_subset(ev, stage1_set="full")),
                     ("No periodic audit (trigger-only cascade)", main_event_subset(ev, audit=False))]:
        r = metrics_block(d, label)
        r.update(flight_level(d, label))
        r["decisions_per_flight_minute"] = len(d) / (meta.loc[d.drop_duplicates(["flight", "version"]).flight,
                                                              "duration_s"].sum() / 60)
        ab.append(r)
    for b in C.STAGE2_BUFFER_ABLATION:
        d = main_event_subset(ev, buffer_s=b)
        r = metrics_block(d, f"Buffer {b:g} s")
        r["buffer_s"] = b
        ab.append(r)
    abl = pd.DataFrame(ab)
    abl.to_csv(T / "05_ablations.csv", index=False)

    # Stage 1 window-level behaviour
    s1r = []
    for fs_, g in s1.groupby("feature_set"):
        cond = {"healthy clean": g[~g.is_faulty & ~g.is_windy],
                "healthy, during wind": g[~g.is_faulty & g.in_wind],
                "faulty clean": g[g.is_faulty & ~g.is_windy],
                "faulty, during wind": g[g.is_faulty & g.in_wind]}
        for c, gg in cond.items():
            s1r.append({"stage1_features": fs_, "condition": c, "window_flag_rate": gg.flag.mean(),
                        "n_windows": len(gg)})
        # episode detection: >=1 debounced trigger event inside the wind episode
    ep = main_event_subset(ev)
    ep_rows = []
    for fs_ in ["energy", "full"]:
        e = main_event_subset(ev, stage1_set=fs_)
        e = e[e.is_windy]
        hit = e[e.triggered & e.in_wind].groupby(["flight", "version"]).size()
        n_ep = e.drop_duplicates(["flight", "version"]).shape[0]
        ep_rows.append({"stage1_features": fs_, "condition": "wind episodes detected (>=1 trigger)",
                        "window_flag_rate": len(hit) / max(1, n_ep), "n_windows": n_ep})
    s1tab = pd.concat([pd.DataFrame(s1r), pd.DataFrame(ep_rows)], ignore_index=True)
    s1tab.to_csv(T / "06_stage1_trigger_behaviour.csv", index=False)

    # feature importance
    fi = imp.groupby("feature").importance.agg(["mean", "std"]).sort_values("mean", ascending=False)
    fi.to_csv(T / "07_stage2_feature_importance.csv")

    # protocol study
    proto = pd.read_csv(R / "protocol_study.csv")
    proto.to_csv(T / "08_evaluation_protocol_study.csv", index=False)
    b4 = bl[bl.method == "baseline_clean_4class"]
    acc4 = b4.groupby("fold").apply(lambda g: (g.true == g.pred).mean(), include_groups=False)
    acc4.rename("window_accuracy").to_csv(T / "09_baseline_4class_clean_accuracy_per_fold.csv")
    summary["baseline_4class_clean_LOTO_accuracy"] = float((b4.true == b4.pred).mean())

    # thresholds actually used
    th = pd.concat([main_ev.groupby("fold").tau.first().rename("pipeline_tau"),
                    bl2[bl2.method == "baseline_clean"].groupby("fold").tau.first().rename("baseline_clean_tau"),
                    bl2[bl2.method == "baseline_wind_aug"].groupby("fold").tau.first().rename("baseline_wind_aug_tau")],
                   axis=1)
    th.to_csv(T / "10_tuned_thresholds_per_fold.csv")

    # untuned (0.5) comparison
    un = []
    for name, d in [(METHOD_NAMES["pipeline"], main_ev)] + [(METHOD_NAMES[m], bl2[bl2.method == m])
                                                           for m in ["baseline_clean", "baseline_wind_aug"]]:
        dd = d.copy()
        dd["pred_fault"] = dd["pred_fault_05"].astype(str).str.lower().isin(["true", "1"])
        un.append(metrics_block(dd, name + " @ threshold 0.5"))
    pd.DataFrame(un).to_csv(T / "11_results_untuned_threshold_0.5.csv", index=False)

    # final models / unseen airframes / latency (if train_final.py was run)
    for f in ["final_unseen_airframe_summary.csv", "latency.csv"]:
        if (R / f).exists():
            pd.read_csv(R / f).to_csv(T / f"12_{f}", index=False)

    # ------------------------------------------------------------------ figures
    fig_fault_energy()
    fig_headline(main_tab)
    fig_ablation_buffer(abl)
    fig_features(fi)
    fig_protocol(proto)
    fig_stage1(s1tab)
    fig_severity(sv)
    fig_dryden()
    for tag in ["healthy_wind", "faulty_wind"]:
        if (R / f"demo_{tag}.npz").exists():
            fig_demo(tag)
    with open(R / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("Tables ->", T)
    print("Figures ->", P)
    pd.set_option("display.width", 250)
    print(main_tab.round(3).T.to_string())
    print(fl.round(3).T.to_string())
    print(abl[["method", "false_alarm_healthy_clean", "false_alarm_healthy_during_wind",
               "detection_faulty_clean", "detection_faulty_during_wind", "balanced_accuracy_clean",
               "balanced_accuracy_wind"]].round(3).to_string())
    print(s1tab.round(3).to_string())
    print(fi.head(15).round(3).to_string())
    print(sv.round(3).to_string())


# ---------------------------------------------------------------------------
def fig_fault_energy():
    df = pd.read_csv(R / "flight_level_rms_exploration.csv")
    d1 = df[df.drone == "D1"]
    chans = C.ACCEL_CHANNELS
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, sp in zip(axes, ["SP1", "SP2"]):
        s = d1[d1.speed_profile == sp]
        h = s[s.fault_class == "F0"]
        data = {C.CLASS_LABELS[fc]: {ch: s[s.fault_class == fc]["hf_" + ch].mean() / h["hf_" + ch].mean()
                                     for ch in chans} for fc in ["F1", "F2", "F3"]}
        grouped(ax, chans, list(data), data, [S1, S2, S3], fmt=None, ylim=(0, 1.6))
        ax.axhline(1.0, color=INK2, lw=1, ls="--")
        vals = [(v, fc, ch) for fc, dd in data.items() for ch, v in dd.items()]
        lo, hi = min(vals), max(vals)
        ax.text(0.99, 0.97, f"range {lo[0]:.2f} ({lo[1]}, {lo[2]}) to {hi[0]:.2f} ({hi[1]}, {hi[2]})",
                transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK2)
        ax.set_title(C.SPEED_NAMES[sp])
        ax.tick_params(axis="x", labelsize=8)
    axes[0].set_ylabel("Vibration RMS, faulty / healthy")
    axes[0].legend(ncol=3, loc="upper left", fontsize=8, bbox_to_anchor=(0, 0.92))
    fig.suptitle("Propeller faults barely change vibration energy (5-250 Hz RMS ratio, 1.0 = healthy)",
                 fontsize=11, color=INK, y=1.02)
    fig.savefig(P / "fig01_fault_vs_healthy_energy.png")
    plt.close(fig)


def fig_headline(tab):
    names = list(tab.method)
    colors = [METHOD_COLORS[n] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    data = {"Healthy drone, clean air": dict(zip(names, tab.false_alarm_healthy_clean)),
            "Healthy drone, during wind": dict(zip(names, tab.false_alarm_healthy_during_wind))}
    short = [n.replace(" (", "\n(").replace(" + ", "\n+ ") for n in names]
    grouped(axes[0], names, list(data), data, [S3, S2], ylim=(0, max(0.6, tab.false_alarm_healthy_during_wind.max() * 1.25)))
    axes[0].set_xticks(range(len(names)), short, fontsize=8)
    axes[0].set_ylabel("Share of decisions that say FAULT")
    axes[0].set_title("False alarms on healthy drones (lower is better)")
    axes[0].legend(loc="upper right", fontsize=8)
    data2 = {"Faulty drone, clean air": dict(zip(names, tab.detection_faulty_clean)),
             "Faulty drone, during wind": dict(zip(names, tab.detection_faulty_during_wind))}
    grouped(axes[1], names, list(data2), data2, [S1, S4], ylim=(0, 1.18))
    axes[1].set_xticks(range(len(names)), short, fontsize=8)
    axes[1].set_title("Fault detection on faulty drones (higher is better)")
    axes[1].legend(loc="upper left", fontsize=8, ncol=2)
    fig.suptitle("Leave-one-trajectory-out results, decision level (all 5 unseen trajectories pooled)",
                 fontsize=10, color=INK2, y=1.0)
    fig.tight_layout()
    fig.savefig(P / "fig02_headline_false_alarms_and_detection.png")
    plt.close(fig)


def fig_ablation_buffer(abl):
    d = abl.dropna(subset=["buffer_s"]).sort_values("buffer_s")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(d.buffer_s, d.balanced_accuracy_wind, marker="o", ms=8, color=S1, label="Balanced accuracy (wind)")
    ax.plot(d.buffer_s, d.false_alarm_healthy_during_wind, marker="o", ms=8, color=S2,
            label="False alarms during wind")
    ax.plot(d.buffer_s, d.detection_faulty_during_wind, marker="o", ms=8, color=S3,
            label="Detection during wind")
    for col, c in [("balanced_accuracy_wind", S1), ("false_alarm_healthy_during_wind", S2),
                   ("detection_faulty_during_wind", S3)]:
        v = d[col].iloc[-1]
        ax.annotate(pct(v), (d.buffer_s.iloc[-1], v), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_xticks(d.buffer_s)
    ax.set_xlabel("Stage 2 temporal buffer length (s) = decision latency after onset")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1)
    ax.set_title("Effect of the temporal buffer length")
    ax.legend(fontsize=8, loc="center right")
    fig.savefig(P / "fig05_buffer_length_ablation.png")
    plt.close(fig)


def fig_features(fi):
    top = fi.head(15).iloc[::-1]
    group_color = lambda n: S1 if n.startswith(("hf_kurt", "hf_crest", "hf_zcr", "hf_mob", "hf_comp")) \
        else (S2 if n.startswith(("ts_", "rrec", "d_", "cv_", "corr", "lvl", "triggered", "s1_")) else S3)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [2.2, 1]})
    bars(ax, list(top.index), list(top["mean"]), [group_color(n) for n in top.index],
         fmt=lambda v: f"{v:.3f}", horizontal=True)
    ax.set_xlabel("Mean decrease in impurity (averaged over 5 folds)")
    ax.set_title("Top 15 individual features")
    grp = fi["mean"].groupby([{S1: "Vibration shape\n(fault signature)", S2: "Temporal, onset,\nwind coupling",
                               S3: "Per-channel\nenergy"}[group_color(n)] for n in fi.index]).sum()
    grp = grp.reindex(["Vibration shape\n(fault signature)", "Per-channel\nenergy", "Temporal, onset,\nwind coupling"])
    bars(ax2, list(grp.index)[::-1], list(grp.values)[::-1], [S2, S3, S1], horizontal=True)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Total importance of the group")
    ax2.set_title("By feature group (all 61)")
    fig.suptitle("Stage 2 Random Forest: what drives the decision", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(P / "fig06_stage2_feature_importance.png")
    plt.close(fig)


def fig_protocol(proto):
    d = proto[proto.speed_profiles == "SP1"]
    protos = ["random window 5-fold (leaky)", "flight-grouped 5-fold", "leave-one-trajectory-out"]
    data = {task: {p: float(d[(d.task == task) & (d.protocol == p)].balanced_accuracy_mean.iloc[0])
                   for p in protos} for task in ["4-class", "binary"]}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grouped(ax, protos, ["4-class", "binary"], data, [S1, S2], ylim=(0, 1.05))
    ax.axhline(0.979, color=INK2, lw=1, ls="--")
    ax.text(2.45, 0.979, "published 97.9%", va="bottom", ha="right", fontsize=8, color=INK2)
    ax.set_ylabel("Balanced accuracy")
    ax.set_title("Same features and classifier, three evaluation protocols (high-speed flights)")
    ax.legend(loc="upper center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, 0.9))
    fig.savefig(P / "fig07_evaluation_protocol_leakage.png")
    plt.close(fig)


def fig_stage1(s1tab):
    conds = ["healthy clean", "healthy, during wind", "faulty clean", "faulty, during wind"]
    sets = [("energy", "Energy features (main)"), ("full", "Energy + shape features")]
    get = lambda fs_, c: float(s1tab[(s1tab.stage1_features == fs_) & (s1tab.condition == c)].window_flag_rate.iloc[0])
    data = {lab: {c: get(fs_, c) for c in conds} for fs_, lab in sets}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 1.1]})
    grouped(axes[0], conds, list(data), data, [S1, S2], ylim=(0, 0.35))
    axes[0].set_xticks(range(len(conds)), [c.replace(", ", ",\n") for c in conds], fontsize=8)
    axes[0].set_ylabel("Share of 200 ms windows flagged")
    axes[0].set_title("Window flag rate (1 % target on healthy clean)")
    axes[0].legend(fontsize=8, loc="upper right")
    ep = "wind episodes detected (>=1 trigger)"
    bars(axes[1], ["Energy\n(main)", "Energy +\nshape"], [get("energy", ep), get("full", ep)], [S1, S2])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("Share of wind episodes")
    axes[1].set_title("Episodes with a trigger")
    fig.suptitle("Stage 1 detects wind disturbances, not propeller faults", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(P / "fig04_stage1_trigger_behaviour.png")
    plt.close(fig)


def fig_severity(sv):
    sevs = ["light", "moderate", "severe"]
    names = [METHOD_NAMES[m] for m in ["baseline_clean", "baseline_wind_aug", "pipeline"]]
    data = {n: {s: float(sv[(sv.method == n) & (sv.severity == s)].false_alarm_healthy.iloc[0]) for s in sevs}
            for n in names}
    fig, ax = plt.subplots(figsize=(8, 3.8))
    grouped(ax, sevs, names, data, [METHOD_COLORS[n] for n in names])
    ax.set_ylabel("False alarms on healthy drones\n(decisions during wind)")
    ax.set_xticks(range(3), ["light (2-4 m/s)", "moderate (4-6.5 m/s)", "severe (6.5-9 m/s)"])
    ax.set_title("False alarms by wind severity")
    ax.legend(fontsize=8, loc="upper left")
    fig.savefig(P / "fig08_false_alarms_by_wind_severity.png")
    plt.close(fig)


def fig_dryden():
    from scipy import signal as sps
    from dryden_model import dryden_scales, dryden_velocity
    U, fs = 5.0, 100.0
    v = dryden_velocity(3000, fs, U, 1.0, rng=0, internal_fs=fs)
    sc = dryden_scales(1.0, U)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (k, key) in zip(axes, [(0, "u"), (2, "w")]):
        f, Pxx = sps.welch(v[:, k], fs=fs, nperseg=8192)
        L, s = sc["L_" + key], sc["sigma_" + key]
        w, tau = 2 * np.pi * f, L / U
        Phi = s ** 2 * 2 * L / (np.pi * U) / (1 + (tau * w) ** 2) if key == "u" else \
            s ** 2 * L / (np.pi * U) * (1 + 3 * (tau * w) ** 2) / (1 + (tau * w) ** 2) ** 2
        m = (f > 0) & (f <= 20)          # above ~20 Hz: discretisation roll-off, no wind energy there
        ax.loglog(f[m], Pxx[m], color=S1, lw=1.2, label="Generated (Welch PSD)")
        ax.loglog(f[m], (Phi * 2 * np.pi)[m], color=S2, lw=2, ls="--", label="MIL-F-8785C theory")
        ax.set_title(f"{'Longitudinal u' if key == 'u' else 'Vertical w'}: sigma theory {s:.2f}, "
                     f"generated {v[:, k].std():.2f} m/s", fontsize=10)
        ax.set_xlabel("Frequency (Hz)")
    axes[0].set_ylabel("PSD ((m/s)^2 / Hz)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Dryden turbulence model validation (mean wind 5 m/s, 1 m altitude)", fontsize=11, y=1.02)
    fig.savefig(P / "fig03_dryden_model_validation.png")
    plt.close(fig)


def fig_demo(tag):
    z = np.load(R / f"demo_{tag}.npz", allow_pickle=True)
    fs = C.FS
    off = int(C.FILTER_SETTLE_S * fs)
    n = len(z["raw_wind"])
    t = np.arange(n) / fs
    ws, we = int(z["wind_start"]) / fs, int(z["wind_end"]) / fs
    fig, axes = plt.subplots(5, 1, figsize=(11, 10), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.3, 1, 1, 1.1]})
    speed = np.linalg.norm(z["wind_v"], axis=1)
    tw = ws + np.arange(len(speed)) / fs
    axes[0].plot(tw, speed, color=S1, lw=1.5)
    axes[0].set_ylabel("Wind speed\n(m/s)")
    axes[0].set_title(f"{str(z['fname'])} + {str(z['severity'])} wind (mean {float(z['mean_wind']):.1f} m/s)"
                      f" -> pipeline verdict: {str(z['verdict'])}")
    axes[1].plot(t, z["raw_wind"][:, 0], color=S2, lw=0.4, label="with wind")
    axes[1].plot(t, z["raw_clean"][:, 0], color=S1, lw=0.4, alpha=0.8, label="clean (as recorded)")
    axes[1].set_ylabel("IMU0 a_x raw\n(m/s^2)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=2)
    th = off / fs + np.arange(len(z["hf"])) / fs
    axes[2].plot(th, z["hf"][:, 0], color=S1, lw=0.4)
    axes[2].set_ylabel("HF 5-250 Hz\n(m/s^2)")
    axes[3].plot(th, z["lf"][:, 0], color=S3, lw=1.0)
    axes[3].set_ylabel("LF 0.3-5 Hz\n(m/s^2)")
    tt = off / fs + z["win_t"]
    axes[4].plot(tt, z["s1"], color=INK2, lw=0.8, label="Stage 1 anomaly score")
    axes[4].axhline(float(z["s1_thr"]), color=S2, lw=1, ls="--", label="Stage 1 threshold")
    evx = off / fs + z["ev_onset"]
    lo, hi = float(np.min(z["s1"])), float(np.max(z["s1"]))
    for x_, p_, trg in zip(evx, z["ev_p"], z["ev_trig"]):
        col = "#d03b3b" if p_ >= float(z["tau"]) else "#0ca30c"
        axes[4].scatter([x_], [hi], s=60 if trg else 25, color=col, marker="v" if trg else "o",
                        edgecolor=SURFACE, linewidth=1, zorder=3)
    axes[4].scatter([], [], color="#d03b3b", marker="o", s=25, label="Stage 2 event: FAULT")
    axes[4].scatter([], [], color="#0ca30c", marker="o", s=25, label="Stage 2 event: no fault")
    axes[4].scatter([], [], color=INK2, marker="v", s=60, label="event opened by trigger (triangle)")
    axes[4].set_ylabel("Stage 1 score")
    axes[4].set_ylim(lo - 0.02, hi + 0.06)
    axes[4].legend(loc="upper center", fontsize=8, ncol=5, bbox_to_anchor=(0.5, -0.32))
    axes[4].set_xlabel("Time since take-off segment start (s)")
    for ax in axes:
        ax.axvspan(ws, we, color=S4, alpha=0.12, lw=0)
    fig.tight_layout()
    fig.savefig(P / f"fig09_demo_{tag}.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
