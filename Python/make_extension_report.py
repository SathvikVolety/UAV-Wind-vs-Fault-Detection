"""
Figures + tables for the extension (run after run_extension.py, ~5 s).

    python make_extension_report.py   -> ../Plots/ext01 ... ext05 and results/extension/tables_*.csv
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

import config as C                                   # noqa: E402

R = C.RESULTS_DIR / "extension"
P = C.PLOTS_DIR
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def ext01_models():
    d = pd.read_csv(R / "E1_model_comparison.csv")
    d = d.sort_values("bal_acc_wind")
    y = np.arange(len(d))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    ax[0].barh(y - 0.2, d.bal_acc_calm, 0.4, color="#9DB4D3", label="calm air")
    ax[0].barh(y + 0.2, d.bal_acc_wind, 0.4, color="#1F4E8C", label="during wind")
    ax[0].set_xlim(0.6, 0.9)
    ax[0].set_xlabel("balanced accuracy (higher is better)")
    ax[0].legend(frameon=False, loc="lower right")
    ax[1].barh(y, d.FAR_wind, 0.5, color=["#C0562F" if "ours" in m else "#E4A98F" for m in d.model])
    ax[1].set_xlabel("false alarms on healthy drones during wind (lower is better)")
    for yi, v in zip(y, d.FAR_wind):
        ax[1].text(v + 0.003, yi, f"{v:.1%}", va="center", fontsize=10)
    for yi, v in zip(y, d.bal_acc_wind):
        ax[0].text(v + 0.003, yi + 0.2, f"{v:.3f}", va="center", fontsize=9)
    ax[0].set_yticks(y)
    ax[0].set_yticklabels(d.model)
    fig.suptitle("Six classifiers, same 61 features, same leave-one-trajectory-out folds")
    fig.tight_layout()
    fig.savefig(P / "ext01_model_comparison.png", dpi=130)
    plt.close(fig)


def ext02_confirm():
    d = pd.read_csv(R / "E2_confirmation_k_of_n.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    x = 0.5 * (d.false_confirm_healthy_calm + d.false_confirm_healthy_wind)
    y = 0.5 * (d.fault_confirmed_calm + d.fault_confirmed_wind)
    for xi, yi, r, t in zip(x, y, d.rule, d.median_time_to_confirm_s):
        c = "#C0562F" if r == "4 of 5" else "#1F4E8C"
        ax.scatter(xi, yi, s=70, color=c, zorder=3)
        ax.annotate(f"{r}  ({t:.0f} s)", (xi, yi), xytext=(8, -4), textcoords="offset points", fontsize=10, color=c)
    ax.set_xlabel("healthy flights with a confirmed (false) fault alarm")
    ax.set_ylabel("faulty flights where the fault is confirmed")
    ax.set_xlim(0, 0.55)
    ax.set_ylim(0.8, 1.02)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_title("Act only when k of the last n decisions say fault\n(in brackets: median time to confirm a real fault)")
    fig.tight_layout()
    fig.savefig(P / "ext02_confirmation_rule.png", dpi=130)
    plt.close(fig)


def ext03_diagnosis():
    d = pickle.load(open(R / "E3_diagnosis.pkl", "rb"))
    names = {"fault_class": ("Which fault?", ["Edge cut", "Crack", "Surface cut"]),
             "severity": ("How severe?", ["SV1", "SV2", "SV3"])}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for a, (k, (title, lab)) in zip(ax, names.items()):
        cm = d[k]["cm_flight"]
        cmn = cm / cm.sum(axis=1, keepdims=True)
        a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.0%})", ha="center", va="center",
                       color="white" if cmn[i, j] > 0.55 else "#1B1F27", fontsize=10)
        a.set_xticks(range(3))
        a.set_xticklabels(lab)
        a.set_yticks(range(3))
        a.set_yticklabels(lab)
        a.set_xlabel("predicted")
        a.set_ylabel("true")
        a.set_title(f"{title}  balanced accuracy {d[k]['flight_bal_acc']:.1%} (chance 33%)")
    fig.suptitle("Stage 3 diagnosis per faulty flight version (majority vote of its events), unseen trajectories")
    fig.tight_layout()
    fig.savefig(P / "ext03_fault_diagnosis.png", dpi=130)
    plt.close(fig)


def ext04_wind():
    d = pd.read_csv(R / "E4_wind_predictions.csv")
    r = pd.read_csv(R / "E4_wind_estimation.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    col = {"light": "#9DB4D3", "moderate": "#4C7CC0", "severe": "#1F4E8C"}
    for s, g in d.groupby("_wind_sev"):
        ax.scatter(g._mean_wind, g.pred, s=14, alpha=0.6, color=col[s], label=s)
    ax.plot([0, 10], [0, 10], "k--", lw=1)
    ax.set_xlim(1.5, 9.5)
    ax.set_ylim(0, 10)
    ax.set_xlabel("true mean wind speed of the episode (m/s)")
    ax.set_ylabel("estimated wind speed (m/s)")
    ax.legend(frameon=False, title="true wind level")
    ax.set_title(f"Wind estimate from the 61 features: MAE {r.MAE_mps:.2f} m/s\n"
                 f"(calm air estimate {r.mean_estimate_calm_mps:.2f} m/s); dashed = perfect")
    fig.tight_layout()
    fig.savefig(P / "ext04_wind_estimation.png", dpi=130)
    plt.close(fig)


def ext05_policy():
    d = pd.read_csv(R / "E5_policy_per_flight.csv")
    acts = ["CONTINUE", "WIND MODE (continue)", "CONTINUE + MAINTENANCE FLAG", "RETURN TO HOME", "LAND NOW"]
    cols = ["#7FB77E", "#4C7CC0", "#E8C547", "#E4892F", "#C0362C"]
    groups = [("healthy, calm", lambda x: ~x.faulty & ~x.windy), ("healthy, wind", lambda x: ~x.faulty & x.windy),
              ("fault SV1", lambda x: x.faulty & (x.true_severity == 1)),
              ("fault SV2", lambda x: x.faulty & (x.true_severity == 2)),
              ("fault SV3", lambda x: x.faulty & (x.true_severity == 3))]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for a, rule in zip(ax, ["1 of 1", "4 of 5"]):
        dd = d[d.rule == rule]
        left = np.zeros(len(groups))
        for act, c in zip(acts, cols):
            v = np.array([(dd[f(dd)].action == act).mean() for _, f in groups])
            a.barh(range(len(groups)), v, left=left, color=c, label=act)
            for i, (vi, li) in enumerate(zip(v, left)):
                if vi > 0.08:
                    a.text(li + vi / 2, i, f"{vi:.0%}", ha="center", va="center", fontsize=9)
            left += v
        a.set_yticks(range(len(groups)))
        a.set_yticklabels([g for g, _ in groups])
        a.invert_yaxis()
        a.set_xlim(0, 1)
        a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        a.set_xlabel("share of test flight versions")
        a.set_title("act on every single fault decision" if rule == "1 of 1" else "act after 4 of 5 decisions (ours)")
    fig.suptitle("What the drone does at the end of each unseen test flight")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=5)
    fig.savefig(P / "ext05_response_policy.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    s = (d.assign(group=np.select([~d.faulty & ~d.windy, ~d.faulty & d.windy], ["healthy calm", "healthy wind"],
                                  "faulty"))
         .groupby(["rule", "group"]).agg(n=("correct", "size"), correct=("correct", "mean"),
                                         median_time_to_action_s=("t_action_s", "median")).reset_index())
    s.to_csv(R / "E5_policy_summary.csv", index=False)


if __name__ == "__main__":
    for f in [ext01_models, ext02_confirm, ext03_diagnosis, ext04_wind, ext05_policy]:
        f()
    print("Saved ext01 ... ext05 in", P)
