"""Chart: our retrained Task 2 autoencoder baseline next to the published numbers, per machine.

Reads results/task2_baseline.json and saves docs/figures/task2_baseline.png.
Rows: scoring mode (MSE, Mahalanobis). Columns: development set (7 machines), evaluation set (5 machines).
Each machine has three short lines, one per metric. Filled marker = our seed mean, bar = seed range
(lowest to highest seed), hollow diamond = published value.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "results" / "task2_baseline.json").read_text())

INK, MUTED, GRID = "#191919", "#666666", "#E4E4E4"
METRICS = [("auc_source", "AUC source", "#257de0", "o", "AUC_source_ave"),
           ("auc_target", "AUC target", "#f47230", "s", "AUC_target_ave"),
           ("pauc", "pAUC (FPR up to 0.1)", "#00b894", "^", "pAUC_ave")]
OFFSET = {"auc_source": -0.25, "auc_target": 0.0, "pauc": 0.25}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#BDBDBD", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK})

pub = DATA["published"]
pub_dev = pub["dev_per_machine_task_page"]["values"]
pub_page = pub["results_page_per_machine"]["values"]
splits = [s for s in ("dev", "eval") if s in DATA["summary"]]
modes = ["MSE", "MAHALA"]
widths = [7 if s == "dev" else 5 for s in splits]
fig, axes = plt.subplots(2, len(splits), figsize=(11, 9.2), squeeze=False,
                         gridspec_kw={"height_ratios": [1, 1], "width_ratios": widths}, layout="constrained")

for r, mode in enumerate(modes):
    for c, split in enumerate(splits):
        ax = axes[r][c]
        summ = DATA["summary"][split].get(mode)
        if summ is None:
            ax.set_visible(False)
            continue
        machines = list(summ["machines"])
        for i, m in enumerate(machines):
            for key, _, color, marker, pkey in METRICS:
                y = i + OFFSET[key]
                s = summ["machines"][m][key]
                ax.plot([s["min"], s["max"]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=2)
                ax.scatter(s["mean"], y, color=color, marker=marker, s=40, zorder=3, edgecolor="white", linewidth=0.8)
                if split == "dev":
                    pv = pub_dev[m][pkey][mode]
                elif key == "pauc":
                    pv = float(pub_page[mode][m]["pAUC"])
                else:
                    pv = None
                if pv is not None:
                    ax.scatter(pv, y, marker="D", s=34, facecolor="none", edgecolor=INK, linewidth=1.1, zorder=4)
            if split == "eval":  # results page gives only the mean of source and target AUC
                pv = float(pub_page[mode][m]["AUC"])
                ax.plot([pv, pv], [i - 0.38, i + 0.12], color=INK, lw=1.4, zorder=4)
        ax.axvline(50, color="#9E9E9E", lw=1, ls=(0, (3, 3)), zorder=1)
        ax.set_yticks(range(len(machines)), machines)
        ax.set_ylim(len(machines) - 0.5, -0.5)
        ax.set_xlim(25, 95)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        o = summ["official_score"]
        pub_score = pub[f"{split}_official_score"][mode]
        name = "Development set" if split == "dev" else "Evaluation set"
        label = "MSE" if mode == "MSE" else "Mahalanobis"
        ax.set_title(f"{name}, {label} mode\nofficial score: ours {o['mean']:.2f}, published {pub_score:.2f}\n"
                     f"our seeds: {o['min']:.2f} to {o['max']:.2f} ({o['n']} seeds)",
                     loc="left", fontsize=9.5, fontweight="bold")
        if r == 1:
            ax.set_xlabel("score in % (50 = random guessing)")

handles = [Line2D([], [], color=col, marker=mk, lw=2, markersize=7, markeredgecolor="white", label=f"{lab}: ours, seed mean and range")
           for _, lab, col, mk, _ in METRICS]
handles += [Line2D([], [], marker="D", lw=0, markerfacecolor="none", markeredgecolor=INK, markersize=6,
                   label="published value"),
            Line2D([], [], color=INK, lw=1.4, label="published 'AUC' column, results page (evaluation set)")]
fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.5)
fig.suptitle("DCASE 2026 Task 2 autoencoder baseline: our retrained runs against the published numbers",
             x=0.01, ha="left", fontweight="bold", fontsize=12)
out = ROOT / "docs" / "figures" / "task2_baseline.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=170)
print(out)
