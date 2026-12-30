"""Teaching chart for the Task 2 score: the three made-up checks and what each metric sees."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from section_score import evaluate_strict as evaluate  # noqa: E402  (old strict formula, for teaching)
from test_section import fixture  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEAL, ORANGE, GRAY, INK, MUTED = "#005E73", "#B44316", "#8A8FA3", "#1F2230", "#6B6F80"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#C9CCD6", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "axes.titlesize": 12})

ordered = fixture()
tie = fixture()
tie[-1]["score"] = 19
reverse = fixture()
for row in reverse:
    row["score"] *= -1
cases = [("All anomalies score highest", ordered), ("One anomaly ties the top normal clip", tie),
         ("Scores flipped", reverse)]
fig, axes = plt.subplots(3, 1, figsize=(8.2, 5.0), layout="constrained")
for ax, (title, rows) in zip(axes, cases):
    result = evaluate(rows)
    m = result["sections"][0]["metrics"]
    normal = sorted((r["score"] for r in rows if r["label"] == "normal"), reverse=True)
    top = normal[: len(normal) // 10]
    ax.axvspan(min(top) - 0.5, max(top) + 0.5, color=ORANGE, alpha=0.12, lw=0)
    for r in rows:
        anomaly = r["label"] == "anomaly"
        y = 0.25 if anomaly else -0.25
        ax.scatter(r["score"], y, s=42, zorder=3, color=TEAL if anomaly else GRAY,
                   marker="o" if r["domain"] == "source" or anomaly else "s")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_yticks([-0.25, 0.25], ["normal", "anomaly"])
    ax.set_ylim(-0.7, 0.7)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=10)
    ax.text(1.01, 0.5, f"AUC source {m['source']:.2f}\nAUC target {m['target']:.2f}\n"
            f"partial AUC {m['partial']:.2f}\nharmonic mean {result['harmonic']:.2f}",
            transform=ax.transAxes, va="center", fontsize=8.5, color=INK)
axes[-1].set_xlabel("anomaly score from the detector (22 made-up clips)")
fig.suptitle("What the Task 2 score rewards", x=0.01, ha="left", weight="bold", fontsize=12)
fig.text(0.01, -0.05, "Circles: source-domain normal clips. Squares: target-domain normal clips. Shaded: the top 10% of "
         "normal scores used by the partial AUC.\nHere a tie counts as a miss. Standard AUC gives a tie half credit "
         "(source AUC 0.975). scikit-learn also rescales the partial AUC (McClish), giving 0.934 for the middle row.", fontsize=8, color=MUTED)
Path("docs/figures").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/figures/section.png", dpi=200, bbox_inches="tight")
