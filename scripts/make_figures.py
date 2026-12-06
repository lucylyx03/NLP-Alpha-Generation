"""Draw the README figures from the notebook outputs (numbers copied from notebooks/nlp_alpha_generation.ipynb).

    python scripts/make_figures.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import FancyBboxPatch

IMG = Path(__file__).resolve().parents[1] / "docs" / "img"
GREEN, RED, BLUE, ORANGE, GREY = "#2e9d5b", "#d64545", "#2f6fb5", "#e8762c", "#9aa3ad"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1) chronological split
fig, ax = plt.subplots(figsize=(9, 2.2))
ax.add_patch(FancyBboxPatch((0, 0.2), 70, 0.6, boxstyle="square,pad=0", color=BLUE))
ax.add_patch(FancyBboxPatch((70, 0.2), 30, 0.6, boxstyle="square,pad=0", color=ORANGE))
ax.text(35, 0.5, "TRAIN: 2,410 events\n2023-08-16 to 2025-07-31", ha="center", va="center", color="white", fontweight="bold")
ax.text(85, 0.5, "TEST: 1,034 events\n2025-07-31 to 2026-02-19", ha="center", va="center", color="white", fontweight="bold")
ax.set_xlim(0, 100)
ax.set_ylim(0, 1)
ax.axis("off")
ax.set_title("Chronological split, never a random shuffle", fontweight="bold", loc="left")
save(fig, "split.png")

# 2) bake-off heatmap (out-of-sample ROC-AUC)
models = ["Logistic Regression", "MLP (neural net)", "Random Forest", "Gradient Boosting", "Stacking ensemble"]
groups = ["FA only", "NLP only", "Market only", "All combined"]
auc = np.array([[0.497, 0.504, 0.498, 0.508], [0.499, 0.505, 0.496, 0.528], [0.497, 0.515, 0.488, 0.504],
                [0.501, 0.501, 0.484, 0.515], [0.503, 0.512, 0.509, 0.506]])
fig, ax = plt.subplots(figsize=(8.5, 4.2))
sns.heatmap(auc, annot=True, fmt=".3f", cmap="RdYlGn", center=0.5, vmin=0.47, vmax=0.53, linewidths=1, ax=ax,
            xticklabels=groups, yticklabels=models, cbar_kws={"label": "Out-of-sample ROC-AUC (0.500 = coin flip)"})
ax.set_title("Model bake-off: 5 models x 4 feature groups", fontweight="bold", loc="left")
save(fig, "bakeoff_heatmap.png")

# 3) mean AUC by feature group (average over the five models)
mean = auc.mean(axis=0)
fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.bar(groups, mean, color=[GREY, BLUE, GREY, GREEN])
ax.axhline(0.5, color=RED, ls="--", lw=1.2)
ax.text(3.45, 0.5005, "coin flip", color=RED, ha="right", fontsize=9)
for b, v in zip(bars, mean):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.0008, f"{v:.3f}", ha="center", fontweight="bold")
ax.set_ylim(0.48, 0.525)
ax.set_ylabel("Mean out-of-sample AUC over 5 models")
ax.set_title("Where the signal lives (average over the five models)", fontweight="bold", loc="left")
save(fig, "auc_by_feature_group.png")

# 4) walk-forward backtest, quarterly long/short return
q = ["2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4", "2026Q1"]
ls = np.array([-0.0023, 0.0108, 0.0122, -0.0013, 0.0124, 0.0130, -0.0190]) * 100
fig, ax = plt.subplots(figsize=(8.5, 4))
bars = ax.bar(q, ls, color=[GREEN if v > 0 else RED for v in ls])
for b, v in zip(bars, ls):
    ax.text(b.get_x() + b.get_width() / 2, v + (0.06 if v > 0 else -0.14), f"{v:+.2f}%", ha="center", fontsize=9)
ax.axhline(0, color="black", lw=0.8)
ax.set_ylabel("Long/short return per quarter (%)")
ax.set_title("Walk-forward backtest: 4 of 7 quarters profitable (57%)", fontweight="bold", loc="left")
save(fig, "backtest_quarterly.png")

# 5) top feature importances (notebook section 7.2)
feats = ["vol_20d", "momentum_2m", "ret_lag2", "volume_ratio", "log_market_cap"]
imp = [0.087844, 0.071212, 0.066626, 0.065286, 0.065093]
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.barh(feats[::-1], imp[::-1], color=BLUE)
for y, v in enumerate(imp[::-1]):
    ax.text(v + 0.001, y, f"{v:.3f}", va="center", fontsize=9)
ax.set_xlim(0, 0.1)
ax.set_xlabel("Feature importance")
ax.set_title("Top 5 features of the best model", fontweight="bold", loc="left")
save(fig, "feature_importance.png")

# 6) evasive calls vs normal calls
fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.6))
lab = ["Normal\n(n=2,757)", "Evasive, top 10%\n(n=309)"]
axs[0].bar(lab, [0.0546 * 100, 0.0630 * 100], color=[GREY, ORANGE])
for i, v in enumerate([5.46, 6.30]):
    axs[0].text(i, v + 0.08, f"{v:.2f}%", ha="center", fontweight="bold")
axs[0].set_ylim(0, 7.5)
axs[0].set_title("Return volatility", fontweight="bold", loc="left")
axs[1].bar(lab, [51.47, 49.51], color=[GREY, ORANGE])
for i, v in enumerate([51.47, 49.51]):
    axs[1].text(i, v + 0.15, f"{v:.1f}%", ha="center", fontweight="bold")
axs[1].set_ylim(45, 54)
axs[1].axhline(50, color=RED, ls="--", lw=1)
axs[1].set_title("Share of calls with next-day gain", fontweight="bold", loc="left")
save(fig, "evasion.png")
print("figures written to", IMG)
