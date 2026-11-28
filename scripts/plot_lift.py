"""Render docs/lift_chart.png from artifacts/lift_table.csv (used in the README)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

SERIES, TEXT, TEXT_2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"

src = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/lift_table.csv")
out = Path(sys.argv[2] if len(sys.argv) > 2 else "docs/lift_chart.png")
t = pd.read_csv(src)

fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
ax.bar(t["decile"], t["lift"], width=0.6, color=SERIES, zorder=3)
ax.axhline(1, color=TEXT_2, linewidth=1.2, linestyle=(0, (4, 3)), zorder=2)
ax.text(10.45, 1.06, "random = 1.0x", ha="right", va="bottom", color=TEXT_2, fontsize=9)
top = t.iloc[0]
ax.text(top["decile"], top["lift"] + 0.08, f"{top['lift']:.1f}x", ha="center", va="bottom",
        color=TEXT, fontsize=10, fontweight="bold")

ax.set_title("Conversion lift by score decile (held-out test set)", loc="left",
             color=TEXT, fontsize=12, pad=12)
ax.set_xlabel("Score decile (1 = highest-scored 10% of leads)", color=TEXT_2, fontsize=9)
ax.set_ylabel("Lift vs. average conversion rate", color=TEXT_2, fontsize=9)
ax.set_xticks(t["decile"])
ax.tick_params(colors=TEXT_2, labelsize=9, length=0)
ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.set_ylim(0, max(t["lift"]) * 1.15)
fig.tight_layout()
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, facecolor="white")
print(f"saved {out}")
