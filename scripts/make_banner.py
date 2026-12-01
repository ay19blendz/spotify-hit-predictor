"""Draws figures/banner.png for the README."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "figures" / "banner.png"
BG, INK, SUB = "#0f1b2d", "#ffffff", "#9fb3c8"
BLUE, ORANGE = "#338ced", "#f47230"

rng = np.random.default_rng(7)
n = 64
heights = np.abs(np.sin(np.linspace(0, 3.2 * np.pi, n))) * 0.55 + rng.uniform(0.08, 0.45, n)
hits = rng.choice(n, 8, replace=False)

fig = plt.figure(figsize=(12, 3.6), dpi=200)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 12); ax.set_ylim(0, 3.6); ax.axis("off")
ax.add_patch(FancyBboxPatch((0.05, 0.05), 11.9, 3.5, boxstyle="round,pad=0,rounding_size=0.25",
                            fc=BG, ec="none"))

# equalizer: most bars blue, a few "hits" orange
x0, w = 6.3, 5.3 / n
for i, h in enumerate(heights):
    c = ORANGE if i in hits else BLUE
    a = 1.0 if i in hits else 0.55
    ax.add_patch(FancyBboxPatch((x0 + i * w, 1.8 - h), w * 0.62, 2 * h,
                                boxstyle="round,pad=0,rounding_size=0.02", fc=c, ec="none", alpha=a))

ax.text(0.55, 2.55, "Can a demo sound", color=INK, fontsize=30, fontweight="bold", va="center")
ax.text(0.55, 1.95, "like a hit?", color=ORANGE, fontsize=30, fontweight="bold", va="center")
ax.text(0.57, 1.25, "Predicting Spotify hits from audio features", color=SUB, fontsize=13, va="center")
ax.text(0.57, 0.62, "IEOR 142A  ·  UC Berkeley  ·  Fall 2026", color=SUB, fontsize=10.5, va="center")

fig.savefig(OUT, transparent=True)
print("saved", OUT)
