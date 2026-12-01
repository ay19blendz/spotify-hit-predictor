"""Shared plotting style and helper charts (matplotlib only)."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from . import config as C
from .models import MODEL_INFO

# Palette (validated for color-vision deficiency; see README "Figures")
HIT, NONHIT = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#257de0", "#0f4a96"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8b", "#b3282a"])


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": INK2, "axes.edgecolor": "#bbbbbb",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "legend.frameon": False,
        "lines.linewidth": 2, "patch.linewidth": 0,
    })


def save(fig, name):
    C.FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png")


def label(k):
    return MODEL_INFO[k][0]


def color(k):
    return MODEL_INFO[k][1]


def _style_for(k):
    return dict(color=color(k), ls="--" if k == "baseline" else "-", lw=1.6 if k == "baseline" else 2)


# --------------------------------------------------------------------------- #
# EDA
# --------------------------------------------------------------------------- #
def feature_by_hit(df, feature, ax=None, bins=40):
    """Overlaid density histograms of one feature for hits vs non-hits."""
    ax = ax or plt.gca()
    lo, hi = np.nanpercentile(df[feature], [0.5, 99.5])
    b = np.linspace(lo, hi, bins)
    for val, col, name in [(0, NONHIT, "Not a hit"), (1, HIT, "Hit")]:
        ax.hist(df.loc[df.hit == val, feature].clip(lo, hi), bins=b, density=True,
                histtype="stepfilled", alpha=0.35, color=col, label=name)
        ax.hist(df.loc[df.hit == val, feature].clip(lo, hi), bins=b, density=True,
                histtype="step", color=col, lw=1.6)
    ax.set_title(feature)
    ax.set_yticks([])
    return ax


def genre_hit_rates(df, top=20, ax=None):
    rates = df.groupby("track_genre").hit.mean().sort_values()
    show = pd.concat([rates.head(top // 2), rates.tail(top // 2)])
    ax = ax or plt.gca()
    cols = [HIT if v > df.hit.mean() else NONHIT for v in show.values]
    ax.barh(show.index, show.values * 100, color=cols, height=0.7)
    for i, v in enumerate(show.values):
        ax.text(v * 100 + 0.8, i, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
    ax.axvline(df.hit.mean() * 100, color=INK2, lw=1, ls="--")
    ax.text(df.hit.mean() * 100 + 1, -0.9, f"overall {df.hit.mean():.0%}", color=INK2, fontsize=9)
    ax.set_xlabel("Hit rate (%)")
    ax.grid(axis="y", visible=False)
    return ax


# --------------------------------------------------------------------------- #
# Model comparison
# --------------------------------------------------------------------------- #
def pr_curves(y, preds: dict, ax=None):
    ax = ax or plt.gca()
    for k, p in preds.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, label=label(k), **_style_for(k))
    ax.axhline(np.mean(y), color=INK2, lw=1, ls=":")
    ax.text(0.99, np.mean(y) + 0.01, "random guessing", ha="right", va="bottom", color=INK2, fontsize=9)
    ax.set(xlabel="Recall (share of real hits we catch)", ylabel="Precision (share of flagged tracks that are hits)",
           xlim=(0, 1), ylim=(0, 1), title="Precision-recall curves (test set)")
    ax.legend(loc="upper right")
    return ax


def roc_curves(y, preds: dict, ax=None):
    ax = ax or plt.gca()
    for k, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=label(k), **_style_for(k))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    ax.legend(loc="lower right")
    return ax


def calibration(y, preds: dict, ax=None, bins=10):
    ax = ax or plt.gca()
    for k, p in preds.items():
        frac, mean = calibration_curve(y, p, n_bins=bins, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=5, label=label(k), **_style_for(k))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls=":")
    ax.set(xlabel="Predicted probability", ylabel="Actual hit rate", title="Calibration",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", fontsize=8)
    return ax


def ci_forest(ci: pd.DataFrame, metric_name="PR-AUC", ax=None):
    """Point estimate + 95% bootstrap CI per model."""
    ax = ax or plt.gca()
    ci = ci.sort_values("point")
    for i, r in enumerate(ci.itertuples()):
        ax.plot([r.ci_low, r.ci_high], [i, i], color=color(r.model), lw=3, solid_capstyle="round")
        ax.plot(r.point, i, "o", color=color(r.model), ms=8, mec="white", mew=2)
        ax.text(r.ci_high + 0.004, i, f"{r.point:.3f}  [{r.ci_low:.3f}, {r.ci_high:.3f}]",
                va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(ci)), [label(m) for m in ci.model])
    ax.set_xlabel(f"{metric_name} with 95% bootstrap CI (resampling artists)")
    ax.grid(axis="y", visible=False)
    lo, hi = ci.ci_low.min(), ci.ci_high.max()
    ax.set_xlim(lo - 0.02, hi + (hi - lo) * 0.6)
    return ax


def profit_curves(curves: dict, ax=None):
    ax = ax or plt.gca()
    for k, pc in curves.items():
        ax.plot(pc.share_promoted * 100, pc.profit_per_1000 / 1e3, label=label(k), **_style_for(k))
        b = pc.loc[pc.profit_per_1000.idxmax()]
        ax.plot(b.share_promoted * 100, b.profit_per_1000 / 1e3, "o", color=color(k), ms=7, mec="white", mew=1.5)
    ax.axhline(0, color=INK2, lw=1)
    ax.set(xlabel="Share of tracks promoted (%)", ylabel="Profit per 1,000 tracks screened ($k)",
           title="Profit vs how many tracks we promote")
    ax.legend(loc="lower left", fontsize=8)
    return ax


def importance_bar(imp: pd.Series, ax=None, title="Permutation importance", n=15):
    ax = ax or plt.gca()
    imp = imp.sort_values().tail(n)
    ax.barh(imp.index, imp.values, color=HIT, height=0.65)
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    return ax
