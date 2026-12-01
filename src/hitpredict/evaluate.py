"""Test-set metrics, bootstrap confidence intervals, profit analysis, subgroups."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)


# --------------------------------------------------------------------------- #
# Core metrics
# --------------------------------------------------------------------------- #
def precision_at_k(y, p, frac=0.10):
    """Of the top `frac` highest-scored tracks, what share are real hits?
    This is the metric a label with a fixed marketing budget cares about."""
    k = max(1, int(round(len(p) * frac)))
    top = np.argsort(-p)[:k]
    return float(np.mean(np.asarray(y)[top]))


def metric_table(y, p, threshold=0.5) -> dict:
    y = np.asarray(y)
    yhat = (p >= threshold).astype(int)
    base = y.mean()
    return {
        "PR-AUC (AP)": average_precision_score(y, p),
        "ROC-AUC": roc_auc_score(y, p),
        "Precision@10%": precision_at_k(y, p, 0.10),
        "Lift@10%": precision_at_k(y, p, 0.10) / base,
        "Recall@10%": recall_at_k(y, p, 0.10),
        "Brier": brier_score_loss(y, p),
        "Precision": precision_score(y, yhat, zero_division=0),
        "Recall": recall_score(y, yhat, zero_division=0),
        "F1": f1_score(y, yhat, zero_division=0),
    }


def recall_at_k(y, p, frac=0.10):
    y = np.asarray(y)
    k = max(1, int(round(len(p) * frac)))
    return float(y[np.argsort(-p)[:k]].sum() / max(1, y.sum()))


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #
def bootstrap_ci(y, preds: dict, metric=average_precision_score, n_boot=1000,
                 groups=None, seed=0) -> pd.DataFrame:
    """Percentile bootstrap CIs. If `groups` (artists) is given we resample
    whole artists, because tracks by the same artist are not independent.
    All models are scored on the *same* resamples so differences are paired."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    if groups is not None:
        codes, uniq = pd.factorize(groups)
        members = pd.Series(np.arange(len(y))).groupby(codes).apply(np.array).values
    scores = {k: [] for k in preds}
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, len(y), len(y))
        else:
            idx = np.concatenate(members[rng.integers(0, len(uniq), len(uniq))])
        if y[idx].min() == y[idx].max():
            continue
        for k, p in preds.items():
            scores[k].append(metric(y[idx], np.asarray(p)[idx]))
    rows = []
    for k, s in scores.items():
        s = np.array(s)
        rows.append({"model": k, "point": metric(y, np.asarray(preds[k])),
                     "ci_low": np.percentile(s, 2.5), "ci_high": np.percentile(s, 97.5)})
    return pd.DataFrame(rows), {k: np.array(v) for k, v in scores.items()}


# --------------------------------------------------------------------------- #
# Decision analysis
# --------------------------------------------------------------------------- #
def profit_curve(y, p, cost=10_000, revenue=50_000, n=200):
    """Expected profit if we promote every track scored above a threshold.

    promote a real hit   -> +revenue - cost
    promote a non-hit    -> -cost
    don't promote        -> 0  (we ignore the upside we miss; it's an opportunity cost)
    Returned per 1,000 tracks screened, so it doesn't depend on test-set size.
    """
    y = np.asarray(y)
    ts = np.unique(np.quantile(p, np.linspace(0, 1, n)))
    rows = []
    for t in ts:
        pick = p >= t
        tp = (pick & (y == 1)).sum()
        fp = (pick & (y == 0)).sum()
        profit = tp * (revenue - cost) - fp * cost
        rows.append({"threshold": t, "share_promoted": pick.mean(), "tp": tp, "fp": fp,
                     "profit_per_1000": profit / len(y) * 1000})
    return pd.DataFrame(rows)


def best_threshold(y, p, cost=10_000, revenue=50_000) -> float:
    pc = profit_curve(y, p, cost, revenue, n=400)
    return float(pc.loc[pc.profit_per_1000.idxmax(), "threshold"])


# --------------------------------------------------------------------------- #
# Subgroups
# --------------------------------------------------------------------------- #
NICHE_GENRES = {"classical", "opera", "ambient", "new-age", "piano", "sleep", "study",
                "jazz", "blues", "bluegrass", "world-music", "tango", "honky-tonk", "gospel"}


def add_subgroups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["grp_niche"] = np.where(df.track_genre.isin(NICHE_GENRES), "Niche / acoustic genres", "Other genres")
    df["grp_instrumental"] = np.where(df.instrumentalness > 0.5, "Instrumental", "Has vocals")
    df["grp_explicit"] = np.where(df.explicit == 1, "Explicit", "Clean")
    df["grp_collab"] = np.where(df.n_artists > 1, "Collaboration", "Solo artist")
    return df


def subgroup_table(df: pd.DataFrame, p, group_col: str, threshold: float) -> pd.DataFrame:
    """For each subgroup: size, true hit rate, mean predicted prob, recall, precision, AP."""
    d = df.assign(p=p, yhat=(np.asarray(p) >= threshold).astype(int))
    rows = []
    for g, s in d.groupby(group_col):
        rows.append({
            group_col: g, "n": len(s), "true hit rate": s.hit.mean(), "mean predicted": s.p.mean(),
            "flagged rate": s.yhat.mean(),
            "recall (hits caught)": s.loc[s.hit == 1, "yhat"].mean() if s.hit.sum() else np.nan,
            "precision": s.loc[s.yhat == 1, "hit"].mean() if s.yhat.sum() else np.nan,
            "PR-AUC": average_precision_score(s.hit, s.p) if 0 < s.hit.sum() < len(s) else np.nan,
        })
    return pd.DataFrame(rows)
