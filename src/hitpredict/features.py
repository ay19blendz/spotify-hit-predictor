"""Feature preprocessing and artist track-record features."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def make_preprocessor(features: list[str]) -> ColumnTransformer:
    """Standardize numeric columns, one-hot encode categorical ones.

    Scaling does not matter for trees but it does for logistic regression
    (the penalty treats all coefficients equally) and for neural nets
    (gradient descent converges much faster on standardized inputs).
    """
    numeric = [f for f in features if f in C.AUDIO_NUMERIC + C.ARTIST_FEATURES]
    binary = [f for f in features if f in ("mode", "explicit")]
    onehot = [f for f in features if f in ("key", "time_signature", "track_genre")]
    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric),
            ("bin", "passthrough", binary),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), onehot),
        ],
        verbose_feature_names_out=False,
    )


def add_artist_features(train: pd.DataFrame, test: pd.DataFrame, k: float = 5.0):
    """Add an artist's track record, computed only from *training* labels.

    For a training row we use the artist's *other* training tracks
    (leave-one-out), so a track never sees its own popularity.
    For a test row we use all of the artist's training tracks.

    The averages are shrunk toward the global mean (empirical Bayes):
        prior = (sum_of_other_pops + k * global_mean) / (n_other + k)
    so an artist with 1 known song isn't trusted as much as one with 30.
    """
    train, test = train.copy(), test.copy()
    g_pop, g_hit = train.popularity.mean(), train.hit.mean()
    grp = train.groupby("primary_artist")
    s_pop, s_hit, n = grp.popularity.transform("sum"), grp.hit.transform("sum"), grp.popularity.transform("size")

    # leave-one-out for training rows
    n_other = n - 1
    train["artist_n_prior"] = n_other
    train["artist_prior_pop"] = (s_pop - train.popularity + k * g_pop) / (n_other + k)
    train["artist_prior_hit_rate"] = (s_hit - train.hit + k * g_hit) / (n_other + k)

    stats = grp.agg(s_pop=("popularity", "sum"), s_hit=("hit", "sum"), n=("hit", "size"))
    t = test.join(stats, on="primary_artist")
    t[["s_pop", "s_hit", "n"]] = t[["s_pop", "s_hit", "n"]].fillna(0)
    test["artist_n_prior"] = t.n
    test["artist_prior_pop"] = (t.s_pop + k * g_pop) / (t.n + k)
    test["artist_prior_hit_rate"] = (t.s_hit + k * g_hit) / (t.n + k)

    for d in (train, test):
        d["artist_is_new"] = (d.artist_n_prior == 0).astype(int)
        d["artist_n_prior"] = np.log1p(d.artist_n_prior)
    return train, test
