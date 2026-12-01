"""Model definitions, hyperparameter grids, and cross-validated tuning."""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import make_preprocessor

# Display names + colors used in every plot, so a model is the same color everywhere.
MODEL_INFO = {
    "baseline":  ("Genre baseline", "#9aa0a6"),
    "logreg":    ("Logistic regression", "#257de0"),
    "cart":      ("Decision tree (CART)", "#f47230"),
    "rf":        ("Random forest", "#00b894"),
    "gbm":       ("Gradient boosting", "#6a4ce2"),
    "mlp":       ("Neural net (MLP)", "#ec4647"),
}


class GenreRateBaseline:
    """Predict each genre's training hit rate. No audio at all.

    This is the 'dumb but honest' benchmark: if a fancy model can't beat
    'pop songs are hits more often than black-metal songs', it learned nothing.
    """

    def fit(self, X, y):
        d = pd.DataFrame({"g": X["track_genre"].values, "y": np.asarray(y)})
        self.rate_ = d.groupby("g").y.mean().to_dict()
        self.prior_ = d.y.mean()
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = X["track_genre"].map(self.rate_).fillna(self.prior_).values
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


def model_specs(features: list[str]) -> dict:
    """Return {key: (pipeline, param_grid)}. Grids are kept small on purpose:
    5-fold CV x grid size = number of fits, and we have ~60k rows."""
    pre = lambda: make_preprocessor(features)
    return {
        "logreg": (
            Pipeline([("pre", pre()), ("clf", LogisticRegression(
                solver="saga", max_iter=3000, class_weight="balanced"))]),
            {"clf__C": [0.01, 0.1, 1.0], "clf__l1_ratio": [0.0, 1.0]},   # l1_ratio 0 = ridge (L2), 1 = lasso (L1)
        ),
        "cart": (
            Pipeline([("pre", pre()), ("clf", DecisionTreeClassifier(
                class_weight="balanced", random_state=C.SEED))]),
            {"clf__max_depth": [6, 10, 15, 20, None], "clf__min_samples_leaf": [5, 20, 50, 100]},
        ),
        "rf": (
            Pipeline([("pre", pre()), ("clf", RandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample",
                n_jobs=-1, random_state=C.SEED))]),
            {"clf__max_features": [0.1, 0.3], "clf__min_samples_leaf": [5, 20]},
        ),
        "gbm": (
            Pipeline([("pre", pre()), ("clf", HistGradientBoostingClassifier(
                max_iter=600, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=30, random_state=C.SEED))]),
            {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 63],
             "clf__l2_regularization": [0.0, 1.0]},
        ),
        "mlp": (
            Pipeline([("pre", pre()), ("clf", MLPClassifier(
                early_stopping=True, max_iter=200, n_iter_no_change=10,
                batch_size=256, random_state=C.SEED))]),
            {"clf__hidden_layer_sizes": [(64,), (128, 64)], "clf__alpha": [1e-4, 1e-2]},
        ),
    }


def cv_splitter(seed: int = C.SEED):
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)


def tune_all(train: pd.DataFrame, features: list[str], keys=None, tag: str = "audio_genre",
             verbose: bool = True) -> dict:
    """Grid-search each model with 5-fold artist-grouped CV.

    Scoring = average precision (area under the precision-recall curve).
    Returns {key: dict(model=fitted best pipeline, cv=DataFrame, oof=array, best=dict)}.
    Also saves models and a summary JSON.
    """
    X, y, groups = train[features], train.hit.values, train.primary_artist.values
    specs = model_specs(features)
    keys = keys or list(specs)
    out = {}

    # Baseline needs no tuning, but we still get out-of-fold predictions for it.
    if "track_genre" in features:
        base = GenreRateBaseline()
        oof = np.zeros(len(train))
        for tr, va in cv_splitter().split(X, y, groups):
            oof[va] = clone_baseline().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
        out["baseline"] = dict(model=base.fit(X, y), cv=None, oof=oof, best={}, seconds=0.0)

    for k in keys:
        pipe, grid = specs[k]
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=cv_splitter(),
                          n_jobs=1 if k == "rf" else -1, refit=True)
        gs.fit(X, y, groups=groups)
        # Out-of-fold predictions of the *best* config (used to pick thresholds later)
        oof = cross_val_predict(clone(gs.best_estimator_), X, y, groups=groups, cv=cv_splitter(),
                                method="predict_proba", n_jobs=1 if k == "rf" else -1)[:, 1]
        sec = time.time() - t0
        cv = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
        out[k] = dict(model=gs.best_estimator_, cv=cv, oof=oof,
                      best={p.replace("clf__", ""): v for p, v in gs.best_params_.items()}, seconds=sec)
        if verbose:
            print(f"{MODEL_INFO[k][0]:<24} best CV AP = {gs.best_score_:.3f}   "
                  f"params = {out[k]['best']}   ({sec/60:.1f} min)")
    save_models(out, tag)
    return out


def clone_baseline():
    return GenreRateBaseline()


def save_models(results: dict, tag: str) -> None:
    C.MODEL_DIR.mkdir(exist_ok=True)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    summary = {}
    for k, r in results.items():
        joblib.dump(r["model"], C.MODEL_DIR / f"{tag}_{k}.joblib", compress=3)
        np.save(C.MODEL_DIR / f"{tag}_{k}_oof.npy", r["oof"])
        if r["cv"] is not None:
            r["cv"].assign(params=r["cv"].params.astype(str)).to_csv(
                C.RESULTS_DIR / f"cv_{tag}_{k}.csv", index=False)
        summary[k] = {"best_params": {a: (list(b) if isinstance(b, tuple) else b) for a, b in r["best"].items()},
                      "cv_ap": None if r["cv"] is None else float(r["cv"].mean_test_score.max()),
                      "minutes": round(r["seconds"] / 60, 2)}
    with open(C.RESULTS_DIR / f"tuning_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)


def load_models(tag: str = "audio_genre") -> dict:
    out = {}
    for k in MODEL_INFO:
        p = C.MODEL_DIR / f"{tag}_{k}.joblib"
        if p.exists():
            out[k] = dict(model=joblib.load(p), oof=np.load(C.MODEL_DIR / f"{tag}_{k}_oof.npy"))
    return out
