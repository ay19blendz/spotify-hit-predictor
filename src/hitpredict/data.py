"""Loading, cleaning, external matching, and train/test splitting."""
from __future__ import annotations

import re
import urllib.request

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_raw(force: bool = False) -> None:
    """Fetch the raw Spotify CSV and the Billboard Hot 100 summary if missing.

    The repo already ships both files, so you only need this if you deleted them.
    """
    C.DATA_RAW.mkdir(parents=True, exist_ok=True)
    C.DATA_EXT.mkdir(parents=True, exist_ok=True)
    if force or not C.SPOTIFY_CSV.exists():
        print("Downloading Spotify tracks dataset ...")
        df = pd.read_csv(C.SPOTIFY_URL)
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
        df.to_csv(C.SPOTIFY_CSV, index=False)
    if force or not C.BILLBOARD_CSV.exists():
        print("Downloading Billboard Hot 100 weekly charts (1958 to today) ...")
        bb = pd.read_csv(C.BILLBOARD_URL)
        summarize_billboard(bb).to_csv(C.BILLBOARD_CSV, index=False)
    print("Raw data ready.")


def summarize_billboard(weekly: pd.DataFrame) -> pd.DataFrame:
    """Collapse weekly chart rows into one row per (title, performer)."""
    return (
        weekly.groupby(["title", "performer"])
        .agg(first_week=("chart_week", "min"), last_week=("chart_week", "max"),
             peak_pos=("peak_pos", "min"), weeks_on_chart=("wks_on_chart", "max"))
        .reset_index()
    )


def load_raw() -> pd.DataFrame:
    if not C.SPOTIFY_CSV.exists():
        download_raw()
    return pd.read_csv(C.SPOTIFY_CSV)


# --------------------------------------------------------------------------- #
# Text normalization (used for de-duplication and Billboard matching)
# --------------------------------------------------------------------------- #
_PAREN = re.compile(r"\(.*?\)|\[.*?\]")
_SUFFIX = re.compile(r" - .*")          # " - Remastered 2011", " - Live", ...
_NONALNUM = re.compile(r"[^a-z0-9 ]")
_FEAT_SPLIT = re.compile(r" featuring | feat\.? | ft\.? | & | x | with |, | and ")


def norm_title(s) -> str:
    s = str(s).lower()
    s = _PAREN.sub("", s)
    s = _SUFFIX.sub("", s)
    s = _NONALNUM.sub("", s)
    return re.sub(" +", " ", s).strip()


def norm_artist(s) -> str:
    """Normalize the *first* credited artist."""
    s = str(s).lower().split(";")[0]
    s = _FEAT_SPLIT.split(s)[0]
    s = _NONALNUM.sub("", s)
    return re.sub(" +", " ", s).strip()


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean(raw: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_df, log) where log records how many rows each step removed."""
    log = []
    df = raw.copy()

    def step(name, new):
        log.append({"step": name, "rows_before": len(df), "rows_after": len(new),
                    "removed": len(df) - len(new)})
        return new

    df = step("Drop rows with missing artist/album/title", df.dropna(subset=["artists", "album_name", "track_name"]))
    df = step("Drop broken audio analysis (tempo=0, duration=0, or time_signature=0)",
              df[(df.tempo > 0) & (df.duration_ms > 0) & (df.time_signature > 0)])

    # Same track_id listed under several genres -> keep one row (its first genre).
    n_genres = df.groupby("track_id").track_genre.transform("nunique")
    df = df.assign(n_genre_tags=n_genres)
    df = step("Collapse same track_id listed under multiple genres", df.drop_duplicates("track_id", keep="first"))

    # Same song released several times (single, album, compilation, remaster).
    # Spotify gives the copies near-zero popularity, which is label noise.
    # Keep the most popular version of each (title, first artist).
    df = df.assign(_t=df.track_name.map(norm_title), _a=df.artists.map(norm_artist))
    df = df.sort_values("popularity", ascending=False)
    df = step("Keep most popular version of re-released songs (same title + artist)",
              df.drop_duplicates(["_t", "_a"], keep="first"))

    # Derived columns
    df = df.assign(
        duration_min=df.duration_ms / 60000,
        explicit=df.explicit.astype(int),
        primary_artist=df.artists.str.split(";").str[0],
        n_artists=df.artists.str.count(";") + 1,
        hit=(df.popularity >= C.HIT_THRESHOLD).astype(int),
    )
    df = df.sort_values("track_id").reset_index(drop=True)
    log = pd.DataFrame(log)
    if verbose:
        print(log.to_string(index=False))
        print(f"\nFinal: {len(df):,} tracks, {df.primary_artist.nunique():,} artists, "
              f"{df.track_genre.nunique()} genres, hit rate {df.hit.mean():.1%}")
    return df, log


def attach_billboard(df: pd.DataFrame) -> pd.DataFrame:
    """Flag tracks that appeared on the Billboard Hot 100 (any week, 1958-2026)."""
    bb = pd.read_csv(C.BILLBOARD_CSV)
    bb = bb.assign(_t=bb.title.map(norm_title), _a=bb.performer.map(norm_artist))
    bb = (bb.groupby(["_t", "_a"])
            .agg(bb_peak=("peak_pos", "min"), bb_weeks=("weeks_on_chart", "max"))
            .reset_index())
    out = df.merge(bb, on=["_t", "_a"], how="left")
    out["on_hot100"] = out.bb_peak.notna().astype(int)
    return out


def build_clean_dataset(save: bool = True, verbose: bool = True) -> pd.DataFrame:
    df, log = clean(load_raw(), verbose=verbose)
    df = attach_billboard(df).drop(columns=["_t", "_a"])
    if save:
        C.DATA_PROC.mkdir(parents=True, exist_ok=True)
        df.to_csv(C.CLEAN_CSV, index=False)
        log.to_csv(C.RESULTS_DIR / "cleaning_log.csv", index=False)
    return df


def load_clean() -> pd.DataFrame:
    if not C.CLEAN_CSV.exists():
        return build_clean_dataset(verbose=False)
    return pd.read_csv(C.CLEAN_CSV)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def artist_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = C.SEED):
    """Train/test split where no artist appears on both sides.

    This mimics the real use case: scoring a demo from an artist the model has
    never seen. Stratified so both sides have the same hit rate.
    """
    k = int(round(1 / test_frac))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, df.hit, groups=df.primary_artist))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def random_split(df: pd.DataFrame, test_frac: float = 0.2, seed: int = C.SEED):
    """Plain stratified split by track. Artists can be on both sides."""
    rng = np.random.default_rng(seed)
    test_mask = np.zeros(len(df), bool)
    for _, idx in df.groupby("hit").indices.items():
        pick = rng.choice(idx, size=int(round(len(idx) * test_frac)), replace=False)
        test_mask[pick] = True
    return df[~test_mask].reset_index(drop=True), df[test_mask].reset_index(drop=True)
