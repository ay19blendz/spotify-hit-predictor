"""Reproduce every result headlessly (about an hour on a 2-core machine).

    python scripts/run_pipeline.py            # clean data + tune all models
    python scripts/run_pipeline.py --fast     # skip tuning if saved models exist

Notebooks 02-04 load whatever this script (or notebook 02) saved in models/.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hitpredict import config as C, data as D, features as F, models as M  # noqa: E402

FAST = "--fast" in sys.argv


def main():
    t0 = time.time()
    df = D.build_clean_dataset()

    # Scenario A: unknown artist (artist-grouped split), audio + genre features
    train, test = D.artist_split(df)
    if not (FAST and (C.MODEL_DIR / "audio_genre_gbm.joblib").exists()):
        print("\n== Scenario A: new artist, audio + genre ==")
        M.tune_all(train, C.FEATURES_AUDIO_GENRE, tag="audio_genre")

    # Ablation: audio only (no genre). Only the two strongest model families.
    if not (FAST and (C.MODEL_DIR / "audio_only_gbm.joblib").exists()):
        print("\n== Ablation: audio only ==")
        M.tune_all(train, C.FEATURES_AUDIO, keys=["logreg", "gbm"], tag="audio_only")

    # Scenario B: known artist (random split), + artist track-record features
    if not (FAST and (C.MODEL_DIR / "artist_gbm.joblib").exists()):
        print("\n== Scenario B: established artist, + track record ==")
        trB, teB = D.random_split(df)
        trB, teB = F.add_artist_features(trB, teB)
        feats = C.FEATURES_AUDIO_GENRE + C.ARTIST_FEATURES
        M.tune_all(trB, feats, keys=["logreg", "gbm"], tag="artist")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
