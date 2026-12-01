"""Project-wide constants: paths, feature lists, the hit threshold, random seed."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_EXT = ROOT / "data" / "external"
DATA_PROC = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"

SPOTIFY_CSV = DATA_RAW / "spotify_tracks.csv"
BILLBOARD_CSV = DATA_EXT / "billboard_hot100_songs.csv"
CLEAN_CSV = DATA_PROC / "tracks_clean.csv"

# Public mirrors, used by data.download_raw() if the files are missing.
SPOTIFY_URL = (
    "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/"
    "resolve/main/dataset.csv"
)
BILLBOARD_URL = (
    "https://raw.githubusercontent.com/utdata/rwd-billboard-data/main/"
    "data-out/hot-100-current.csv"
)

SEED = 142

# A track is a "hit" if its Spotify popularity is at least this value.
# After cleaning this is roughly the top 15% of tracks (see notebook 00).
HIT_THRESHOLD = 60

AUDIO_NUMERIC = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_min",
]
AUDIO_CATEGORICAL = ["key", "mode", "time_signature", "explicit"]
GENRE = ["track_genre"]

# Features a label could know about an unreleased demo by a new artist.
FEATURES_AUDIO = AUDIO_NUMERIC + AUDIO_CATEGORICAL
FEATURES_AUDIO_GENRE = FEATURES_AUDIO + GENRE
# Extra "who made it" features, only valid when the artist has a track record.
ARTIST_FEATURES = ["artist_prior_pop", "artist_prior_hit_rate", "artist_n_prior", "artist_is_new", "n_artists"]
