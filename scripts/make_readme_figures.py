"""Draws the README headline chart: how much each layer of information helps (test PR-AUC)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import average_precision_score as ap  # noqa: E402

from hitpredict import config as C, data as D, features as F, models as M, plots as P  # noqa: E402

P.set_style()
df = D.load_clean()
tr, te = D.artist_split(df)
a = M.load_models("audio_genre"); o = M.load_models("audio_only"); b = M.load_models("artist")
trB, teB = D.random_split(df); trB, teB = F.add_artist_features(trB, teB)
vals = {
    "Random\nguessing": te.hit.mean(),
    "Sound only": ap(te.hit, o["gbm"]["model"].predict_proba(te[C.FEATURES_AUDIO])[:, 1]),
    "Genre only": ap(te.hit, a["baseline"]["model"].predict_proba(te[C.FEATURES_AUDIO_GENRE])[:, 1]),
    "Sound +\ngenre": ap(te.hit, a["gbm"]["model"].predict_proba(te[C.FEATURES_AUDIO_GENRE])[:, 1]),
    "Sound + genre\n+ artist history": ap(teB.hit, b["gbm"]["model"].predict_proba(
        teB[C.FEATURES_AUDIO_GENRE + C.ARTIST_FEATURES])[:, 1]),
}
fig, ax = plt.subplots(figsize=(9, 3.8))
cols = [P.INK2, P.HIT, P.HIT, P.HIT, P.NONHIT]
bars = ax.bar(list(vals), list(vals.values()), color=cols, width=0.62)
for r, v in zip(bars, vals.values()):
    ax.text(r.get_x() + r.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontweight="bold")
ax.set_ylim(0, 0.8); ax.set_ylabel("Test PR-AUC (higher = better)")
ax.set_title("What it takes to spot a hit (unseen test set)")
ax.grid(axis="x", visible=False)
fig.savefig(C.FIG_DIR / "readme_staircase.png")
print({k.replace(chr(10), " "): round(v, 3) for k, v in vals.items()})
