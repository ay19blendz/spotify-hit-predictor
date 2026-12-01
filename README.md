# Can a Demo Sound Like a Hit? Predicting Spotify Hits from Audio Features

**IEOR 142A · Fall 2026 · Team project**

*Team: (names here)*

> Code, notebooks and write-up drafted with AI assistance (Claude), as permitted for this project. All results are reproducible from this repo.

Record labels and indie artists want to know whether a new track has the ingredients of a hit *before* spending on marketing. We frame this as supervised classification: given a track's audio features and genre, predict whether its Spotify popularity reaches **60+** (roughly the top 12% of tracks). We compare five model families, translate predictions into a promote/don't-promote profit decision, audit fairness toward niche genres, and validate against the Billboard Hot 100.

![PR curves](figures/03_pr_roc_curves.png)

## Key results

Test set = 14,876 tracks by **3,446 artists never seen in training** (artist-grouped split).

| Model | Test PR-AUC [95% CI] | ROC-AUC | Precision in top 10% | Lift@10% | Profit / 1,000 tracks* |
|---|---|---|---|---|---|
| Genre baseline (no audio) | 0.490 [0.42, 0.56] | 0.879 | 57.0% | 4.7x | $2.12M |
| Logistic regression (L1) | 0.500 [0.44, 0.57] | 0.884 | 56.7% | 4.7x | $2.15M |
| Decision tree (CART) | 0.466 [0.39, 0.54] | 0.818 | 49.7% | 4.1x | $1.68M |
| Random forest | 0.569 [0.50, 0.64] | 0.886 | 57.4% | 4.8x | $2.26M |
| **Gradient boosting** (recommended) | **0.566 [0.49, 0.64]** | **0.896** | **57.8%** | **4.8x** | **$2.26M** |
| Neural net (MLP) | 0.576 [0.50, 0.66] | 0.896 | 58.8% | 4.9x | $2.25M |

<sub>*Promote a track for $10k; a promoted hit returns $50k. "Promote everything" loses $4.0M per 1,000 tracks. Thresholds chosen on out-of-fold training predictions. CIs from a 1,000-draw cluster bootstrap over artists. Random guessing: PR-AUC 0.12.</sub>

**Findings**

1. **Most of what's predictable is genre.** A genre-only lookup already gets lift 4.7x. Audio adds about **+0.08 PR-AUC**, and only nonlinear models (boosting, forest, MLP) extract it. Those three are statistically tied; logistic regression barely beats the baseline.
2. **Who you are beats what you sound like.** Audio explains ~7% of popularity variance, genre ~40%, the artist's other songs ~61%. Adding an artist's track record lifts boosting from 0.57 to **0.69** PR-AUC (Scenario B).
3. **Hit "recipe"** (partial dependence): 3 to 3.5 minutes, loud but not maxed out (≈ -4 dB), has vocals, not extreme energy.
4. **Fairness surprise.** Real hits in niche/instrumental music are flagged only ~0.6 to 0.7x as often as mainstream hits. Removing genre does *not* fix this: the audio-only model has the same disparity ratio and catches half as many niche hits. The penalty comes from the sound itself; genre-aware ranking is the better mitigation.
5. **External validation.** Without ever seeing chart data, the models rank Billboard Hot 100 songs at ROC-AUC ≈ 0.84.
6. **Label noise exists.** Some top "false alarms" are famous songs (e.g. Lana Del Rey's "Born To Die") that appear in the dataset only as compilation copies with popularity near 0.

## Notebooks

Read them in order. They render on GitHub with outputs; run them in Jupyter to use the widgets (sliders and dropdowns).

| Notebook | What's inside |
|---|---|
| [`00_data_sourcing_and_cleaning`](notebooks/00_data_sourcing_and_cleaning.ipynb) | Sources, data dictionary, removing ~35% duplicate/re-release rows, hit definition, Billboard cross-check |
| [`01_eda`](notebooks/01_eda.ipynb) | Hits vs non-hits, genre effects, correlations, "what explains popularity". **Interactive:** feature explorer, 2D scatter, genre fingerprint |
| [`02_modeling`](notebooks/02_modeling.ipynb) | Artist-grouped split, preprocessing, how each model works, grid searches with 5-fold grouped CV, coefficients, tree, ablations |
| [`03_evaluation_and_impact`](notebooks/03_evaluation_and_impact.ipynb) | Test metrics, bootstrap CIs, calibration, profit model, permutation importance, partial dependence, fairness audit, Billboard validation, Scenario B, error analysis, impact and limitations. **Interactive:** cost/revenue what-if |
| [`04_hit_predictor_playground`](notebooks/04_hit_predictor_playground.ipynb) | **Interactive:** design a track with sliders, sweep one feature, look up a real song, find the nearest real hits |

## Quick start

```bash
git clone <this-repo-url> && cd spotify-hit-predictor
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                             # open notebooks/ and run top to bottom
```

All data and trained models are included, so every notebook runs in seconds. To reproduce everything from scratch (cleaning + all grid searches, about an hour on a 2-core machine):

```bash
python scripts/run_pipeline.py
```

or set `RETUNE = True` at the top of notebook 02. If you get a scikit-learn version warning when loading models, run the pipeline once to re-train them with your version.

## Methodology at a glance

| Step | Choice | Why |
|---|---|---|
| Target | `hit = popularity ≥ 60` (12% positive) | The real decision is binary (promote or not) |
| Cleaning | One row per track ID; keep the most popular version of re-released songs; drop broken audio rows | Duplicates leak test labels into training; compilation copies have fake near-zero popularity |
| Split | 80/20, **grouped by primary artist**, stratified | A new artist's demo is the use case; random splits let models memorize artists |
| Tuning | Grid search, 5-fold `StratifiedGroupKFold`, scored by PR-AUC | Imbalanced classes make accuracy meaningless |
| Thresholds | Maximize expected profit on out-of-fold predictions | False negatives ($40k) cost 4x false positives ($10k) |
| Uncertainty | Cluster bootstrap over artists, paired comparisons | Tracks by the same artist aren't independent |
| Interpretation | Coefficients, tree plot, permutation importance, partial dependence | |
| Fairness | Subgroup recall/precision/calibration for niche genres, instrumental, explicit, collaborations; audio-only ablation | Proposal's question about penalizing niche music |

Models: genre baseline, logistic regression (L1/L2), CART, random forest, gradient boosting (`HistGradientBoostingClassifier`, the XGBoost/LightGBM family), and a multilayer perceptron.

## Repository layout

```
├── data/
│   ├── raw/spotify_tracks.csv              114k tracks (Kaggle, Maharshi Pandya)
│   ├── external/billboard_hot100_songs.csv one row per Hot 100 song, 1958 to Nov 2026
│   └── processed/tracks_clean.csv          74k cleaned tracks + Billboard match
├── notebooks/                              00 to 04, see above
├── src/hitpredict/
│   ├── config.py      paths, feature lists, hit threshold, seed
│   ├── data.py        download, cleaning, Billboard matching, splits
│   ├── features.py    preprocessing pipeline, artist track-record features
│   ├── models.py      model definitions, grids, grouped-CV tuning, save/load
│   ├── evaluate.py    metrics, bootstrap CIs, profit curves, subgroup tables
│   └── plots.py       shared style and charts
├── scripts/run_pipeline.py                 reproduce all training headlessly
├── models/                                 tuned models + out-of-fold predictions
├── results/                                CV tables, test metrics, CIs, fairness tables (CSV/JSON)
└── figures/                                every chart, PNG (ready for the report)
```

## Data sources

* **Spotify Tracks Dataset**, Maharshi Pandya, 2022. [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) · [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset). Collected via the Spotify Web API. BSD license.
* **Billboard Hot 100 weekly charts**, UT Austin *Reporting with Data* project. [utdata/rwd-billboard-data](https://github.com/utdata/rwd-billboard-data).
* Spotify stopped serving audio features to new API apps on Nov 27, 2024 ([Spotify developer blog](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)), which is why we use a pre-collected dataset.

## Limitations

Popularity is a 2022 snapshot that favors recent songs; there's no release date to control for it. Audio features are Spotify's own model outputs and are no longer available for new tracks. Genre labels come from the scraper (1,000 tracks per genre), so genre base rates are partly artificial. Profit figures are illustrative assumptions. See notebook 03, Section 9 for more and for next steps.
