<img src="figures/banner.png" alt="Can a demo sound like a hit?" width="100%">

# Predicting Spotify Hits from Audio Features

IEOR 142A final project, UC Berkeley, Fall 2026
Ali, Ginny Li, Grace Kim, Kate Higginbotham, Molly Gin

Labels spend a lot of money promoting new releases, and most of them flop. We wanted to see if you could tell a song is going to be a hit just from how it sounds, before anyone has heard it. We used about 74,000 songs from Spotify, defined a "hit" as popularity 60 or higher (roughly the top 12%), and compared six classification models. To make it realistic, the test set only contains artists the models never saw during training, so it's like scoring a demo from a new artist.

## Results

Short answer: sort of. The best models' top 10% of picks are hits about 4.8x more often than picking at random. But the sound of a song turned out to be the smallest part of the story. Genre matters more, and the artist matters most.

<img src="figures/readme_staircase.png" alt="Test PR-AUC as we give the model more information" width="80%">

Each bar gives the model one more kind of information. Sound alone gets a little past random, genre gets you most of the way, and knowing the artist's past songs helps the most.

Test set results (14,876 songs by 3,446 unseen artists):

| Model | PR-AUC | Precision in top 10% | Profit per 1,000 songs* |
|---|:---:|:---:|:---:|
| Random guessing | 0.12 | 12% | |
| Genre only (baseline) | 0.49 | 57% | $2.12M |
| Logistic regression | 0.50 | 57% | $2.15M |
| Decision tree | 0.47 | 50% | $1.68M |
| Random forest | 0.57 | 57% | $2.26M |
| Gradient boosting | 0.57 | 58% | $2.26M |
| Neural net (MLP) | 0.58 | 59% | $2.25M |

\*Assuming promoting a song costs $10k and a hit brings in $50k. Promoting every song would lose about $4.0M per 1,000.

Random forest, gradient boosting and the neural net are statistically tied (bootstrap confidence intervals in notebook 03). We went with gradient boosting since its probabilities are better calibrated and it's easier to interpret.

<img src="figures/03_pr_roc_curves.png" alt="Precision-recall and ROC curves" width="100%">

### Main findings

**Hits do have a sound, but it's a weak signal.** Hits tend to be 3 to 3.5 minutes long, loud but not maxed out, have vocals, and avoid extreme energy. No single feature separates hits from non-hits, but combined they add real information on top of genre. The effects are nonlinear (sweet spots rather than "more is better"), which is why the tree ensembles and neural net beat logistic regression.

<img src="figures/03_partial_dependence.png" alt="Partial dependence plots" width="90%">

**The artist matters way more than the audio.** An artist's other songs explain about 61% of the variation in a song's popularity. Genre explains about 40% and the audio features about 7%. When we gave the model the artist's track record, PR-AUC went from 0.57 to 0.69.

<img src="figures/01_what_explains_popularity.png" alt="What explains popularity" width="70%">

**The fairness result surprised us.** In the proposal we guessed that using genre as a feature would make the model unfair to niche music like jazz or classical. Real hits in those genres do get flagged less often (about 0.6 to 0.7x the rate of mainstream hits), but that gap is the same when we remove genre. It comes from the sound itself (instrumental, acoustic). Taking genre out actually made things worse for niche songs, since the model could no longer compare a jazz track to other jazz tracks.

<img src="figures/03_fairness_recall.png" alt="Recall by subgroup" width="70%">

**It holds up outside Spotify.** The models never saw Billboard data, but they still rank songs that made the Billboard Hot 100 well above everything else (ROC-AUC around 0.84).

**Some errors are actually label errors.** A few of the model's most confident "false alarms" are Lana Del Rey songs like *Born To Die* and *West Coast*. The dataset only has copies of them from random compilation albums with popularity near 0, not the original album versions. The model was right; the label wasn't.

## Notebooks

Go through them in order:

1. [`00_data_sourcing_and_cleaning`](notebooks/00_data_sourcing_and_cleaning.ipynb): data sources, cleaning (about a third of the raw rows were duplicates), how we defined a hit, and a check against Billboard.
2. [`01_eda`](notebooks/01_eda.ipynb): how hits differ from non-hits, genre effects, correlations, and the artist effect.
3. [`02_modeling`](notebooks/02_modeling.ipynb): the train/test split, how each model works, and hyperparameter tuning with cross-validation.
4. [`03_evaluation_and_impact`](notebooks/03_evaluation_and_impact.ipynb): test results, confidence intervals, the profit analysis, feature importance, the fairness audit, and limitations.
5. [`04_hit_predictor_playground`](notebooks/04_hit_predictor_playground.ipynb): move sliders to design a track and see its predicted hit probability, or look up real songs.

Notebooks 01, 03 and 04 have interactive widgets. GitHub only shows a static preview, so run them in Jupyter or Colab to use the sliders.

## Running it

```bash
git clone https://github.com/ay19blendz/spotify-hit-predictor.git
cd spotify-hit-predictor
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

The cleaned data and trained models are already in the repo, so the notebooks run in a few seconds. To redo everything from scratch (cleaning plus all the hyperparameter searches, about an hour):

```bash
python scripts/run_pipeline.py
```

You can also open any notebook in Colab with the button at the top of it. The first cell clones the repo for you.

## Methods

**Data.** The [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) on Kaggle (114,000 tracks across 114 genres, collected from the Spotify API) and the [Billboard Hot 100 archive](https://github.com/utdata/rwd-billboard-data) from UT Austin (every weekly chart since 1958). We used a pre-collected dataset because Spotify [stopped giving out audio features to new API apps](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api) in November 2024.

**Cleaning.** Many songs show up more than once, either under several genres or as re-releases (single, album, compilations). The re-release copies usually have popularity near 0, which would make identical audio look like both a hit and a flop. We kept one row per song, using the most popular version, and dropped rows where Spotify's audio analysis failed. That left 74,377 songs by 17,469 artists.

**Models.** A genre-only baseline, logistic regression (L1/L2), a CART decision tree, a random forest, gradient boosting (scikit-learn's `HistGradientBoostingClassifier`), and a neural net (MLP).

**Evaluation.**
- We split train and test by artist so the model can't just recognize artists it has already seen.
- We tuned hyperparameters with 5-fold cross-validation, also grouped by artist, and didn't touch the test set until the end.
- We used PR-AUC instead of accuracy because only 12% of songs are hits. A model that always says "not a hit" would be 88% accurate.
- We picked each model's decision threshold by maximizing profit on out-of-fold predictions, since missing a hit costs more than a wasted campaign.
- Confidence intervals come from bootstrapping over artists.
- We checked performance separately for niche genres, instrumental tracks, explicit tracks and collaborations.

## Limitations

- Popularity is a snapshot from 2022 and favors recent songs. There's no release date in the data, so we can't adjust for that.
- The audio features come from Spotify's own models and aren't available for new tracks anymore, so this can't be applied directly to a brand-new demo.
- Genre labels come from how the dataset was scraped (1,000 songs per genre), so genre hit rates are partly artificial.
- The dollar amounts in the profit analysis are our own assumptions.

## Repo layout

```
notebooks/         analysis notebooks 00 to 04
src/hitpredict/    shared code (data cleaning, features, models, evaluation, plots)
data/              raw Spotify data, Billboard data, cleaned dataset
models/            trained models
results/           tables as CSV/JSON
figures/           all charts as PNG
scripts/           run_pipeline.py retrains everything
```

We used Claude to help write code and documentation for this project, which was allowed for this assignment.
