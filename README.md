<p align="center">
  <img src="figures/banner.png" alt="Can a demo sound like a hit?" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-interactive-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/data-74k%20songs-1DB954?logo=spotify&logoColor=white" alt="74k songs">
  <img src="https://img.shields.io/badge/IEOR%20142A-Fall%202026-003262" alt="IEOR 142A">
</p>

<p align="center">
  <b>We trained 6 models on 74,000 Spotify songs to answer one question:<br>
  can you tell a song will be a hit just from how it sounds?</b>
</p>

<p align="center">
  <a href="#-tldr">TL;DR</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-the-notebooks">Notebooks</a> ·
  <a href="#-run-it-yourself">Run it</a> ·
  <a href="#-how-we-did-it">How we did it</a> ·
  <a href="#-faq">FAQ</a>
</p>

---

## ⚡ TL;DR

> **Kind of, yes.** Our best model's top 10% picks are hits **4.8x more often than random**. But the sound of a song is the *smallest* piece of the puzzle. Genre matters more, and **who the artist is** matters most.

<p align="center">
  <img src="figures/readme_staircase.png" alt="Each layer of information improves prediction" width="85%">
</p>

Each bar adds one more thing the model gets to know. Sound alone gets you a little past random. Add genre and it gets good. Add the artist's track record and it gets *really* good.

---

## 🎯 The problem

Labels sign artists and spend thousands promoting each release, but most songs flop. If you could score a demo **before** spending money on it, you'd waste a lot less. That's our setup:

| | |
|---|---|
| **Input** | 14 audio features Spotify computes for every track (danceability, energy, loudness, tempo, ...) + genre |
| **Output** | Probability the track becomes a **hit** (Spotify popularity ≥ 60, roughly the top 12%) |
| **Twist** | The test set only has **artists the model has never seen**, just like a real demo from a new artist |

---

## 📊 Results

<table>
<tr>
<td width="50%"><img src="figures/03_pr_roc_curves.png" alt="PR and ROC curves"></td>
<td width="50%"><img src="figures/03_bootstrap_ci.png" alt="Bootstrap confidence intervals"></td>
</tr>
</table>

| Model | PR-AUC ↑ | Hits in our top 10% | Profit per 1,000 songs* |
|---|:---:|:---:|:---:|
| 🎲 Random guessing | 0.12 | 12% | (promote all: **-$4.0M**) |
| 🏷️ Genre only (baseline) | 0.49 | 57% | $2.12M |
| 📈 Logistic regression | 0.50 | 57% | $2.15M |
| 🌳 Decision tree | 0.47 | 50% | $1.68M |
| 🌲 Random forest | 0.57 | 57% | **$2.26M** |
| 🚀 **Gradient boosting** ⭐ | **0.57** | **58%** | **$2.26M** |
| 🧠 Neural net | **0.58** | **59%** | $2.25M |

<sub>*If promoting a song costs $10k and a hit brings in $50k. Test set: 14,876 songs by 3,446 artists the models never saw. ⭐ = our pick: tied for best, plus it gives honest probabilities and is easy to explain.</sub>

### 🔥 Five things we learned

**1. The sound of a hit is real, but quiet.** Hits tend to be **3 to 3.5 minutes long**, **loud but not maxed out**, **have vocals**, and avoid extreme energy. No single feature separates hits from flops, but together they add real signal on top of genre.

<p align="center"><img src="figures/03_partial_dependence.png" alt="Partial dependence" width="90%"></p>

**2. Fancy models win, but only a little.** Boosting, random forest and the neural net all tie at ~0.57. Logistic regression barely beats "just look at the genre." The extra signal in audio is *nonlinear* (sweet spots, not "more is better"), so linear models miss it.

**3. It's (mostly) about who you are.** Knowing an artist's other songs explains **61%** of a song's popularity. Genre explains 40%. The audio explains **7%**.

<p align="center"><img src="figures/01_what_explains_popularity.png" alt="What explains popularity" width="75%"></p>

**4. Plot twist on fairness.** We expected genre to be the thing that makes the model ignore niche music like jazz or classical. Nope. Real niche hits get flagged only ~0.6 to 0.7x as often as mainstream hits **with or without** genre. The penalty comes from the *sound* (instrumental, acoustic), and removing genre actually makes it **worse** for niche artists.

<p align="center"><img src="figures/03_fairness_recall.png" alt="Fairness recall" width="75%"></p>

**5. It works outside Spotify too.** The models never saw Billboard data, yet they rank **Billboard Hot 100** songs way above everything else (ROC-AUC ≈ 0.84).

<details>
<summary><b>😅 Bonus: when the model is right and the data is wrong</b></summary>
<br>
Some of the model's most confident "false alarms" are Lana Del Rey's <i>Born To Die</i>, <i>West Coast</i> and <i>Brooklyn Baby</i>. They're labeled flops because the dataset only has random compilation copies (popularity 0 to 6), not the real album versions. The model heard a hit. It was right.
</details>

---

## 📓 The notebooks

Read them in order. Each one opens with a short intro and ends with a link to the next.

| | Notebook | What's inside | 🎛 |
|:---:|---|---|:---:|
| 🧹 | [**00 · Data**](notebooks/00_data_sourcing_and_cleaning.ipynb) | Where the data comes from, why a third of it was duplicates, how we define a "hit", Billboard sanity check | |
| 🔍 | [**01 · EDA**](notebooks/01_eda.ipynb) | Do hits sound different? Genre effects, correlations, the artist effect | ✅ |
| 🤖 | [**02 · Models**](notebooks/02_modeling.ipynb) | How each of the 6 models works (in plain English), tuning, cross-validation | |
| 🏆 | [**03 · Results**](notebooks/03_evaluation_and_impact.ipynb) | Test scores, confidence intervals, $$$ decisions, what drives predictions, fairness, limitations | ✅ |
| 🎚️ | [**04 · Playground**](notebooks/04_hit_predictor_playground.ipynb) | **Design your own track with sliders** and see if it's a hit. Look up real songs. | ✅ |

🎛 = interactive widgets. GitHub shows a static preview; run the notebook (locally or in Colab) to play with them.

<p align="center"><img src="figures/01_genre_hit_rates.png" alt="Hit rate by genre" width="60%"></p>

---

## 🚀 Run it yourself

**Option A: Google Colab (no install).** Open any notebook above and click the **Open in Colab** badge at the top. The first cell grabs the repo for you.

**Option B: on your laptop.**

```bash
git clone https://github.com/ay19blendz/spotify-hit-predictor.git
cd spotify-hit-predictor
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                           # then open notebooks/
```

The data and trained models are already in the repo, so every notebook runs in **seconds**. Want to retrain everything from scratch? (about an hour)

```bash
python scripts/run_pipeline.py
```

---

## 🛠 How we did it

<details>
<summary><b>Data</b></summary>
<br>

| Source | What | Size |
|---|---|---|
| [Spotify Tracks Dataset](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset) (Kaggle) | Audio features + popularity, 114 genres | 114,000 rows |
| [Billboard Hot 100 archive](https://github.com/utdata/rwd-billboard-data) (UT Austin) | Every weekly chart since 1958 | 32,800 songs |

**Cleaning** removed ~35% of rows:
* Same song listed under several genres → kept once
* Same song released many times (single, album, "Summer Hits 2022" compilation...) → kept the most popular version, since the copies get fake ~0 popularity
* Broken audio analysis (tempo = 0) → dropped

Result: **74,377 songs · 17,469 artists · 113 genres · 12% hits**.

Why not use the Spotify API directly? Spotify [shut off audio features for new apps](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api) in Nov 2024.
</details>

<details>
<summary><b>Models</b></summary>
<br>

| Model | Course topic | Tuned |
|---|---|---|
| Genre baseline | (benchmark) | nothing: predicts each genre's hit rate |
| Logistic regression | Linear models + regularization | L1 vs L2, penalty strength C |
| Decision tree (CART) | Trees | max depth, min leaf size |
| Random forest | Bagging | features per split, min leaf size |
| Gradient boosting | Boosting | learning rate, tree size, L2 penalty, early stopping |
| Neural net (MLP) | Neural networks | layers, weight penalty, early stopping |
</details>

<details>
<summary><b>Evaluation choices (and why)</b></summary>
<br>

| Choice | Why |
|---|---|
| **Split by artist**, not by song | Otherwise the model "recognizes" Drake in the test set instead of judging the song |
| **PR-AUC**, not accuracy | Only 12% are hits, so "always say no" is 88% accurate and useless |
| **5-fold grouped cross-validation** for tuning | The test set stays untouched until the very end |
| **Thresholds from a profit model** | Missing a hit ($40k) hurts 4x more than a wasted campaign ($10k) |
| **Bootstrap over artists** for confidence intervals | Songs by the same artist aren't independent |
| **Subgroup audit** (niche genres, instrumental, explicit, collabs) | Our proposal asked whether the model is unfair to niche music |
</details>

<details>
<summary><b>Repo layout</b></summary>

```
spotify-hit-predictor/
├── notebooks/          ← start here (00 to 04)
├── src/hitpredict/     ← shared code the notebooks import
│   ├── data.py           cleaning, Billboard matching, splits
│   ├── features.py       preprocessing + artist history features
│   ├── models.py         the 6 models + tuning
│   ├── evaluate.py       metrics, bootstrap, profit, fairness
│   └── plots.py          chart style
├── data/               ← raw, external (Billboard), processed
├── models/             ← trained models (so you don't have to retrain)
├── results/            ← every table as CSV/JSON
├── figures/            ← every chart as PNG
└── scripts/            ← run_pipeline.py retrains everything
```
</details>

---

## ❓ FAQ

<details>
<summary><b>What counts as a "hit"?</b></summary>
<br>Spotify popularity ≥ 60 (0 to 100 scale, based on how many plays a song gets, weighted toward recent plays). That's about the top 12% of songs. We checked it against Billboard: songs that charted on the Hot 100 are ~6.7x more likely to be "hits" by our definition.
</details>

<details>
<summary><b>Could a label actually use this?</b></summary>
<br>As a <i>first filter</i>, yes. Under our cost assumptions it turns a money-losing "promote everything" strategy into a profitable one. As the <i>only</i> filter, no: most of what makes a hit (marketing, timing, virality, the artist's fan base) isn't in the audio.
</details>

<details>
<summary><b>Isn't this going to make all music sound the same?</b></summary>
<br>That's a real risk, and we discuss it in notebook 03. If everyone optimizes toward the model, music drifts toward today's mainstream sound, and niche genres get pushed down further (a feedback loop). We suggest ranking songs <i>within</i> their genre instead.
</details>

<details>
<summary><b>What's next?</b></summary>
<br>Compute our own audio features from raw audio (so it works on brand-new demos), add release dates and social buzz, and try genre-aware ranking to fix the niche-music gap.
</details>

---

## 👥 Team

<table align="center">
<tr>
<td align="center"><b>Ali</b></td>
<td align="center"><b>Ginny Li</b></td>
<td align="center"><b>Grace Kim</b></td>
<td align="center"><b>Kate Higginbotham</b></td>
<td align="center"><b>Molly Gin</b></td>
</tr>
</table>

<sub>Built for IEOR 142A (Machine Learning and Data Analytics), UC Berkeley, Fall 2026. Code, notebooks and write-up drafted with AI assistance (Claude), as permitted for this project. Data: Spotify Tracks Dataset (BSD license), Billboard Hot 100 archive by UT Austin.</sub>
