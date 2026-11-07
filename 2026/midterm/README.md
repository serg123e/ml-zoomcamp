# Corovans: will the player die in this wave?

ML Zoomcamp 2026 midterm project. The data is real telemetry from my own browser game.

**Play the game:** https://korovany.123automate.it/

## Problem

*Corovans* is a small arcade game where you play a bandit robbing caravans. Guards come in
waves and every wave is harder than the one before. Between waves you buy upgrade cards in a
shop. A run ends when the player dies.

At the start of each wave the model predicts **the probability that the player dies in that
wave**. The game can use this:

- **adaptive difficulty:** when the risk is high, drop a medkit or make the wave a bit weaker;
- **balance analysis:** find waves, cards and versions where players die more often than the
  model expects.

This is binary classification. Only ~11% of waves end in death, so models are compared by
ROC AUC.

## Data

The game uploads every session (one run, from start to death) as JSON with a list of events:
`wave_start`, `player_damaged`, `guard_killed`, `card_picked`, `player_died` and so on.

`prepare_data.py` turns 1163 sessions from 477 players (May–November 2026) into
[`data/waves.csv`](data/waves.csv):

- **one row = one wave a player started.** That gives 10964 rows;
- **features describe the state *before* the wave starts**, so nothing from the wave itself
  leaks in: wave number and size, HP, upgrade cards owned, gold, damage taken in the previous
  wave, the player's earlier sessions and best wave;
- **target:** `died` = 1 if `player_died` happens before the next `wave_start`;
- **anonymized:** player and session ids are hashed, player names are dropped.

HP is logged only when the player takes a hit, while healing (regeneration, medkits, cards) is
silent. `prepare_data.py` rebuilds HP between hits with the game's own formulas. That cuts the
error at the next logged hit from 6.5 to 2.8 HP on average.

The raw sessions are not in the repo. `data/waves.csv` is the processed dataset and is enough
to rerun everything.

## Approach

The full analysis is in [`notebook.ipynb`](notebook.ipynb).

- **EDA:** death rate by wave, HP, cards and game version. Low HP relative to max HP and heavy
  damage in the previous wave are the strongest single signals.
- **Version drift:** game balance changed between versions 1.1 and 1.8. For example, 1.7 changed
  how many guards come in each wave. Because of that, the test set is **time-based**: the newest
  versions 1.7 and 1.8 (sessions from 2026-10-14, 1560 waves, 23 players). These sessions came
  in after the features and the model had been chosen. All earlier sessions are used for
  training.
- **Validation:** 5-fold cross-validation **grouped by player**, so the same player is never in
  both train and validation.
- **Feature engineering** ([`features.py`](features.py)): expected damage per wave =
  damage per guard in the previous wave × guards in this wave. Its ratio to current HP
  (`expected_damage_to_hp`) is the most important feature of the final model.
- **Outliers:** numerical features are clipped at the 99th percentile of train for the linear
  model. Some players left the game open for hours or reached wave 80.
- **Baseline without ML:** a formula, `risk = damage_per_guard × guards^a / HP^b / (1 + best_wave)^x`,
  with exponents picked by grid search.
- **Models:** logistic regression, decision tree, random forest and XGBoost. Hyperparameters are
  tuned by grouped cross-validation.

## Results

| Model | CV AUC (mean ± sd over 5 folds) | Test AUC (v1.7–1.8), 95% CI |
|---|---|---|
| **XGBoost** | **0.839 ± 0.011** | **0.783 (0.67–0.82)** |
| Random forest | 0.834 ± 0.013 | 0.749 (0.64–0.79) |
| Logistic regression | 0.817 ± 0.016 | 0.566 (0.49–0.66) |
| Decision tree | 0.790 ± 0.013 | 0.729 (0.62–0.77) |
| Formula (no ML) | 0.792 ± 0.019 | 0.728 (0.56–0.80) |

- **Final model:** XGBoost with `max_depth=6, min_child_weight=20, n_estimators=300,
  learning_rate=0.03`.
- **XGBoost really beats the formula.** On the same folds and the same players it wins in all
  5 folds, by +0.039 to +0.065. A paired bootstrap over players (2000 resamples) gives a
  difference of **+0.048, 95% CI +0.035 to +0.061**. On the test it wins too: 0.783 vs 0.728,
  +0.055 with 95% CI +0.002 to +0.138. The test has only 23 players, so the size of that gain
  is uncertain.
- **The simple formula still comes close in CV.** Most of the signal is "expected damage vs HP
  left".
- **The test is harder than CV, for two reasons:**
  - version 1.7 has far fewer guards per wave, e.g. 11 instead of 31 on wave 15. Logistic
    regression adds raw counts such as `guards` linearly, so on 1.7 it breaks (0.57). The trees
    are much less affected;
  - two fans played 65% of the test waves, and on them XGBoost scores 0.84, as in CV. The other
    21 players, mostly newcomers, get 0.69. 10 of their 57 deaths happen on the very first guard
    with full HP, probably because the player walked away. Nothing in the telemetry predicts
    that.

The service flags a wave as `high_risk` when the probability is ≥ 0.3. The threshold was set on
the older versions. On the test it flags only 1.9% of waves: 27% of them end in death (the base
rate is 7%), but they hold only 7% of all deaths. The model trained without 1.7–1.8 predicts
5.4% risk on average there, while 7.1% of waves end in death. The saved `model.bin` is trained
on all sessions, 1.7–1.8 included.

### Side study: will a new player come back?

I also tried to predict whether a player plays a second game, using telemetry of the first game
([`prepare_retention.py`](prepare_retention.py), [`retention.ipynb`](retention.ipynb)).
There is no signal. Players who die on wave 3 come back as often as those who reach wave 11
(27% vs 30%). Models score AUC ≈ 0.5, the same as on shuffled labels. So the main task stays
death prediction.

I also tested the idea that players come back when the game felt like "I almost made it": they
fell below 25% HP several times and recovered, and the death was not sudden. HP after every hit
is logged, so this can be measured: the number of such recoveries, HP at the start of the fatal
wave, and the seconds spent below half HP before death.

- **First games (389 players):** no signal, each of these features gives AUC 0.47–0.53.
- **All games (1066):** I asked whether the player plays again after this game. Experience
  decides almost everything:

  | Games played so far | 1 | 2–3 | 4–10 | 11+ |
  |---|---|---|---|---|
  | Play again | 30% | 63% | 85% | 94% |

  Within the same experience group the "almost made it" features again give AUC 0.48–0.53, and
  every 95% CI (bootstrap over players) includes 0.5. So the effect, if any, is small (this
  sample would show AUC ≈ 0.56 or more). The key step is from the first game to the second, and
  the telemetry of the game itself does not explain it.

## Project structure

| File | What it does |
|---|---|
| `prepare_data.py` | raw session JSON → `data/waves.csv` (needs the raw telemetry, not included) |
| `features.py` | feature engineering shared by the notebook, `train.py` and `predict.py` |
| `notebook.ipynb` | EDA, version drift, model selection and tuning |
| `train.py` | trains the final XGBoost and saves it to `model.bin` |
| `predict.py` | FastAPI web service |
| `test_predict.py` | sends two example waves to the service |
| `Dockerfile`, `pyproject.toml`, `uv.lock` | environment and container |
| `modal_app.py` | deploys the service to the cloud (Modal) |
| `retention.ipynb`, `prepare_retention.py`, `data/first_games.csv` | side study on returning players |

## How to run

You need [uv](https://docs.astral.sh/uv/) 0.10+ and, for the container, Docker.

```bash
git clone https://github.com/serg123e/ml-zoomcamp.git
cd ml-zoomcamp/2026/midterm
uv sync                      # creates .venv with the locked dependencies (Python 3.11)
source .venv/bin/activate    # optional: then `python train.py` works without `uv run`
```

**Train** (about 30 s; prints the test AUC and writes `model.bin`):

```bash
uv run python train.py
```

**Serve locally:**

```bash
uv run uvicorn predict:app --host 0.0.0.0 --port 9696
uv run python test_predict.py          # in another terminal
```

**Docker:**

```bash
docker build -t corovans-death .
docker run -it --rm -p 9696:9696 corovans-death
uv run python test_predict.py          # or the curl below
```

**Notebooks:** `uv run jupyter notebook`. The full `notebook.ipynb` run takes 20–40 minutes
because of the hyperparameter grids.

## API

`POST /predict` takes the player's state at the start of a wave. Only `wave`, `guards` and
`hp_start` are required; fields left out count as 0. Cards and pickups are given as counts.

```bash
curl -X POST http://localhost:9696/predict -H 'Content-Type: application/json' -d '{
  "game_version": "1.7", "prior_sessions": 0, "prior_best_wave": 0,
  "wave": 8, "guards": 16, "hp_start": 30, "max_hp": 100,
  "prev_guards": 13, "prev_damage_taken": 80, "prev_duration_s": 45,
  "cards": {"damage": 2, "glassCannon": 1}
}'
```

```json
{"death_probability": 0.6104, "high_risk": true}
```

The interactive docs are at http://localhost:9696/docs, and `GET /health` is a liveness check.

## Cloud deployment

The service runs on [Modal](https://modal.com) (serverless, CPU):
**https://serg123e--corovans-death.us-east.modal.run**

```bash
uv run python test_predict.py https://serg123e--corovans-death.us-east.modal.run/predict
curl https://serg123e--corovans-death.us-east.modal.run/health
```

The interactive docs are at https://serg123e--corovans-death.us-east.modal.run/docs. When
nobody uses the service, Modal stops the container, so the first request after a pause waits
about 5 s for a cold start.

To deploy your own copy, use [`modal_app.py`](modal_app.py). It runs the same `predict.py`
and `model.bin` with the dependencies from `uv.lock`:

```bash
uvx modal setup                  # once: create a Modal account and log in
uvx modal deploy modal_app.py    # builds the image and prints your URL
```
