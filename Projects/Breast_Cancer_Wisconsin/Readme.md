# 🩺 Breast_Cancer_Wisconsin

> **ModelArena** — a reproducible regression benchmark for breast cancer diagnosis, pairing a minimal preprocessing step with the ModelArena AutoML harness.

A two‑stage pipeline that (1) strips missing‑value rows from the raw Wisconsin breast‑cancer data, then (2) feeds the cleaned CSV to **ModelArena** (`ML_v6.py`), which sweeps every enabled model family through its variants and writes reproducible artifacts into `Results/`.

> **⚠️ Scope note — read this first.** The benchmark deliberately uses only two of the nine Wisconsin features. `Mitoses` and `Clump Thickness` are two of the weaker individual predictors. Adding the other seven (`Uniformity of Cell Size`, `Uniformity of Cell Shape`, `Marginal Adhesion`, `Single Epithelial Cell Size`, `Bare Nuclei`, `Bland Chromatin`, `Normal Nucleoli`) would likely lift every family's R² into the 0.85–0.95 range. This project's scope is intentionally narrow — the goal is to test algorithmic differences, not to maximize accuracy. See [Purpose](#purpose) and [Known Limitations](#notes--known-limitations) for details.

> **Note:** this README covers **this project's two stages** — the preprocessing script and how to read the results it feeds into ModelArena. **ModelArena itself (`ML_v6.py`) is documented separately** in its own README — registry, variant system, ensemble system, `config.yaml` reference, adding models, and code walkthrough all live there. This document only touches `ML_v6.py` where this project's pipeline directly interacts with it.

---

## Table of Contents

1. [Purpose](#purpose)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Preprocessing Walkthrough](#preprocessing-walkthrough)
5. [How to Interpret the Results and Scoring](#how-to-interpret-the-results-and-scoring)
6. [Quick Start](#quick-start)
7. [Troubleshooting](#troubleshooting)
8. [Notes & Known Limitations](#notes--known-limitations)

---

## Purpose

The Wisconsin breast cancer datasets are **binary classification** problems — distinguish benign (Class `2`) from malignant (Class `4`) using cell‑nuclei measurements. This project treats that classification as a **regression target** and benchmarks how well a range of regression algorithms can predict the class label from a deliberately tiny feature set: only **`Mitoses`** and **`Clump Thickness`** — two of the nine available measurements.

That restriction is the point. Full‑feature classifiers routinely achieve >97% accuracy on this data. The interesting question this benchmark asks is different: **how much signal is in the two weakest features alone, and how does the choice of algorithm change that?** The `Class` column is used as a continuous target — models predict a value near 2 (benign) or 4 (malignant) — and the benchmark measures how much of the class variance each model can capture from `Mitoses` and `Clump Thickness` alone.

The pipeline was run in **three deliberately staged rounds**, each enabling a different slice of ModelArena's model registry:

| Round | Version | Families enabled | What it tests |
|---|---|---|---|
| 1 | `_0` | `knn`, `linear` | The two‑family baseline — neighbor‑based (nonlinear) vs. a straight line (linear). |
| 2 | `_1` | `rf`, `ridge`, `svr` | The classic middle ground — tree ensembles, regularized linear, kernel SVM. |
| 3 | `_2` | `ada`, `dt`, `gbr`, `histgb`, `xgb` | The boosting / decision‑tree families — the heavy hitters of tabular regression. |

**Scope of this project's benchmark:** the other ~20 single‑model families and both ensembles in ModelArena's registry were left **off** for all three rounds. To enable more families, see ModelArena's README (the `models:` toggles in `config.yaml`).

**These selections are a testbed, not a thesis.** The two features, three rounds, and ten families here are a **starting configuration** chosen to keep the first pass fast and legible — not a claim that these are the right features or the right models. Feel free to point `numeric_cols` at a different subset of the nine measurements, swap `target_col` to a different column, enable entirely different families, or add categoricals once you have engineered them. The staging is just a way to get a readable first result. **If it happens to surface a clear winner — as it does here, see [How to Interpret the Results](#how-to-interpret-the-results-and-scoring) — that's a bonus, not the goal.** Play around. The harness does not care what you point it at.

The intended use case is **model exploration and shortlisting** — find which algorithm family captures the most class signal from a chosen feature set before committing to a deeper, hand‑tuned study on the full feature set.

---

## Features

**Preprocessing (`Preprocessing/preprocessing.py`)**
- **Delimiter sniffing** — `sep=None` with the Python engine, so the script handles CSV, TSV, and files with inconsistent whitespace between fields.
- **Whitespace normalization** — strips leading/trailing spaces from every string column so `"? "` and `" ?"` collapse to `"?"` before matching.
- **Missing‑value normalization** — replaces `"?"` with `pd.NA`, matching the sentinel used by the original Wisconsin `.data` files.
- **Row‑level drop** — drops **any** row containing a missing value (including rows whose only missing entry is in a column that will not be used for modeling), and reports the before/after counts.
- **Whitespace‑clean headers** — `df.columns.str.strip()` handles the leading spaces in the raw header row (e.g. `" Uniformity of Cell Shape"` → `"Uniformity of Cell Shape"`).

**Benchmarking (`Prediction/ML_v6.py`, documented elsewhere)**
- ModelArena — see its own README for the registry (30+ families, 2 ensembles), the variant system (6 variants per family), the GridSearch wrapper, graceful failure handling, lockstep versioning, and `config.yaml` reference.
- **What this project used:** three staged runs of 2–5 families each — `knn`+`linear` (round 1), `rf`+`ridge`+`svr` (round 2), `ada`+`dt`+`gbr`+`histgb`+`xgb` (round 3). Each round writes its own three lockstep output files (`simple_results_N.csv`, `verbose_results_N.csv`, `metadata_N.yaml`) — see [Lockstep versioning](#lockstep-versioning--why-the-three-files-always-match).
- **Feature configuration:** `numeric_cols = ['Mitoses', 'Clump Thickness']`, `categorical_cols = []`. Only numeric variants (1, 3, 5) run — the categorical variants (2, 4, 6) are automatically skipped because `categorical_cols` is empty.

---

## Project Structure

```
Breast_Cancer_Wisconsin/
├── README.md
├── Data/                                    # original Wisconsin datasets (unmodified)
│   ├── Index
│   ├── breast-cancer-wisconsin.data
│   ├── breast-cancer-wisconsin.names
│   ├── unformatted-data
│   ├── wdbc.data
│   ├── wdbc.names
│   ├── with headers.data
│   ├── wpbc.data
│   └── wpbc.names
├── Preprocessing/
│   ├── df.csv                               # working copy fed to preprocessing.py
│   └── preprocessing.py                     # strips "?" rows → df_cleaned.csv
└── Prediction/
    ├── Data.csv                             # cleaned input for ML_v6.py
    ├── ML_v6.py                             # ModelArena harness (documented separately)
    ├── config.yaml                          # this project's run settings
    ├── log.txt                              # auto-created, append-only run log
    └── Results/                             # auto-created output directory
        ├── metadata.yaml                    # round 1: knn + linear
        ├── metadata_1.yaml                  # round 2: rf + ridge + svr
        ├── metadata_2.yaml                  # round 3: ada + dt + gbr + histgb + xgb
        ├── simple_results.csv               # round 1 summary
        ├── simple_results_1.csv             # round 2 summary
        ├── simple_results_2.csv             # round 3 summary
        ├── verbose_results.csv              # round 1 per‑sample predictions
        ├── verbose_results_1.csv            # round 2 per‑sample predictions
        └── verbose_results_2.csv            # round 3 per‑sample predictions
```

**Data flow:**

```
Data/breast-cancer-wisconsin.data  (raw, "?" sentinels)
           │
           ▼  (copied to Preprocessing/df.csv)
Preprocessing/preprocessing.py
           │
           ▼  writes Preprocessing/df_cleaned.csv
           │  (copied to Prediction/Data.csv)
           ▼
Prediction/ML_v6.py  ──►  Prediction/Results/{simple,verbose}_results*.csv + metadata*.yaml
```

> **Note on `log.txt`:** the log file is written **relative to the current working directory**, not into `Results/`. This is the one output not placed in the subdirectory — see [Known Limitations](#notes--known-limitations).

---

## Preprocessing Walkthrough

`Preprocessing/preprocessing.py` is a deliberately minimal script: two path constants at the top, one `clean()` function, done. It exists because the raw Wisconsin `.data` files use `"?"` as a missing‑value sentinel — and pandas, by default, reads `"?"` as a **string**, not as NaN, silently corrupting every numeric column it appears in.

### Configuration

```python
INPUT_PATH  = "df.csv"           # <-- put your input file path here
OUTPUT_PATH = "df_cleaned.csv"
```

**Only these two lines need editing** to repoint the preprocessing at a different dataset. The working copy of the raw Wisconsin data lives at `Preprocessing/df.csv`; the output `df_cleaned.csv` is what gets copied into `Prediction/Data.csv` for `ML_v6.py` to consume.

### Step 1 — Read with delimiter sniffing

```python
df = pd.read_csv(input_path, sep=None, engine="python")
```

`sep=None` with the Python engine tells pandas to **guess the delimiter** from the first few rows — CSV, TSV, and files with inconsistent whitespace separators all work. If sniffing fails, the script falls back to a comma‑separated read.

### Step 2 — Strip whitespace from string columns

The raw `.data` files have inconsistent spacing around values and headers — the header `Uniformity of Cell Shape` in `df.csv` has a leading space, and some values may too. The script normalizes this:

```python
obj_cols = df.select_dtypes(include=["object"]).columns
df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())
```

After this step, `"? "` and `" ?"` both become `"?"`, so the next step catches them all.

### Step 3 — Normalize the missing‑value sentinel

```python
df = df.replace("?", pd.NA)
df.columns = df.columns.str.strip()
```

`"?"` → `pd.NA`. This is the step that makes the missing values visible to pandas' dropna. Without it, `dropna()` would leave every `"?"` row in place and downstream numeric conversion (`StandardScaler`, `KNeighborsRegressor`, etc.) would blow up.

Header stripping (`df.columns.str.strip()`) also happens here — so `" Class                  "` becomes `"Class"` and can be referenced by name in `config.yaml`.

### Step 4 — Drop any row containing a missing value

```python
before = len(df)
df_cleaned = df.dropna(how="any").reset_index(drop=True)
after = len(df_cleaned)
print(f"Dropped {before - after} rows with missing values "
      f"({before} -> {after}).")
```

`how="any"` means **a row is dropped if any column is missing**. This is the most conservative possible policy: a row that has `?` only in a column you will not model on (e.g. `Bare Nuclei`, which is not in this project's `numeric_cols`) still gets dropped.

**Consequence for this project:** `Bare Nuclei` has the most `"?"` sentinels in the Wisconsin data. Dropping rows with `?` in Bare Nuclei removes rows that would otherwise be usable for a benchmark that only uses `Mitoses` and `Clump Thickness`. If you want to keep those rows, change `dropna(how="any")` to `dropna(subset=['Mitoses', 'Clump Thickness', 'Class'])` so only rows missing the *modeled* columns are dropped.

### Step 5 — Save and report

The cleaned frame is written to `OUTPUT_PATH` (`df_cleaned.csv`), and a single line reports the row count delta (`before -> after`). That line is the only visual signal you get — check it, because losing 20%+ of the data to a `dropna` policy you did not intend is easy to miss.

To prepare the input for `ML_v6.py`, copy `Preprocessing/df_cleaned.csv` into `Prediction/Data.csv`. The `file_path: Data.csv` value in every `metadata*.yaml` reflects this — the model pipeline reads from `Prediction/Data.csv`, not from `Preprocessing/`.

---

## How to Interpret the Results and Scoring

Three rounds were run, each producing its own three lockstep files in `Prediction/Results/`. The `metadata_N.yaml` files tell you **which models were enabled in which round** — this is how you map a `simple_results_N.csv` back to what was actually tested.

| Round | Metadata | Results | Families enabled |
|---|---|---|---|
| 1 | `metadata.yaml` | `simple_results.csv` | `knn`, `linear` |
| 2 | `metadata_1.yaml` | `simple_results_1.csv` | `rf`, `ridge`, `svr` |
| 3 | `metadata_2.yaml` | `simple_results_2.csv` | `ada`, `dt`, `gbr`, `histgb`, `xgb` |

Every metadata file also records what every results file needs to be interpreted: `target_col: Class`, `numeric_cols: [Mitoses, Clump Thickness]`, `categorical_cols: []`, `file_path: Data.csv`, and the run settings (`test_size: 0.15`, `random_state: 22`, `cv_folds: 5`, `scoring: r2`). **The three rounds use identical feature and split settings** — the only thing that varies is `models_enabled` — so the results are directly comparable across rounds.

### What R² actually means here (in plain language)

This project predicts the `Class` column (values **2 = benign** and **4 = malignant**) as if it were a **continuous number**, so all the standard R² intuition applies.

`R²` (the coefficient of determination) is a number from `−∞` to `1.0`:

- **`R² = 1.0`** — the model predicts every patient's class **perfectly**. Every benign patient gets `2.0`, every malignant patient gets `4.0`.
- **`R² = 0.0`** — the model is **no better than always predicting the average class**. Since the Class column is roughly 65% benign (`2`) and 35% malignant (`4`), the average is around 2.7 — always predicting 2.7 is the baseline.
- **`R² < 0.0`** — **worse than always guessing the mean**. A negative R² on this data means the model is systematically wrong — usually overfitting a tiny feature set or producing nonsense predictions.
- **`R² = 0.68`** — the model accounts for **68 % of the variance in the Class column**. Concretely: take two patients whose true classes differ (`2` vs `4`). The model's *predictions* for those two patients differ in a way that tracks the true difference **68 % of the time**. The remaining **32 %** is variation the model cannot see from `Mitoses` and `Clump Thickness` alone — the other seven Wisconsin measurements (cell size uniformity, shape uniformity, marginal adhesion, epithelial size, bare nuclei, bland chromatin, normal nucleoli) plus whatever irreducible noise is in the labels.

**In practical terms:** an `R² ≈ 0.68` on a **binary** target means the model's predictions **cluster closer to the correct label than to the mean**. If a model's predictions fall near 2.0 for benign patients and near 4.0 for malignant ones, but are occasionally off by 0.5–1.0 (e.g. predicting 2.4 for a malignant patient), R² will land in the 0.6–0.7 range. It does **not** mean 68 % classification accuracy — accuracy and R² measure different things, and the relationship depends on the class balance.

**Why 0.68 is a respectable number for this benchmark:**

1. **Only two features are used.** The full Wisconsin dataset has nine. `Mitoses` and `Clump Thickness` are two of the *weaker* predictors individually (mitoses in particular is often near‑constant). Getting 68 % of the class variance from just those two columns is a real signal.
2. **The target is binary, so the ceiling is below 1.0.** Even a perfect classifier would not achieve R² = 1.0 because the model is outputting continuous values — a perfect tree can only push predictions *close* to 2.0 or 4.0, not exactly there. Empirically, the best two‑feature models on this data land in the 0.65–0.75 range.
3. **The ranking is what matters, not the absolute number.** Rounds 1–3 answer: *which family captures the most class signal from these two features?* The winner is clear from the tables below.

### Round 1 — `knn` + `linear` baseline (`simple_results.csv`)

| # | Model | R² |
|---|---|---|
| 1 | `KNN 1: Simple KNN (x)` | **0.5609** |
| 2 | `KNN 3: KNN + GridSearchCV (x)` | **0.6034** |
| 3 | `KNN 5: KNN + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6225** |
| 4 | `Linear 1: Simple LinearRegression (x)` | **0.5756** |

**What this tells us:**

- **Linear sits at 0.5756** — the ceiling of a linear hypothesis on these two features. Not bad, actually: `Clump Thickness` and `Mitoses` have a genuine linear relationship with class.
- **KNN barely beats Linear** at the default (`knn=5`) setting (`0.5609` vs `0.5756`) — worse, in fact. With only two features, a neighborhood of 5 averages together too many points from different classes.
- **GridSearch (KNN 3) rescues KNN** — 0.5609 → 0.6034. The search found a better neighborhood size / distance metric.
- **Polynomial features (KNN 5) help KNN further** — 0.6034 → 0.6225. Adding squared/cubed terms gives KNN a curved decision boundary, which fits the binary target better than a linear one.
- **`Linear` has only one variant in the table** — `LinearRegression` has `no_gridsearch: True` in ModelArena's registry, so variants 3, 4, 5, 6 are never iterated for it. That is expected.

### Round 2 — `rf` + `ridge` + `svr` middle ground (`simple_results_1.csv`)

| # | Model | R² |
|---|---|---|
| 1 | `Ridge 1: Simple Ridge (x)` | **0.5753** |
| 2 | `Ridge 3: Ridge + GridSearchCV (x)` | **0.5753** |
| 3 | `Ridge 5: Ridge + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6258** |
| 4 | `RF 1: Simple RandomForest (x)` | **0.6751** |
| 5 | `RF 3: RandomForest + GridSearchCV (x)` | **0.6564** |
| 6 | `RF 5: RandomForest + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6773** |
| 7 | `SVR 1: Simple SVR (x)` | **0.5709** |
| 8 | `SVR 3: SVR + GridSearchCV (x)` | **0.5938** |
| 9 | `SVR 5: SVR + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6002** |

**What this tells us:**

- **Ridge tracks Linear almost exactly.** `Ridge 1` (0.5753) ≈ `Linear 1` (0.5756) — as expected when regularization strength is near zero. Ridge's GridSearch doesn't help (`0.5753` → `0.5753`) because the optimal alpha on two features is essentially 0. **Ridge 5 jumps to 0.6258** — polynomial features give the *linear* model a curved boundary and pick up the interaction between `Mitoses` and `Clump Thickness`. Same pattern as KNN 5.
- **RandomForest dominates the round.** `RF 1` (0.6751) crushes the linear models — tree‑based splits capture the nonlinear relationship between `Clump Thickness` and class directly.
- **GridSearch (RF 3) hurts slightly** — 0.6751 → 0.6564. This is a sign that the default tree configuration was already well‑matched to the two‑feature problem, and GridSearch overfit the CV folds to a slightly worse test config.
- **RF 5 (poly + gridsearch) is the round's best** — 0.6773 — but only barely over RF 1 (0.6751). The tree was already flexible; the polynomial features added little.
- **SVR underperforms** — 0.5709 → 0.6002 across variants. Kernel methods are strongest on richer feature sets; with only two features and a binary target, the RBF kernel can't add much over a linear decision surface.

### Round 3 — boosting + decision tree families (`simple_results_2.csv`)

| # | Model | R² |
|---|---|---|
| 1 | `GBR 1: Simple GradientBoosting (x)` | **0.6621** |
| 2 | `GBR 3: GradientBoosting + GridSearchCV (x)` | **0.6657** |
| 3 | `GBR 5: GradientBoosting + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6809** |
| 4 | `DT 1: Simple DecisionTree (x)` | **0.6164** |
| 5 | `DT 3: DecisionTree + GridSearchCV (x)` | **0.6682** |
| 6 | `DT 5: DecisionTree + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6828** |
| 7 | `XGB 1: Simple XGBoost (x)` | **0.6648** |
| 8 | `XGB 3: XGBoost + GridSearchCV (x)` | **0.6582** |
| 9 | `XGB 5: XGBoost + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6745** |
| 10 | `ADA 1: Simple AdaBoost (x)` | **0.6491** |
| 11 | `ADA 3: AdaBoost + GridSearchCV (x)` | **0.6491** |
| 12 | `ADA 5: AdaBoost + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6062** |
| 13 | `HistGB 1: Simple HistGradientBoosting (x)` | **0.6302** |
| 14 | `HistGB 3: HistGradientBoosting + GridSearchCV (x)` | **0.6380** |
| 15 | `HistGB 5: HistGradientBoosting + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.6680** |

**What this tells us:**

- **`DT 5` is the best overall model of the entire benchmark** — 0.6828. A *single* decision tree, wrapped in polynomial features and GridSearch, edges out RandomForest (0.6773) and GradientBoosting (0.6809).
- **`DT 3` (0.6682) beats `DT 1` (0.6164) by 5 R² points** — GridSearch found meaningfully better tree hyperparameters (`max_depth`, `min_samples_split`, `min_samples_leaf`). This is the largest GridSearch lift in the whole benchmark.
- **GridSearch helps boosting too** — `GBR 0.6621 → 0.6657`, `HistGB 0.6302 → 0.6380` — modest but consistent gains.
- **Polynomial features help almost every tree‑based model** — `DT 0.6682 → 0.6828`, `GBR 0.6657 → 0.6809`, `HistGB 0.6380 → 0.6680`, `XGB 0.6582 → 0.6745`. Squared and cubed terms of `Mitoses` and `Clump Thickness` give tree splits more useful thresholds to consider.
- **XGB 3 (GridSearch) is worse than XGB 1 (simple)** — 0.6582 vs 0.6648. Same pattern as RF 3 in round 2: on a 2‑feature, binary‑target problem, the default XGBoost config is already close to optimal and the grid search overfits the CV folds.
- **AdaBoost 5 is the outlier — the only polynomial variant that *hurt*.** `ADA 1 = 0.6491 → ADA 5 = 0.6062`. AdaBoost's reweighting scheme interacts poorly with the correlated polynomial features.
- **HistGradientBoosting 1 and 3 are the weakest boosting models** — 0.6302 and 0.6380. HistGB's histogram binning is designed for large datasets; with only ~680 rows it can't distinguish fine thresholds as well as exact‑split GBR or DT. The polynomial variant (HistGB 5, 0.6680) recovers most of the gap.

### Overall leaderboard (all rounds, top 5)

| Rank | Model | R² | Round |
|---|---|---|---|
| 🥇 | `DT 5: DecisionTree + Poly + GridSearch` | **0.6828** | 3 |
| 🥈 | `GBR 5: GradientBoosting + Poly + GridSearch` | **0.6809** | 3 |
| 🥉 | `RF 5: RandomForest + Poly + GridSearch` | **0.6773** | 2 |
| 4 | `RF 1: Simple RandomForest` | **0.6751** | 2 |
| 5 | `XGB 5: XGBoost + Poly + GridSearch` | **0.6745** | 3 |

**Headline finding:** all five top models use **tree‑based algorithms**, and four of them use **polynomial feature engineering**. Linear/kernel models (Linear, Ridge, SVR) top out around 0.625, confirming that the class↔feature relationship is genuinely nonlinear. The full leaderboard, if you merge all three `simple_results*.csv` files, spans roughly **0.56–0.68 R²** — a 12‑point spread that says *the choice of algorithm matters a lot on this small feature set*.

> **Reminder:** this headline is a property of *this* two‑feature, three‑round configuration — not a universal ranking. Run the same harness on a different feature subset, a different target, or the full nine‑feature dataset, and the ranking will reshuffle. The harness is built to be pointed at whatever you want to test.

### Reading `simple_results_N.csv` — three columns

| Column | Meaning |
|---|---|
| `Index` | 1‑based row number |
| `Model` | `"<family display> <variant #>: <variant description>"` — e.g. `KNN 3: KNN + GridSearchCV (x)` |
| `R2_Score` | Test‑set score under the configured `scoring` metric (default `r2`), or empty if the variant failed |

**Why only variants 1, 3, 5 appear in these tables?** Because `categorical_cols: []` — the categorical variants (2, 4, 6) are skipped with `Skipping … because categorical_cols is empty`. The three variants that do appear are the numeric ones: simple (1), GridSearch (3), and polynomial + GridSearch (5). Any family with `no_gridsearch: True` (only `linear`) skips variants 3 and 5 too, which is why `Linear` appears exactly once.

### Reading `verbose_results_N.csv`

One row per test sample for each successful variant. **Failed variants contribute a single row** with `Prediction = Actual = None`.

| Column | Meaning |
|---|---|
| `Model`, `Score` | As above |
| `Features` | Human‑readable feature list used by that variant |
| `Best_Params` | Stringified `best_params_` if the variant ran GridSearch, else empty |
| `CV_Score` | Mean cross‑validation score (either `grid_search.best_score_` or mean of `cross_val_score`) |
| `Prediction`, `Actual` | The model's prediction and the ground truth for one test point |

**Uses:**

- **Residual analysis.** Group by `Model` and compute `Prediction - Actual`. On a binary target, look for patterns: does the model predict *near 2* for some malignant patients (false negatives — dangerous for clinical use) or *near 4* for some benign patients (false positives — unnecessary follow‑ups)? Which family errs in which direction?
- **Threshold analysis.** Even though the benchmark is regression, you can threshold predictions at `3.0` (the midpoint between 2 and 4) to recover a classifier and compute accuracy on the test set. The `Best_Params` column tells you which config produced the predictions.
- **CV vs test gap.** Compare `Score` (test) to `CV_Score` (train CV). A **big gap** — e.g. `CV_Score = 0.78` but `Score = 0.64` — means the model overfit the training folds. A **small gap** means the CV estimate is trustworthy. On this small dataset (test set is only ~100 rows), expect meaningful gaps.

### Reading `metadata_N.yaml`

The authoritative record of **which families were enabled in that round** — this is how you join a results file back to what was actually tested:

```yaml
# metadata.yaml — round 1
generated_at: '2026-12-20T19:14:31'
target_col: Class
numeric_cols:
- Mitoses
- Clump Thickness
categorical_cols: []
file_path: Data.csv
run:
  test_size: 0.15
  random_state: 22
  cv_folds: 5
  scoring: r2
models_enabled:
- knn
- linear
```

Every round has the **same** feature and run settings — only `models_enabled` differs. To load all three metadata files and compare what was tested:

```python
import yaml, glob
for path in sorted(glob.glob("Prediction/Results/metadata*.yaml")):
    meta = yaml.safe_load(open(path))
    print(f"{path}: models={meta['models_enabled']}, "
          f"features={meta['numeric_cols']}, "
          f"target={meta['target_col']}")
```

Or join a results file to its metadata by version number:

```python
import pandas as pd, yaml

def load_round(version):
    suffix = f"_{version}" if version > 0 else ""
    meta   = yaml.safe_load(open(f"Prediction/Results/metadata{suffix}.yaml"))
    simple = pd.read_csv(f"Prediction/Results/simple_results{suffix}.csv")
    return meta, simple

meta, simple = load_round(2)   # round 3
print(f"Round 3 — families: {meta['models_enabled']}")
print(simple.sort_values("R2_Score", ascending=False).to_string(index=False))
```

### Lockstep versioning — why the three files always match

`_choose_version()` scans forward from `0` and picks the smallest `N` where **none** of the three target files exist inside `Results/`:

```
Results/simple_results_N.csv
Results/verbose_results_N.csv
Results/metadata_N.yaml
```

The chosen `N` is applied to all three save calls, so the trio always stays aligned. **No file is ever overwritten.**

| State | Version | Files written |
|---|---|---|
| Fresh `Results/` | 0 | `simple_results.csv`, `verbose_results.csv`, `metadata.yaml` |
| Previous run at 0 | 1 | `_1` suffix across the board |
| Partial deletion (e.g. `verbose_results_1.csv` gone, `simple_results_1.csv` kept) | 2 | next free — the surviving file still blocks version 1 |

In this project, the three rounds landed at versions **0, 1, 2** naturally — the `_0`, `_1`, `_2` suffixes correspond exactly to rounds 1, 2, 3.

---

## Quick Start

**Stage 1 — preprocess:**

```bash
cd Preprocessing
# edit INPUT_PATH / OUTPUT_PATH at the top of preprocessing.py if needed
python preprocessing.py
# → reads Preprocessing/df.csv, writes Preprocessing/df_cleaned.csv
```

**Stage 2 — copy cleaned data into Prediction/:**

```bash
cp Preprocessing/df_cleaned.csv Prediction/Data.csv
```

**Stage 3 — benchmark a round:**

```bash
cd ../Prediction
# edit config.yaml:
#   - data.file_path = 'Data.csv'
#   - data.target_col = 'Class'
#   - data.numeric_cols = ['Mitoses', 'Clump Thickness']
#   - data.categorical_cols = []
#   - models: enable the families for this round (e.g. knn + linear)
python ML_v6.py
# → writes Results/simple_results.csv, Results/verbose_results.csv, Results/metadata.yaml
```

Repeat Stage 3 with a different set of `models:` toggles for each round. Rounds 2 and 3 will write `_1` and `_2` suffixed files automatically.

**Stage 4 — inspect:**

```bash
# rank configurations in the latest round
python -c "import pandas as pd; print(pd.read_csv('Results/simple_results_2.csv').sort_values('R2_Score', ascending=False).head(5))"
```

> **Config specifics for `ML_v6.py`** — `file_path` resolution, `models:` toggles, `run:` settings, the Time Taken Scale, and the full registry of 30+ families — live in ModelArena's own README. This project's `config.yaml` only enables the families listed in each round's `metadata*.yaml`; see the [Purpose](#purpose) for the staging rationale.

> **Tip — make it your own:** the values in `config.yaml` are a starting point, not a prescription. Swap `data.numeric_cols` to a different subset of the nine Wisconsin features, point `data.target_col` at a different column, add categorical names to `data.categorical_cols`, or enable entirely different families from ModelArena's registry. The versioning will file each experiment's outputs cleanly under its own `_N` suffix, and the matching `metadata_N.yaml` records what you tested. There is no "wrong" configuration — there is only one you haven't tried yet.

---

## Troubleshooting

### Preprocessing issues

| Symptom | Cause | Fix |
|---|---|---|
| `"?"` values appear as strings in the cleaned CSV | `pd.NA` was lost during a read/write round‑trip, or the source file uses a different sentinel (`-9`, `NA`, etc.) | Check `df.dtypes` after load. `pd.NA` should propagate; if a column came in as `object` type, inspect its unique values and add them to the `replace` call. |
| Many rows dropped unexpectedly | `dropna(how="any")` removes rows with `?` in **any** column, including columns you will not model | Switch to `dropna(subset=['Mitoses', 'Clump Thickness', 'Class'])` so only rows missing the *modeled* columns are dropped. See [Step 4](#step-4--drop-any-row-containing-a-missing-value). |
| `FileNotFoundError: df.csv` | `INPUT_PATH` not present in the `Preprocessing/` folder | Place `df.csv` in the working directory, or set `INPUT_PATH` to an absolute path. |
| Header columns have unexpected spaces | `df.columns.str.strip()` runs at Step 3 — after the missing‑value replacement | If a column header is still misnamed after preprocessing, verify that the header strip line executed (it's after the replace call). |
| `ValueError: … could not convert string to float` at `ML_v6.py` time | A non‑numeric column ended up under `numeric_cols` | Inspect `prediction/Data.csv` with `pd.read_csv('Data.csv').dtypes`. Any column listed in `numeric_cols` must be numeric. |

### Benchmark issues

| Symptom | Cause | Fix |
|---|---|---|
| `WARNING: … config.yaml not found — using built‑in defaults` | `config.yaml` not next to `ML_v6.py` | Place it there (the path is resolved relative to the script's directory, not cwd) |
| Every model prints `Skipping … because numeric_cols is empty` | `data.numeric_cols` empty or still `['']` | Set `numeric_cols: ['Mitoses', 'Clump Thickness']` (or your chosen features) |
| All toggles false → no output file | Nothing enabled in `models` | Enable at least one family per round — this project enabled `knn`+`linear` (round 1), `rf`+`ridge`+`svr` (round 2), `ada`+`dt`+`gbr`+`histgb`+`xgb` (round 3) |
| `KeyError: 'Class'` | `target_col` not in `Data.csv`, or typo, or trailing whitespace in the header | Check `pd.read_csv('Data.csv').columns.tolist()`. The preprocessing step strips headers, so they should be clean. |
| `ValueError: could not convert string to float` | A `?` survived preprocessing (maybe in an unmodeled column that ended up in `numeric_cols`) | Re‑run preprocessing, then verify `Data.csv` has no `?` in the columns listed in `numeric_cols` |
| `ValueError: n_splits=5 cannot be greater than the number of members` | `cv_folds` too high for your row count after `dropna` | Lower `cv_folds` (e.g. `3`), or use a less aggressive drop policy |
| A row shows `(failed)` in `simple_results.csv` | Exception during `fit` or `GridSearchCV` | Check `log.txt` — the exception is recorded. Common causes: `PLSRegression` with `n_components > fold size`, `RadiusNeighborsRegressor` finding no neighbors inside `radius` |
| Grid search is very slow | Grid × folds × families × variants | Shrink `param_grid`, lower `cv_folds`, or enable fewer families |
| `ConvergenceWarning` spam in terminal | SGD, ARD, BayesianRidge often fail to converge | Suppressed by default; full text is in `log.txt`. Increase `max_iter` in the relevant `base_kwargs` if you want convergence |
| `log.txt` is written in cwd, not `Results/` | `logging.basicConfig(filename='log.txt', …)` is unchanged | Intentional — see [Known Limitations](#notes--known-limitations). Edit to `filename=os.path.join(RESULTS_DIR, 'log.txt')` if you want it next to the results |
| `NameError: MyRegressor is not defined` after editing the registry | New estimator not imported | Add the import at the top of `ML_v6.py` |
| Results don't change after editing `config.yaml` | Config is read at import time | Re‑run the script |

### Interpreting surprising results

| Observation | Likely explanation |
|---|---|
| **Linear sits at R² ≈ 0.57, tree models at 0.68+** | Expected — the class↔feature relationship is nonlinear. This is the point of the benchmark. |
| **GridSearch makes a model *worse*** (e.g. `RF 0.6751 → RF 3 0.6564`, `XGB 0.6648 → XGB 3 0.6582`) | The default config was already near‑optimal, and the CV folds overfit the search. Common on small, low‑feature datasets. |
| **Polynomial features help almost every model but hurt AdaBoost** (`ADA 1 0.6491 → ADA 5 0.6062`) | AdaBoost's sample reweighting interacts poorly with correlated polynomial terms. Rare; check `Best_Params` to see which grid point won. |
| **HistGradientBoosting underperforms GBR and XGB** | HistGB's histogram binning is designed for large datasets; on ~680 rows it can't distinguish fine thresholds as well as exact‑split GBR. The polynomial variant (HistGB 5) recovers most of the gap. |
| **Two families produce identical scores to many decimal places** | Possible — `Ridge 1` and `Ridge 3` both produced 0.5753, meaning GridSearch picked essentially the same alpha as the default. Check `Best_Params`. |
| **Only 4 rows in `simple_results.csv`** | Only `knn` (3 variants) and `linear` (1 variant) were enabled in round 1. Rounds 2 and 3 populate more rows. |
| **No `with_categories` variants appear anywhere** | `categorical_cols: []` — the preprocessing step did not create categorical features. Enable categoricals by adding their names to `config.yaml`'s `categorical_cols` and ensuring `Data.csv` contains them. |
| **CV_Score is much higher than test Score** | Overfitting — the model memorized training folds. Check `Best_Params` for an excessively deep tree or low `min_samples_split`. |
| **Every model hovers around 0.56–0.68, none higher** | Expected for a **two‑feature** benchmark on a binary target. The remaining variance lives in the seven unused features. See [Known Limitations](#notes--known-limitations). |
| **You re‑ran with different features/target and got a totally different ranking** | That's exactly what the harness is for. Check the matching `metadata_N.yaml` to confirm what changed. |

---

## Notes & Known Limitations

- **The benchmark deliberately uses only two of the nine Wisconsin features.** `Mitoses` and `Clump Thickness` are two of the *weaker* individual predictors. Adding the other seven (`Uniformity of Cell Size`, `Uniformity of Cell Shape`, `Marginal Adhesion`, `Single Epithelial Cell Size`, `Bare Nuclei`, `Bland Chromatin`, `Normal Nucleoli`) would likely lift every family's R² into the 0.85–0.95 range. This project's scope is intentionally narrow — the goal is to test algorithmic differences, not to maximize accuracy.
- **The feature set, target, and family selection are a testbed, not a thesis.** They were chosen to keep the first pass fast and legible — not to prove that KNN, trees, or boosting *are* the right answer for breast cancer. The harness accepts any numeric/categorical column subset, any target column, and any registry family — feel free to reconfigure. If the selections happen to surface a clear winner (they do here — `DT 5` at 0.6828), that's a bonus. See [Purpose](#purpose).
- **`log.txt` is written to cwd, not to `Results/`.** The result files moved into `Results/` in ModelArena v6; the log file did not. `logging.basicConfig(filename='log.txt', …)` resolves relative to the current working directory. If you want all artifacts co‑located, change `filename='log.txt'` to `filename=os.path.join(RESULTS_DIR, 'log.txt')` — the directory exists by the time `logging.basicConfig` runs.
- **Pre‑v6 outputs in cwd are invisible to `_choose_version()`.** Because it scans `Results/`, a pre‑existing `simple_results.csv` in the cwd does not count as "version 0 taken". The first v6 run writes `Results/simple_results.csv` and the old files are untouched and unshadowed.
- **Version counter is independent of cwd.** If you want the v6 files to sit next to old files rather than under `Results/`, delete the `os.makedirs` line and the `os.path.join(RESULTS_DIR, …)` wrappers — but then the cwd scan is back.
- **Feature labels in output are cosmetic.** ModelArena's `run_model_variant` / `run_ensemble_variant` use the placeholder `'Sample_size_scaled'` in the `Features` column, and `VARIANT_DESCRIPTION` hardcodes `(x, label, color, batch)` in model names. The *actual* features used are whatever you configured in `numeric_cols` / `categorical_cols` — here, `Mitoses` and `Clump Thickness`. Adjust those strings if you want readable reports.
- **CSV is re‑read per variant.** Each variant call does its own `pd.read_csv`. This keeps variants isolated but multiplies I/O cost for large datasets.
- **`cross_val_score` runs on untuned pipelines** when the variant is not a grid variant — the CV score therefore reflects `simple_kwargs`, not the tuned configuration. That is deliberate, but it means `CV_Score` and `Score` are not directly comparable for grid variants.
- **`error_score='raise'`** makes grid search fail fast instead of tolerating bad candidates. One bad combination can fail an entire variant.
- **Determinism.** Splits and `random_state` are fixed, but `MLPRegressor`, `GaussianProcessRegressor`, and `SGDRegressor` can vary slightly due to floating‑point non‑associativity and BLAS threading. Set `OMP_NUM_THREADS=1` for strict reproducibility.
- **Toggles only control standalone families.** The `voting` and `stacking` ensembles (neither enabled in this project's rounds) build `ridge`, `dt`, and `knn` sub‑models regardless of whether the standalone `ridge`/`dt`/`knn` toggles are on.
- **`dropna(how="any")` in preprocessing is stricter than the model needs.** It removes rows whose only missing value is in an unmodeled column like `Bare Nuclei`. If you want to preserve those rows, switch to `dropna(subset=['Mitoses', 'Clump Thickness', 'Class'])` — this project accepted the stricter policy for simplicity.
- **Class is treated as a continuous target, not a categorical label.** ModelArena is a regression harness, so `Class` values `2` and `4` are predicted as continuous numbers. R² measures how well the continuous predictions track the binary ground truth; predictions near `2.0` or `4.0` map to "benign" / "malignant" under a `> 3.0` threshold. This is a non‑standard use of the Wisconsin data and is deliberate — it lets the same harness benchmark many families without a separate classification stack.
- **Scope of this benchmark is deliberately staged.** Only 10 families were tested across the three rounds (`knn`, `linear`, `rf`, `ridge`, `svr`, `ada`, `dt`, `gbr`, `histgb`, `xgb`); the other ~20 single‑model families and both ensembles in ModelArena's registry are available but disabled. See [Purpose](#purpose) for the round‑by‑round rationale.
