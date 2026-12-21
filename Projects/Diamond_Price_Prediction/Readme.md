# 💎 Diamond_Price_Prediction

> **ModelArena** — a reproducible regression benchmark for diamond pricing, pairing an automated preprocessing script with a configuration‑driven AutoML harness.

A two‑stage pipeline that (1) cleans, encodes, engineers, and scales a diamond pricing dataset, then (2) sweeps **30+ scikit‑learn / XGBoost regressors and 2 ensembles** through 6 preprocessing × tuning variants, scoring each configuration with `R²` and writing reproducible artifacts into `Results/`.

---

## Table of Contents

1. [Purpose](#purpose)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Preprocessing Walkthrough](#preprocessing-walkthrough)
5. [How to Interpret the Results and Scoring](#how-to-interpret-the-results-and-scoring)
6. [Quick Start](#quick-start)
7. [Configuring `ML_v6.py`](#configuring-ml_v6py)
8. [Troubleshooting](#troubleshooting)
9. [Notes & Known Limitations](#notes--known-limitations)

---

## Purpose

Diamond pricing is a classic **nonlinear tabular regression** problem: carat weight, cut quality, color grade, clarity grade, and physical dimensions interact in ways no single linear formula captures well. A linear model plateaus around `R² ≈ 0.90`, while tree‑ and neighbor‑based models push into the `0.96–0.97` range on the same features.

This project is built as a **side‑by‑side benchmark** to make that gap measurable and explorable:

1. **`Data/Preprocessing.py`** does the cleaning and feature engineering up front — ordinal‑encoding the three grade columns, removing physically impossible rows (zero dimensions, absurd depth/table), engineering `volume` and dimensional ratios, and dropping redundant dimensions via VIF. It writes `Data/dp_cleaned.csv` **and** prints a ready‑to‑paste `config.yaml` block for the next stage.
2. **`Prediction/ML_v6.py`** consumes that cleaned CSV and sweeps every enabled family through six variants (`simple`, `with_categories`, `gridsearch_simple`, `gridsearch_with_categories`, `polynomial_gridsearch`, `all_features_gridsearch`), writing three lockstep versioned files into `Prediction/Results/`: a summary CSV, a verbose per‑sample CSV, and a `metadata.yaml`.

The intended use case is **model exploration and shortlisting** — find which algorithm + preprocessing combo wins on this dataset before committing to a deeper, hand‑tuned study.

---

## Features

**Preprocessing (`Data/Preprocessing.py`)**
- **Ordinal encoding** for `cut`, `color`, `clarity` (ordered worst → best, matching industry grading).
- **Outlier handling** with physically motivated ranges — removes or clips depth/table outside `[50, 70]`, dimensions outside `[3, 12]` mm, and any zero dimension.
- **Feature engineering** — `volume = x·y·z`, `length_width_ratio = x/y`, `depth_ratio = depth / mean(x, y, z)`.
- **Multicollinearity check** via `variance_inflation_factor` — drops original `x / y / z` only when their VIF exceeds 10 (engineered features survive).
- **Optional standard scaling** (default on; toggle via `SCALE_NUMERICS`).
- **Config suggestion** — prints a ready‑to‑paste `numeric_cols` / `categorical_cols` block for `ML_v6.py`.

**Benchmarking (`Prediction/ML_v6.py`)**
- **30 single‑model families** (`MODEL_REGISTRY`) + **2 ensemble families** (`ENSEMBLE_REGISTRY`) — linear, kernel, tree, boosted, nearest‑neighbor, Bayesian, neural‑net, and Gaussian‑process methods.
- **6 variants per family** — plain scaling, one‑hot categoricals, GridSearch with and without categoricals, degree‑3 polynomial + GridSearch, and all‑features GridSearch.
- **GridSearch wrapper** with `error_score='raise'` and `verbose=1`, so failures are reported instead of silently masked.
- **Graceful failure** — any model that raises during fit is captured, logged to `log.txt`, and recorded as a `(failed)` row instead of aborting the run.
- **Lockstep versioning** — all three output files share a single version number (`_1`, `_2`, …). No file is ever overwritten.
- **Metadata output** — `metadata.yaml` documents what was tested against what: target column, feature lists, run settings, input CSV path, enabled families.
- **Dedicated output directory** — everything lands in `Results/` next to `ML_v6.py`, regardless of the cwd you launch from.
- **Per‑model toggles** in `config.yaml` so you can curate a subset of families without editing Python.

---

## Project Structure

```
Diamond_Price_Prediction/
├── README.md
├── Data/
│   ├── Diamonds_Prices2022.csv        # raw input dataset
│   ├── Preprocessing.py               # cleaning + encoding + feature engineering
│   └── dp_cleaned.csv                 # output of Preprocessing.py (input of ML_v6.py)
└── Prediction/
    ├── ML_v6.py                       # main benchmark harness
    ├── config.yaml                    # data / run / models settings
    ├── log.txt                        # auto-created, append-only run log
    └── Results/                       # auto-created output directory
        ├── metadata.yaml
        ├── simple_results.csv
        └── verbose_results.csv
```

> **Note on `log.txt`:** the log file is written **relative to the current working directory**, not into `Results/`. This is the one output not placed in the subdirectory — see [Known Limitations](#notes--known-limitations).

---

## Preprocessing Walkthrough

`Data/Preprocessing.py` is a self‑contained script: set the paths and toggles at the top, run it, and it writes a cleaned CSV plus a suggested config block.

### Step 0 — Configuration

```python
FILE_PATH        = 'dp.csv'            # raw input
TARGET_COL       = 'price'             # target column
OUTPUT_FILE      = 'dp_cleaned.csv'    # cleaned output
SCALE_NUMERICS   = True                # scale numeric features
REMOVE_OUTLIERS  = True                # True → drop; False → clip
VIF_THRESHOLD    = 10                  # drop x/y/z if VIF > 10
```

**Only these six lines need editing to repoint the preprocessing** at a different dataset or change its behavior. `ML_v6.py`'s config suggestion is printed at the bottom of the run, so keep the two in sync.

### Step 1 — Ordinal encoding for the three grade columns

Diamond grades are **ordered categoricals** — `Ideal` cut is strictly better than `Fair`, `D` color is strictly better than `J`, `IF` clarity is strictly better than `I1`. Encoding them as integers (worst → best) preserves that order for regression models that expect numeric input:

| Column | Mapping (worst → best) |
|---|---|
| `cut` | `Fair` (1) → `Good` (2) → `Very Good` (3) → `Premium` (4) → `Ideal` (5) |
| `color` | `J` (1) → `I` (2) → `H` (3) → `G` (4) → `F` (5) → `E` (6) → `D` (7) |
| `clarity` | `I1` (1) → `SI2` (2) → `SI1` (3) → `VS2` (4) → `VS1` (5) → `VVS2` (6) → `VVS1` (7) → `IF` (8) |

After encoding, the originals are dropped and the following columns exist:

```
cut_ord, color_ord, clarity_ord
```

**Trade‑off:** ordinal encoding assumes a linear scale in the grade. For a ranking like color, `D` is not linearly "7/7 as good" as `J` is bad — a one‑hot encoder (available in `ML_v6.py`'s `with_categories` variant) captures that nuance better but blows up dimensionality. The preprocessing script chooses the compact representation; if you want to test the alternative, restore the original columns and list them under `categorical_cols` in `config.yaml`.

### Step 2 — Outlier handling

Physically impossible rows (e.g. the famous zero‑dimension diamonds that appear in the classic ggplot2 dataset) are removed or clipped:

| Column | Accepted range |
|---|---|
| `depth` | 50 – 70 % |
| `table` | 50 – 70 % |
| `x`, `y` | 3 – 12 mm |
| `z` | 2 – 10 mm |

`x`, `y`, `z` must also be **strictly positive** — the script explicitly zero‑filters them because a diamond cannot have zero length.

- **`REMOVE_OUTLIERS = True`** (default) → rows violating any rule are **dropped**. The printed row count after this step tells you how much data was lost.
- **`REMOVE_OUTLIERS = False`** → values are **clipped** to the range, and zero dimensions are replaced with the median of the positive values in that column. Faster and preserves row count, but keeps some unrealistic geometry in the training set.

### Step 3 — Feature engineering

Three features are derived from the physical measurements:

| Feature | Formula | Intuition |
|---|---|---|
| `volume` | `x · y · z` | Overall 3D volume — often a stronger predictor than `carat` alone because it captures shape effects. |
| `length_width_ratio` | `x / y` | Elongation — captures proportions that affect how a stone is cut and priced. |
| `depth_ratio` | `depth / mean(x, y, z)` | Alternative depth measure that normalizes by physical size. |

These are appended to the dataframe; the originals (`x`, `y`, `z`, `carat`, `depth`, `table`) remain for the VIF stage to evaluate.

### Step 4 — VIF multicollinearity check

The script computes **Variance Inflation Factor** for every numeric column (excluding target and the ordinal columns just added). This quantifies how much each feature's variance is inflated by collinearity with the others.

- **`VIF > 10`** is the standard red flag — that feature is redundant with the rest.
- The script only **drops `x`, `y`, `z`** when their VIF exceeds the threshold. `carat` and the engineered features (`volume`, `*_ratio`) are protected — dropping `carat` would be catastrophic, and the engineered features are the ones *designed* to be correlated with the raw dimensions.
- If nothing exceeds 10, no features are dropped.

The before/after VIF tables printed to the console are the primary artifact of this step — they let you see *why* a column was dropped (or survived) and decide whether `VIF_THRESHOLD` should be raised or lowered.

### Step 5 — Optional scaling

When `SCALE_NUMERICS = True` (default), every numeric column **except** the target and the three ordinal encodings is passed through `StandardScaler`. This:

- Is required by linear/kernel/SVM/neural models — they fit faster and more stably on standardized data.
- Is *not* required by tree‑based models — they are scale‑invariant — but is harmless.
- Leaves the ordinal encodings untouched so their integer semantics (`Fair = 1`, `Ideal = 5`) remain intact and interpretable.

`ML_v6.py` **also** has its own `StandardScaler` in every pipeline, so scaling in preprocessing is redundant if you run `ML_v6.py` as‑is. It exists in the preprocessing script for downstream consumers (e.g. a notebook or a different model) that don't re‑scale.

### Step 6 — Output and config suggestion

Two artifacts are produced:

1. **`Data/dp_cleaned.csv`** — the cleaned dataframe, ready to feed into `ML_v6.py`.
2. **A printed config suggestion** — looks like:

   ```
   # ----- Paste this into ML.py -----
   TARGET_COL = 'price'
   numeric_cols = ['carat', 'depth', 'table', 'volume',
                   'length_width_ratio', 'depth_ratio',
                   'cut_ord', 'color_ord', 'clarity_ord']
   categorical_cols = []  # (all categories ordinal-encoded, so treat as numeric)
   ```

   Paste the `numeric_cols` list into `Prediction/config.yaml`'s `data.numeric_cols` block (YAML formatting), and set `data.categorical_cols: []` since the grade columns were folded into numeric.

---

## How to Interpret the Results and Scoring

Every run produces three lockstep files in `Prediction/Results/`. They answer three different questions:

| File | One row per | Answers |
|---|---|---|
| `simple_results.csv` | (family, variant) | "How did each configuration score?" |
| `verbose_results.csv` | test sample | "What did each model actually predict?" |
| `metadata.yaml` | run | "What was tested against what?" |

### Reading `simple_results.csv`

Three columns:

| Column | Meaning |
|---|---|
| `Index` | 1‑based row number |
| `Model` | `"<family display> <variant #>: <variant description>"` — e.g. `KNN 3: KNN + GridSearchCV (x)` |
| `R2_Score` | Test‑set score under the configured `scoring` metric (default `r2`), or empty if the variant failed |

**Sample from this project's first run** (with `scoring: 'r2'`, `test_size: 0.15`, `cv_folds: 5`):

| # | Model | R² |
|---|---|---|
| 1 | `KNN 1: Simple KNN (x)` | **0.9631** |
| 2 | `KNN 3: KNN + GridSearchCV (x)` | **0.9693** |
| 3 | `KNN 5: KNN + PolynomialFeatures + GridSearchCV (x, x², x³)` | **0.9652** |
| 4 | `Linear 1: Simple LinearRegression (x)` | **0.9025** |

**What this tells us:**

- **KNN is the best family here, and it beats Linear by ~7 R² points.** This is the classic diamond dataset signature — the price/feature relationship is heavily nonlinear. A straight line can't capture how price accelerates with carat weight above ~1 carat, or how a 1.5‑carat diamond outvalues a 1.4‑carat one by far more than 7 %.
- **GridSearch helped KNN meaningfully** (0.9631 → 0.9693). Default `n_neighbors=5` is rarely optimal; the search found a better combination of `n_neighbors`, `weights`, and `p`.
- **Polynomial features slightly hurt KNN** (0.9652 vs 0.9693 for plain GridSearch). Degree‑3 polynomials of physical dimensions are noisy with neighborhood‑based models — the extra features dilute the distance metric. Polynomial features are usually *more* useful for linear/kernel models, which is the opposite of what happened here — a reminder that "more features" is not always "better score."
- **LinearRegression sits at 0.9025.** That's the ceiling of a linear hypothesis on these features. The pipeline does *not* try to beat it, and it does *not* need to — its role is to establish the linear baseline.

**Rule of thumb for R²:**
- `R² = 1.0` — perfect predictions.
- `R² = 0.0` — as good as predicting the mean of `y` for every test point.
- `R² < 0.0` — **worse than the mean**. A model producing a negative R² has fundamentally failed on this split.
- `R²` is **relative** — a `0.97` on a well‑behaved dataset is much stronger than a `0.97` on a noisy one. Compare **within the same run**, not across datasets.

### Reading `verbose_results.csv`

One row per test sample for each successful variant. **Failed variants contribute a single row** with `Prediction = Actual = None`, making them easy to filter out.

| Column | Meaning |
|---|---|
| `Model`, `Score` | As above |
| `Features` | Human‑readable feature list used by that variant |
| `Best_Params` | Stringified `best_params_` if the variant ran GridSearch, else empty |
| `CV_Score` | Mean cross‑validation score (either `grid_search.best_score_` or mean of `cross_val_score`) |
| `Prediction`, `Actual` | The model's prediction on a test point and the ground truth |

**Uses:**

- **Residual analysis.** Group by `Model` and compute `Prediction - Actual` to see if a model systematically over‑ or under‑predicts expensive diamonds.
- **Spot outlier behavior.** If one model produces wildly wrong predictions on the same handful of test points, those points are probably legitimate outliers that survived preprocessing — worth re‑examining.
- **CV vs test gap.** Compare `Score` (test) to `CV_Score` (train CV). A **big gap** — e.g. `CV_Score = 0.98` but `Score = 0.90` — means the model *overfit* to the training fold. A **small gap** means the CV estimate is trustworthy and the model generalizes.

### Reading `metadata.yaml`

The authoritative record of **what was tested against what** for that run:

```yaml
generated_at: '2025-01-15T14:32:08'
target_col: price
numeric_cols:
- size_sqft
- num_rooms
- num_bathrooms
- age_years
categorical_cols:
- neighborhood
file_path: dp_cleaned.csv
run:
  test_size: 0.15
  random_state: 22
  cv_folds: 5
  scoring: r2
models_enabled:
- pls
- radiusnn
- stacking
- voting
- xgbrf
```

**Why it matters:** when you have five `simple_results_*.csv` files and can't remember which was run with which features, `metadata_N.yaml` is the join key. Load it back:

```python
import yaml
meta = yaml.safe_load(open("Prediction/Results/metadata_1.yaml"))
print(meta["target_col"], meta["numeric_cols"], meta["run"])
```

Or correlate a results file with its input CSV:

```python
import pandas as pd, yaml
version = 1
meta   = yaml.safe_load(open(f"Prediction/Results/metadata_{version}.yaml"))
simple = pd.read_csv(f"Prediction/Results/simple_results_{version}.csv")
top    = simple.sort_values("R2_Score", ascending=False).head(3)
print(f"Run {version} — input: {meta['file_path']}")
print(top.to_string(index=False))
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

---

## Quick Start

**Stage 1 — preprocess:**

```bash
cd Data
# edit the config block at the top of Preprocessing.py, then:
python Preprocessing.py
# → writes Data/dp_cleaned.csv and prints a suggested config for ML_v6.py
```

**Stage 2 — benchmark:**

```bash
cd ../Prediction
# edit config.yaml: set data.file_path = '../Data/dp_cleaned.csv',
#                   data.target_col = 'price',
#                   paste the suggested numeric_cols,
#                   set at least one models.<family>: true
python ML_v6.py
# → writes Results/simple_results.csv, Results/verbose_results.csv, Results/metadata.yaml
```

**Stage 3 — inspect:**

```bash
# rank configurations
python -c "import pandas as pd; print(pd.read_csv('Results/simple_results.csv').sort_values('R2_Score', ascending=False).head(10))"
```

> **Tip:** start with the fast families (`knn`, `linear`, `ridge`, `rf`, `svr`, `gbr`, `dt`, `xgb`, `ada`, `histgb`, `lasso`, `huber`, `sgd`, `kr`, `br`, `omp`, `ard`, `qr`, `par`, `radiusnn`, `pls`, `xgbrf`) and only enable the medium/long ones once you have a shortlist. See the **Time Taken Scale** in `ML_v6.py`'s registry comments (`#1`–`#4`).

---

## Configuring `ML_v6.py`

`Prediction/config.yaml` is the only file you edit to control the benchmark. Three sections:

```yaml
data:
  file_path: '../Data/dp_cleaned.csv'
  target_col: 'price'
  numeric_cols: [carat, depth, table, volume, length_width_ratio, depth_ratio,
                 cut_ord, color_ord, clarity_ord]
  categorical_cols: []

run:
  test_size: 0.15
  random_state: 22
  cv_folds: 5
  scoring: 'r2'

models:
  knn: true
  linear: true
  # ... all other families ...
```

**Three things that trip people up:**

1. **`file_path` is resolved against the current working directory**, not the script directory. Run `ML_v6.py` from `Prediction/` with `../Data/dp_cleaned.csv`, or use an absolute path.
2. **`numeric_cols` must be non‑empty**, or every model prints `Skipping … because numeric_cols is empty` and no CSV is produced.
3. **At least one toggle in `models` must be `true`**, or `results` is empty and no output files are written.

Config is read **once at import time** — editing it while the script is running has no effect. Re‑run.

---

## Troubleshooting

### Preprocessing issues

| Symptom | Cause | Fix |
|---|---|---|
| `ValueError: invalid literal for int() …` or `NaN` after ordinal encoding | A value in `cut` / `color` / `clarity` is not in the mapping (typo, extra whitespace, an unseen grade) | Open the CSV, check `df['cut'].unique()` etc., and add the missing key to the mapping or clean the input |
| Very few rows survive outlier removal | `REMOVE_OUTLIERS = True` with tight ranges | Try `REMOVE_OUTLIERS = False` to **clip** instead of drop, or widen the ranges in `outlier_rules` |
| `VIF after dropping` still shows `x`, `y`, `z` with VIF > 10 | They were below threshold *before* dropping nothing — dropping is conditional | If VIF is genuinely high but you want them kept, that's intended. If you want to force a drop, lower `VIF_THRESHOLD` |
| `volume`, `x`, `y`, `z` all dropped | Cascading VIF — dropping `x` alone wasn't enough | Lower `VIF_THRESHOLD` to `5`, or remove `volume` from the protect‑list in `features_to_drop` |
| `dp_cleaned.csv` has scaled values but `ML_v6.py` also scales | Double‑scaling — harmless for scale‑invariant models, but redundant | Set `SCALE_NUMERICS = False` in `Preprocessing.py` and let `ML_v6.py`'s per‑pipeline `StandardScaler` do the scaling |

### Benchmark issues

| Symptom | Cause | Fix |
|---|---|---|
| `WARNING: … config.yaml not found — using built‑in defaults` | `config.yaml` not next to `ML_v6.py` | Place it there (the path is resolved relative to the script's directory, not cwd) |
| Every model prints `Skipping … because numeric_cols is empty` | `data.numeric_cols` empty or still `['']` | Paste the suggested list from `Preprocessing.py`'s output |
| All toggles false → no output file | Nothing enabled in `models` | Set at least one `models.<family>: true` |
| `KeyError: 'price'` | `target_col` not in CSV, or typo | Check the header row; column name is case‑sensitive |
| `ValueError: could not convert string to float` | A column listed in `numeric_cols` is actually strings | Move it to `categorical_cols` or clean the column in `Preprocessing.py` |
| `ValueError: n_splits=… cannot be greater than the number of members` | `cv_folds` too high for your row count | Lower `cv_folds` (e.g. `3`) or use more data |
| A row shows `(failed)` in `simple_results.csv` | Exception during `fit` or `GridSearchCV` | Check `log.txt` — the exception is recorded. Common causes: `RadiusNeighborsRegressor` finding no neighbors inside `radius`, `PLSRegression` with `n_components > fold size`, invalid parameter combos |
| Grid search is very slow | Grid × folds × families × variants | Shrink `param_grid`, lower `cv_folds`, or enable fewer families |
| `ConvergenceWarning` spam in terminal | SGD, ARD, BayesianRidge often fail to converge | Suppressed by default; full text is in `log.txt`. Increase `max_iter` in the relevant `base_kwargs` if you want convergence |
| A model beats Linear by only a tiny margin or not at all | Features are linear‑correlated by construction (e.g. you kept `x`, `y`, `z` **and** `volume`) | Re‑run preprocessing with the VIF stage enabled, or drop the raw dimensions manually |
| `log.txt` is written in cwd, not `Results/` | `logging.basicConfig(filename='log.txt', …)` is unchanged from v4 | Intentional — see below. Edit to `filename=os.path.join(RESULTS_DIR, 'log.txt')` if you want it next to the results |
| `NameError: MyRegressor is not defined` after editing the registry | New estimator not imported | Add the import at the top of `ML_v6.py` |
| Results don't change after editing `config.yaml` | Config is read at import time | Re‑run the script |

### Interpreting surprising results

| Observation | Likely explanation |
|---|---|
| **Linear sits at R² ≈ 0.90, everything else is 0.96+** | Expected — diamond pricing is nonlinear. This is the point of the benchmark. |
| **Polynomial GridSearch performs *worse* than plain GridSearch** | Common for tree/neighbor models, where extra features dilute the metric. Try polynomial variants only for linear/kernel/SVM families. |
| **CV_Score is much higher than test Score** | Overfitting — the model memorized training folds. Check `Best_Params` for an excessively deep tree or low `min_samples_split`. |
| **CV_Score and test Score are nearly identical** | Healthy generalization — trust the CV estimate. |
| **Two families produce identical scores to many decimal places** | Possible — some estimators reduce to each other (e.g. Ridge with `alpha=0` ≈ LinearRegression). Check `Best_Params` to confirm. |
| **`with_categories` variants never appear** | `categorical_cols` is empty — the preprocessing script ordinal‑encoded all three categoricals, so this is expected. |

---

## Notes & Known Limitations

- **`log.txt` is written to cwd, not to `Results/`.** The three result files moved into `Results/` in v6; the log file did not. `logging.basicConfig(filename='log.txt', …)` resolves relative to the current working directory. If you want all artifacts co‑located, change `filename='log.txt'` to `filename=os.path.join(RESULTS_DIR, 'log.txt')` — the directory exists by the time `logging.basicConfig` runs.
- **Pre‑v6 outputs in cwd are invisible to `_choose_version()`.** Because it scans `Results/`, a pre‑existing `simple_results.csv` in the cwd does not count as "version 0 taken". The first v6 run writes `Results/simple_results.csv` and the old files are untouched and unshadowed.
- **Version counter is independent of cwd.** If you want the v6 files to sit next to old files rather than under `Results/`, delete the `os.makedirs` line and the `os.path.join(RESULTS_DIR, …)` wrappers — but then the cwd scan is back.
- **Feature labels in output are cosmetic.** `run_model_variant` / `run_ensemble_variant` use the placeholder `'Sample_size_scaled'` in the `Features` column, and `VARIANT_DESCRIPTION` hardcodes `(x, label, color, batch)` in model names. The *actual* features used are whatever you configured in `numeric_cols` / `categorical_cols`. Adjust those strings if you want readable reports — the diamond project would suggest `(carat, depth, table, volume, …)`.
- **CSV is re‑read per variant.** Each variant call does its own `pd.read_csv`. This keeps variants isolated but multiplies I/O cost for large datasets.
- **`cross_val_score` runs on untuned pipelines** when the variant is not a grid variant — the CV score therefore reflects `simple_kwargs`, not the tuned configuration. That is deliberate, but it means `CV_Score` and `Score` are not directly comparable for grid variants.
- **`error_score='raise'`** makes grid search fail fast instead of tolerating bad candidates. One bad combination can fail an entire variant.
- **Determinism.** Splits and `random_state` are fixed, but `MLPRegressor`, `GaussianProcessRegressor`, and `SGDRegressor` can vary slightly due to floating‑point non‑associativity and BLAS threading. Set `OMP_NUM_THREADS=1` for strict reproducibility.
- **Toggles only control standalone families.** The `voting` and `stacking` ensembles build `ridge`, `dt`, and `knn` sub‑models regardless of whether the standalone `ridge`/`dt`/`knn` toggles are on.
- **Ordinal encoding assumes a linear grade scale.** The preprocessing script chooses this for compactness; `ML_v6.py`'s `with_categories` variants offer the one‑hot alternative if you restore the original categorical columns and list them under `categorical_cols`.
- **`all_features_gridsearch` vs `gridsearch_with_categories`** differ only in the *reported* feature list — same pipeline, same grid. Relevant only if you add identity/batch columns later.

