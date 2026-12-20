# AutoML Regression Benchmark — README

A configuration‑driven regression benchmarking harness that trains, tunes, and compares **30+ scikit‑learn / XGBoost regressors** and **two ensemble families** across six preprocessing and tuning variants, then writes reproducible CSV reports.

---

## Table of Contents

1. [Purpose](#purpose)
2. [Features](#features)
3. [Project Structure](#project-structure)
4. [Dependencies](#dependencies)
5. [Installation](#installation)
6. [Quick Start](#quick-start)
7. [**Complete `config.yaml` Walkthrough**](#complete-configyaml-walkthrough)
8. [The Variant System](#the-variant-system)
9. [Model Registry](#model-registry)
10. [Ensemble Registry](#ensemble-registry)
11. [Output Files](#output-files)
12. [Code Walkthrough](#code-walkthrough)
13. [Adding a New Model](#adding-a-new-model)
14. [Troubleshooting](#troubleshooting)
15. [Notes & Known Limitations](#notes--known-limitations)
16. [License](#license)

---

## Purpose

The script is a **side‑by‑side benchmark tool** for tabular regression. Given a CSV, a target column, and lists of numeric/categorical features, it will:

1. Sweep every enabled model family through **six variants** (plain, categorical encoding, GridSearch, GridSearch + categorical, polynomial GridSearch, all‑features GridSearch).
2. Score each configuration with `cross_val_score` and a held‑out test split (default `r2`).
3. Persist two CSVs — a compact summary and a verbose per‑prediction file — plus a rotating `log.txt` for any failure diagnostics.

The intended use case is **model exploration and shortlisting**: rapidly find which algorithm + preprocessing combo performs best on your dataset before committing to a deeper, hand‑tuned study.

---

## Features

- **30 single‑model families** (`MODEL_REGISTRY`) covering linear, kernel, tree, boosted, nearest‑neighbor, Bayesian, neural‑network, and Gaussian‑process methods.
- **2 ensemble families** (`ENSEMBLE_REGISTRY`): `VotingRegressor` and `StackingRegressor`, each with its own sub‑model set and meta‑estimator.
- **6 variants per family** (see [The Variant System](#the-variant-system)), including optional one‑hot encoding of categoricals and degree‑3 polynomial expansion.
- **Grid‑search wrapper** that defaults `error_score='raise'` and `verbose=1`, so failures during a failing fold are reported instead of silently masked.
- **Graceful failure** — any model that raises during fit is captured, logged to `log.txt`, and recorded as a `(failed)` row with a NaN score instead of aborting the run.
- **Result versioning** — CSV output files are never overwritten; `_1`, `_2`, … suffixes are appended automatically.
- **Warning suppression** for `ConvergenceWarning`, `FitFailedWarning`, and `UserWarning` to keep the console readable during large sweeps (warnings are still written to `log.txt` via `logging.captureWarnings(True)`).
- **Per‑model toggles** and a *Time Taken Scale* rating (1–4) in `config.yaml` so you can curate a subset of families without editing Python.
- **Deterministic splits** via a single `random_state`.

---

## Project Structure

```
.
├── ML_v4.py          # Main script
├── config.yaml       # User configuration (data, run, model toggles)
├── log.txt           # Auto-created, append-only run log
├── simple_results.csv
└── verbose_results.csv
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 1.5 | CSV I/O, result aggregation |
| `numpy` | ≥ 1.23 | Numeric ops (implied) |
| `scikit-learn` | ≥ 1.2 | All base estimators, pipelines, GridSearchCV |
| `xgboost` | ≥ 1.7 | `XGBRegressor`, `XGBRFRegressor` |
| `pyyaml` | ≥ 6.0 | `config.yaml` parsing |

Install with:

```bash
pip install pandas numpy scikit-learn xgboost pyyaml
```

---

## Installation

```bash
git clone <your-repo-url>
cd <your-repo>
pip install -r requirements.txt
```

No build step is required; `ML_v4.py` is a single self‑contained module.

---

## Quick Start

1. **Edit `config.yaml`** — set `data.file_path`, `data.target_col`, `data.numeric_cols`, and optionally `data.categorical_cols`.
2. **Enable models** — flip the `models.<family>` toggles to `true` for the families you want to run.
3. **Run**:

   ```bash
   python ML_v4.py
   ```

4. **Inspect** `simple_results.csv` (ranked overview) and `verbose_results.csv` (per‑sample predictions for top models).

> **Tip:** Start with the fast families (`knn`, `linear`, `ridge`, `rf`, `svr`, `gbr`, `dt`, `xgb`, `ada`, `histgb`, `lasso`, `huber`, `sgd`, `kr`, `br`, `omp`, `ard`, `qr`, `par`, `radiusnn`, `pls`, `xgbrf`) and only enable the medium/long ones once you have a shortlist.

---

## Complete `config.yaml` Walkthrough

This is the **only file you need to edit** to control what the script does. It has three top‑level sections — `data`, `run`, and `models` — and each one is explained below with examples of common edits and their effects.

### Where the file lives

Place `config.yaml` **in the same directory as `ML_v4.py`**. The script resolves the path relative to its own location:

```python
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')
```

If it is missing, the script falls back to `_DEFAULT_CONFIG` and prints a warning — but because the default `numeric_cols` is empty, **every model will be skipped**. So the file is effectively mandatory for real runs.

### The skeleton you start from

```yaml
data:
  file_path: ''
  target_col: ''
  numeric_cols: ['']
  categorical_cols: []

run:
  test_size: 0.15
  random_state: 22
  cv_folds: 5
  scoring: 'r2'

models:
  knn: false
  # ... all other families ...
```

The script reads this once at import time and builds the module‑level constants `FILE_PATH`, `TARGET_COL`, `numeric_cols`, `categorical_cols`, `TEST_SIZE`, `RANDOM_STATE`, `CV_FOLDS`, `SCORING`, and `RUN_TOGGLES`. Nothing else reads the YAML — so **edits require re‑running the script**, not just re‑importing.

---

### Section 1 — `data`: what to train on

This section tells the script which CSV to read, which column is the target, and which columns are features. The script does **no auto‑detection** — it uses exactly the columns you list here.

#### `file_path`

Path to the input CSV. Relative paths are resolved against the **current working directory** (not the script directory), so use an absolute path if in doubt.

```yaml
# relative (works if you `cd` into the project dir)
file_path: 'data/housing.csv'

# absolute (always safe)
file_path: '/home/me/projects/housing/data/housing.csv'
```

**What changing it does:** nothing else in the script depends on the filename — you can point at different datasets between runs and results are written to the same `simple_results.csv` (versioned, so they won't collide, but they won't be tagged by dataset either).

#### `target_col`

Name of the column to predict. Must be present in the CSV and must be numeric (the script uses regression models throughout).

```yaml
target_col: 'price'
```

**What changing it does:** the target column is removed from features implicitly, because features are selected from `numeric_cols` / `categorical_cols` only. **Do not also list `target_col` in `numeric_cols`** or you will leak the target.

#### `numeric_cols`

List of numeric feature columns. These go through `StandardScaler` (and `PolynomialFeatures` in the polynomial variant).

```yaml
numeric_cols:
  - 'size_sqft'
  - 'num_rooms'
  - 'num_bathrooms'
  - 'age_years'
```

**What changing it does:**
- **Adding a column** includes it as a feature in every numeric variant (1, 3, 5) and in categorical variants (2, 4, 6) too, but there it's scaled alongside the one‑hot block.
- **Removing a column** drops it from all variants.
- **Leaving the list empty** (or the default `['']`) causes every model to print `Skipping … because numeric_cols is empty` and **no models run**. This is the most common first‑run mistake.
- The list must contain **only numeric‑typed columns** — passing a string column here will cause `StandardScaler` to raise, and that variant will be marked `(failed)`.

#### `categorical_cols`

List of categorical feature columns. These are one‑hot encoded via `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` in variants 2, 4, and 6.

```yaml
categorical_cols:
  - 'neighborhood'
  - 'property_type'
```

**What changing it does:**
- **Adding categories** enables variants 2, 4, 6. Before adding any categoricals, those variants are automatically skipped (`Skipping … because categorical_cols is empty`).
- **Leaving it empty** is fine if you don't have categoricals — the numeric variants (1, 3, 5) still run.
- `handle_unknown='ignore'` means **categories that appear only in the test set are not encoded** (they map to all zeros). This avoids crashes but silently reduces signal; if your data has many rare categories, consider grouping them yourself before running.

#### Putting `data` together — a real example

```yaml
data:
  file_path: 'housing.csv'
  target_col: 'price'
  numeric_cols: ['size_sqft', 'num_rooms', 'num_bathrooms', 'age_years', 'lot_size']
  categorical_cols: ['neighborhood', 'property_type']
```

With this config, **all six variants run for every enabled family**: plain scaling, one‑hot, and each of those with GridSearch and (for variant 5) polynomial expansion.

---

### Section 2 — `run`: how to split and score

This section controls the evaluation protocol. **These values are read once at import time and applied uniformly to every model variant**, so changing them changes every row in the output CSVs.

#### `test_size`

Fraction of the data held out as the test set (`train_test_split(..., test_size=TEST_SIZE)`).

```yaml
test_size: 0.15   # 15% test, 85% train
```

**What changing it does:**
- **Smaller (e.g. `0.10`)** → more training data, less reliable test estimate. Good for small datasets where you can't afford to lose rows.
- **Larger (e.g. `0.30`)** → more reliable test estimate, but models train on less data and may underperform.
- **`0.15`–`0.20`** is a sensible default for most tabular regression.
- **Do not set to `0` or `1`** — `train_test_split` will raise.

#### `random_state`

Seed for `train_test_split` and (indirectly) for any estimator that accepts `random_state`.

```yaml
random_state: 22
```

**What changing it does:** changing this **reshuffles the train/test split and CV folds**, so scores will shift slightly even for deterministic models (linear, ridge, etc.). This is the right knob to use when you want to **verify that a model ranking is stable across splits** — run the whole pipeline with `22`, `42`, `123`, and see if the top model is the same.

> Note: several estimators in `MODEL_REGISTRY` have their own hardcoded `random_state: 42` in `base_kwargs` (e.g. `RandomForestRegressor`, `XGBRegressor`, `SVR`'s internal seed via pipeline). Those are **not** affected by `run.random_state`. If you want strict reproducibility of the *estimators themselves*, those values are separate and would need editing in Python.

#### `cv_folds`

Number of folds used by **both** `GridSearchCV` and the standalone `cross_val_score` on non‑grid variants.

```yaml
cv_folds: 5
```

**What changing it does:**
- **Higher (e.g. `10`)** → lower‑variance CV estimate, but ~2× the compute.
- **Lower (e.g. `3`)** → faster, noisier. Fine for quick screening.
- **Too high for small data** (e.g. `cv_folds=10` with 15 rows) → some folds may not contain enough samples for certain models (notably `RadiusNeighborsRegressor`, `PLSRegression` with `n_components > min_fold_size`), and those variants get marked `(failed)` with the reason in `log.txt`.
- **Applies to grid variants too**: a `cv_folds=5` grid over a 24‑point parameter grid means 5 × 24 = 120 fits *per variant*. Reduce `cv_folds` before reducing `param_grid` if you just want faster screening.

#### `scoring`

Metric passed to `GridSearchCV(..., scoring=SCORING)` and `cross_val_score(..., scoring=SCORING)`.

```yaml
scoring: 'r2'
```

**What changing it does:** this changes **which model the grid search selects** and **what number is reported in `simple_results.csv`'s `R2_Score` column** (the column is always *named* `R2_Score` regardless of what you put here — the label is cosmetic).

Valid scikit‑learn scorer names for regression include:

| Value | Meaning | Direction |
|---|---|---|
| `'r2'` | Coefficient of determination (default) | higher is better |
| `'neg_mean_squared_error'` | −MSE | higher (less negative) is better |
| `'neg_mean_absolute_error'` | −MAE | higher is better |
| `'neg_root_mean_squared_error'` | −RMSE | higher is better |
| `'explained_variance'` | Explained variance | higher is better |
| `'neg_mean_absolute_percentage_error'` | −MAPE | higher is better |

**All regression scorers in scikit‑learn are "higher is better"** (losses are negated), so ranking in `simple_results.csv` is always **descending by score**.

#### `run` — complete example

```yaml
run:
  test_size: 0.20
  random_state: 42
  cv_folds: 3        # faster screening
  scoring: 'neg_root_mean_squared_error'
```

Use this when you want a **quick screen, RMSE‑ranked**. Once you've shortlisted, switch to `cv_folds: 5`, `scoring: 'r2'`, `random_state: 22` for the final comparison.

---

### Section 3 — `models`: which families to run

A flat map of family key → boolean toggle. **Only keys set to `true` run.** Every other key is skipped with a `Skipping run_<key>_<variant> because toggle is False` line.

```yaml
models:
  knn: false       # 1
  linear: false    # 1
  ridge: false     # 1
  rf: false        # 1
  svr: false       # 1
  gbr: false       # 1
  dt: false        # 1
  xgb: false       # 1
  ada: false       # 1
  histgb: false    # 1
  en: false        # 2
  mlp: false       # 2
  et: false        # 4
  lasso: false     # 1
  huber: false     # 1
  bagging: false   # 3
  gpr: false       # 4
  sgd: false       # 1
  kr: false        # 1
  br: false        # 1
  ts: false        # 2
  ransac: false    # 2
  omp: false       # 1
  ard: false       # 1
  qr: false        # 1
  par: false       # 1
  radiusnn: true   # 1
  pls: true        # 1
  xgbrf: true      # 1
  voting: true     # 2
  stacking: true   # 4
```

#### What the toggles do

Flipping `family_key: false` → `family_key: true` causes that family to run through **all six variants** (subject to the automatic skip rules below). A single family running all six variants will typically take **from a few seconds (linear/ridge/knn) to several hours (GPR, ExtraTrees, Stacking)** depending on your dataset size and `param_grid`.

#### Automatic skip rules (checked per variant)

The script skips a variant if **any** of these is true:

1. **Toggle is `false`** → `Skipping run_<key>_<variant> because toggle is False`
2. **Variant requires categoricals but `categorical_cols` is empty** → `Skipping … because categorical_cols is empty`. Affects variants `with_categories`, `gridsearch_with_categories`, `all_features_gridsearch`.
3. **`numeric_cols` is empty** → `Skipping … because numeric_cols is empty`. Affects **every** variant.
4. **Family has `no_gridsearch: True`** (`linear`) → grid variants are never iterated (silent — no skip message).

#### The Time Taken Scale

Each toggle has a comment like `#1`, `#2`, `#3`, `#4`. This is a **rough, dataset‑independent relative cost guide**:

| Scale | Families | Typical wall time (small dataset, all 6 variants) |
|---|---|---|
| `#1` | knn, linear, ridge, rf, svr, gbr, dt, xgb, ada, histgb, lasso, huber, sgd, kr, br, omp, ard, qr, par, radiusnn, pls, xgbrf | seconds – a few minutes |
| `#2` | en, mlp, ts, ransac, voting | minutes – ~1 hour |
| `#3` | bagging | ~1 hour |
| `#4` | et, gpr, stacking | hours |

**Cost is dominated by the grid variants (3, 4, 5, 6)**: each grid variant multiplies the per‑fit time by the size of the parameter grid × `cv_folds`. A family with a 60‑point grid at `cv_folds=5` is 300 fits *per grid variant*, and there are 4 grid variants per family.


## The Variant System

Every enabled family is trained in **six variants**, numbered `1`–`6` in the output model name:

| # | Key | Preprocessing | Tuning | Feature set |
|---|---|---|---|---|
| 1 | `simple` | `StandardScaler` on numeric cols | none (`simple_kwargs`) | numeric only |
| 2 | `with_categories` | `ColumnTransformer`: scale numeric + `OneHotEncoder` categorical | none | numeric + one‑hot categorical |
| 3 | `gridsearch_simple` | `StandardScaler` | full `GridSearchCV` on `param_grid` | numeric only |
| 4 | `gridsearch_with_categories` | scale + one‑hot | full `GridSearchCV` | numeric + one‑hot |
| 5 | `polynomial_gridsearch` | `PolynomialFeatures(degree=3)` + scale | `GridSearchCV` over the model grid **and** `poly__degree ∈ {2, 3}` | polynomial expansion |
| 6 | `all_features_gridsearch` | scale + one‑hot | full `GridSearchCV` | numeric + one‑hot (every listed feature) |

Variant `all_features_gridsearch` currently differs from `gridsearch_with_categories` only in the reported feature list; it will diverge if you add batch/identity columns later.

> Families with `'no_gridsearch': True` (currently `linear`) skip variants 3–6 because `LinearRegression` has no hyperparameters to tune.

---

## Model Registry

Each entry in `MODEL_REGISTRY` defines:

| Field | Meaning |
|---|---|
| `display` | Short label used in result names |
| `full_name` | Verbose name used in variant descriptions |
| `estimator` | Class (e.g. `RandomForestRegressor`) |
| `step` | Pipeline step name — **also the prefix for grid‑search keys** (`<step>__<param>`) |
| `complexity` | `linear`, `tree`, `kernel`, `svm`, `gp`, `nn`, `neighbors` |
| `base_kwargs` | Always‑applied constructor kwargs |
| `simple_kwargs` | Applied when *not* grid‑searching |
| `gridsearch_kwargs` | Applied *in addition to* `base_kwargs` when grid‑searching (optional) |
| `param_grid` | Dict of parameter → candidate list; `None` for no‑grid families |
| `no_gridsearch` | If truthy, skip variants 3–6 |
| `stringify_params` | If truthy, cast `best_params_` to `str` (used for `GPR` where kernels aren't JSON‑friendly) |

### Families at a glance

| Key | Estimator | Complexity | Time scale | Grid |
|---|---|---|---|---|
| `knn` | `KNeighborsRegressor` | neighbors | 1 | ✓ |
| `linear` | `LinearRegression` | linear | 1 | – |
| `ridge` | `Ridge` | linear | 1 | ✓ |
| `rf` | `RandomForestRegressor` | tree | 1 | ✓ |
| `svr` | `SVR` | svm | 1 | ✓ |
| `gbr` | `GradientBoostingRegressor` | tree | 1 | ✓ |
| `dt` | `DecisionTreeRegressor` | tree | 1 | ✓ |
| `xgb` | `XGBRegressor` | tree | 1 | ✓ |
| `ada` | `AdaBoostRegressor` | tree | 1 | ✓ |
| `histgb` | `HistGradientBoostingRegressor` | tree | 1 | ✓ |
| `en` | `ElasticNet` | linear | 2 | ✓ |
| `mlp` | `MLPRegressor` | nn | 2 | ✓ |
| `et` | `ExtraTreesRegressor` | tree | 4 | ✓ |
| `lasso` | `Lasso` | linear | 1 | ✓ |
| `huber` | `HuberRegressor` | linear | 1 | ✓ |
| `bagging` | `BaggingRegressor` | tree | 3 | ✓ |
| `gpr` | `GaussianProcessRegressor` | gp | 4 | ✓ |
| `sgd` | `SGDRegressor` | linear | 1 | ✓ |
| `kr` | `KernelRidge` | kernel | 1 | ✓ |
| `br` | `BayesianRidge` | linear | 1 | ✓ |
| `ts` | `TheilSenRegressor` | linear | 2 | ✓ |
| `ransac` | `RANSACRegressor` | linear | 2 | ✓ |
| `omp` | `OrthogonalMatchingPursuit` | linear | 1 | ✓ |
| `ard` | `ARDRegression` | linear | 1 | ✓ |
| `qr` | `QuantileRegressor` | linear | 1 | ✓ |
| `par` | `PassiveAggressiveRegressor` | linear | 1 | ✓ |
| `radiusnn` | `RadiusNeighborsRegressor` | neighbors | 1 | ✓ |
| `pls` | `PLSRegression` | linear | 1 | ✓ |
| `xgbrf` | `XGBRFRegressor` | tree | 1 | ✓ |

---

## Ensemble Registry

Two ensemble families are defined; each sub‑model is its own mini‑pipeline:

| Key | Kind | Sub‑models | Meta / extra |
|---|---|---|---|
| `voting` | `VotingRegressor` | `ridge`, `dt`, `knn` | tunes `weights` over `[[1,1,1], [2,1,1], [1,2,1], [1,1,2]]` |
| `stacking` | `StackingRegressor` | `ridge`, `dt`, `knn` | meta = `Pipeline(StandardScaler → Ridge)`, `cv=5` |

Both run through the same six variants. Grid‑search parameter paths follow the pattern:

```
<sub_name>__<sub_name>__<param>        # e.g. ridge__ridge__alpha
final_estimator__meta__<param>         # stacking only
```

---

## Output Files

### `simple_results.csv`

One row per (family, variant) pair.

| Column | Description |
|---|---|
| `Index` | 1‑based row number |
| `Model` | e.g. `RF 3: RandomForest + GridSearchCV (x)` |
| `R2_Score` | Test‑set score, or empty if the variant failed |

### `verbose_results.csv`

One row **per test sample** for the successful variants; failed variants contribute a single row with `Prediction = Actual = None`.

| Column | Description |
|---|---|
| `Model`, `Score` | As above |
| `Features` | Human‑readable feature list |
| `Best_Params` | Stringified `best_params_` if the variant grid‑searched, else empty |
| `CV_Score` | Mean cross‑validation score (either `grid_search.best_score_` or mean of `cross_val_score`) |
| `Prediction`, `Actual` | Per‑sample prediction and ground truth |

Both filenames get a `_1`, `_2`, … suffix if a file already exists — **results are never overwritten**.

### `log.txt`

Append‑only. Records each failed model variant with the exception message. All Python warnings are duplicated here via `logging.captureWarnings(True)`.

---

## Code Walkthrough

### 1. Configuration loading

- `_DEFAULT_CONFIG` provides sane fallbacks (`test_size=0.15`, `random_state=22`, `cv_folds=5`, `scoring='r2'`, empty model toggles).
- `load_config()` merges user YAML over the defaults section‑by‑section (`data`, `run`, `models`).
- If `config.yaml` is missing, a warning is printed and defaults are used — **but `numeric_cols` will be empty, so every model is skipped**. Always provide a config file.
- Module‑level constants (`FILE_PATH`, `TARGET_COL`, `numeric_cols`, `categorical_cols`, `TEST_SIZE`, `RANDOM_STATE`, `CV_FOLDS`, `SCORING`, `RUN_TOGGLES`) are read once at import time.

### 2. `GridSearchCV` wrapper

```python
def GridSearchCV(*args, **kwargs):
    kwargs.setdefault('error_score', 'raise')
    kwargs.setdefault('verbose', 1)
    return _OriginalGridSearchCV(*args, **kwargs)
```

`error_score='raise'` ensures that if a single candidate config fails during CV, the exception bubbles up and the variant is marked `(failed)` — instead of silently scoring that candidate as `nan`. `verbose=1` prints a line per fit so long sweeps are not silent.

### 3. Registries

- `MODEL_REGISTRY` — dictionary of family key → spec (see [Model Registry](#model-registry)).
- `ENSEMBLE_REGISTRY` — dictionary of ensemble key → spec (see [Ensemble Registry](#ensemble-registry)).

Both are plain Python dicts; adding a model is a 5–10 line edit (see [Adding a New Model](#adding-a-new-model)).

### 4. Variant orchestration

- `VARIANTS` is the ordered list of variant keys; `VARIANT_NUMBER` maps key → 1‑based number used in output names.
- `CATEGORICAL_VARIANTS` and `GRID_VARIANTS` are fast‑membership sets used to decide preprocessing, whether to grid‑search, and whether a variant is valid.
- `VARIANT_DESCRIPTION` holds the format string for the model name (`"{full} + GridSearchCV (x)"`, etc.). The `(x, label, color, batch)` substrings are **cosmetic labels** — replace them if your feature names differ.

### 5. Pipeline construction

`_preprocessing_steps(preprocessing)` returns the preprocessing stage(s):

| `preprocessing` | Steps |
|---|---|
| `'plain'` | `StandardScaler` |
| `'categorical'` | `ColumnTransformer(numeric → StandardScaler, categorical → OneHotEncoder(handle_unknown='ignore', sparse_output=False))` |
| `'poly'` | `PolynomialFeatures(degree=3, include_bias=False)` → `StandardScaler` |

`build_pipeline(spec, preprocessing, tuned)` then appends the estimator as the last step:

- `tuned=True` → `base_kwargs ∪ gridsearch_kwargs`
- `tuned=False` → `base_kwargs ∪ simple_kwargs`

Constructor kwargs containing estimator objects (e.g. `RANSACRegressor(estimator=LinearRegression())`, `BaggingRegressor(estimator=DecisionTreeRegressor(...))`) are deep‑copied via `_fresh()` to avoid state leakage across runs.

### 6. Running a variant

`run_model_variant(spec, variant, filepath)`:

1. Loads the CSV **on every call** (cached I/O is deliberately avoided so per‑variant feature subsets never interfere).
2. Selects columns: `numeric_cols + categorical_cols` for categorical variants, `numeric_cols` otherwise.
3. Splits with `train_test_split(..., test_size=TEST_SIZE, random_state=RANDOM_STATE)`.
4. **Grid branch**: builds `param_grid` as `{f"{step}__{param}": values}`; adds `poly__degree ∈ [2,3]` for the polynomial variant. Fits `GridSearchCV(..., cv=CV_FOLDS, scoring=SCORING, n_jobs=-1)`. Records `best_estimator_`, test score, predictions, `best_params_`, `best_score_`.
5. **No‑grid branch**: fits the pipeline, records test score and predictions, then runs `cross_val_score` on a *freshly built untuned pipeline* to report a CV score.
6. **Feature list** is derived from the fitted `ColumnTransformer` (`get_feature_names_out`) or the polynomial stage. (See [Known Limitations](#notes--known-limitations) for the hardcoded label issue.)
7. Returns a result dict: `name`, `score`, `y_pred`, `y_test`, `features`, plus optional `best_params`, `cv_score`.

`run_ensemble_variant` mirrors the same flow, but sub‑models are wrapped in their own pipelines and grid keys are namespaced (`sub__sub__param`, `final_estimator__meta__param`).

### 7. Task iteration & execution

`_iter_tasks()` yields `(family_key, variant, is_ensemble)` tuples in order:

1. every `MODEL_REGISTRY` family × every `VARIANTS` entry (skipping grid variants for `no_gridsearch` families);
2. every `ENSEMBLE_REGISTRY` family × every `VARIANTS` entry.

`build_results(file_path)` filters by `RUN_TOGGLES`, prints a `Computing …` / `Skipping …` line per task, calls `run_variant`, and wraps failures in a `(failed)` result with `score = nan`. Failures are also logged.

### 8. Saving results

- `save_simple_results` writes one row per variant with `Index`, `Model`, `R2_Score`.
- `save_verbose_results` writes one row per test sample, expanding `y_pred` / `y_test` via `zip`.
- Both helpers append `_1`, `_2`, … to the base filename until an unused name is found.

### 9. Entry point

```python
if __name__ == "__main__":
    results = build_results(FILE_PATH)
    if results:
        save_simple_results(results)
        save_verbose_results(results)
```

If every toggle is `false` (or the data section is invalid), `results` is empty and no CSV is written.

---

## Adding a New Model

1. Open `ML_v4.py` and add an entry to `MODEL_REGISTRY`:

   ```python
   'my_model': {
       'display': 'MyM', 'full_name': 'MyModel',
       'estimator': MyRegressor, 'step': 'mym',
       'complexity': 'linear',
       'base_kwargs': {'random_state': 42},
       'simple_kwargs': {'alpha': 1.0},
       'param_grid': {'alpha': [0.1, 1.0, 10.0]},
   },
   ```

2. Add `my_model: false #1` to the `models:` block in `config.yaml`.
3. Set it to `true` and run.

> **Important:** the `step` value becomes the grid‑search prefix (`mym__alpha`), and it is also used as the key in the fitted `Pipeline.named_steps`. Do not reuse an existing step name within the same pipeline.

### Adding a new ensemble

Follow the `ENSEMBLE_REGISTRY` shape: `display`, `full_name`, `kind` (`'voting'` or `'stacking'`), `sub_models` (tuples of `(name, cls, base_kwargs, simple_kwargs, grid)`), plus either `weight_grid` (voting) or `meta_estimator` + `cv` (stacking). Add a matching toggle to `config.yaml`.

---

## Troubleshooting

### Config‑specific issues

| Symptom | Cause | Fix |
|---|---|---|
| `WARNING: config.yaml not found — using built-in defaults` | `config.yaml` is missing from the script directory | Place `config.yaml` next to `ML_v4.py`, or set `CONFIG_PATH` to an absolute path. |
| Every model prints `Skipping … because numeric_cols is empty` | `data.numeric_cols` is missing, empty, or still `['']` | Fill in at least one numeric column name (no quotes around the whole list — YAML list of strings). |
| Categorical variants are skipped | `data.categorical_cols` is empty | Add categorical column names, or accept that only variants 1/3/5 will run. |
| `All toggles false → no CSV produced` | Nothing was enabled in `models` | Set at least one `models.<key>: true`. |
| `ValueError: could not convert string to float` | A column listed under `numeric_cols` actually contains strings | Move it to `categorical_cols`, or clean the column in your CSV first. |
| `KeyError: 'price'` (or your target) | `data.target_col` not present in the CSV, or typo | Check header row; the column name is case‑sensitive. |
| `train_test_split` errors on `test_size` | `test_size` is outside `(0, 1)` or set to `0`/`1` | Use a fraction strictly between 0 and 1. |
| `ValueError: n_splits=… cannot be greater than the number of members in each class` | `cv_folds` too large for your dataset size | Lower `cv_folds` (e.g. to 3) or use more data. |

### Model / runtime issues

| Symptom | Cause | Fix |
|---|---|---|
| A model shows `(failed)` in `simple_results.csv` | An exception was raised during `fit` or `GridSearchCV` | Check `log.txt` — the exception message is recorded. Common causes: too many CV folds relative to sample count, `RadiusNeighborsRegressor` finding no neighbors inside `radius`, or invalid parameter combos. |
| `ConvergenceWarning` spam in the terminal | SGD, ARD, BayesianRidge often fail to converge | Suppressed by default; full text is in `log.txt`. Increase `max_iter` in the relevant `base_kwargs` if desired. |
| Grid search is very slow | `n_jobs=-1` uses all cores, but the grid size is huge | Enable fewer families, shrink `param_grid`, lower `cv_folds`, or reduce `test_size` (less training data = faster fits, but noisier test score). |
| `MemoryError` during poly or categorical GridSearch | High‑degree `PolynomialFeatures` + one‑hot can blow up dimensionality | Disable the `polynomial_gridsearch` variant for that family (turn off grid variants by removing them from `GRID_VARIANTS` or by lowering the family toggle); or reduce `degree` in `_preprocessing_steps`. |
| Duplicate `simple_results_1.csv`, `_2.csv`, … | Files are never overwritten | Delete old CSVs or accept the versioned names. |
| `NameError: MyRegressor is not defined` after editing the registry | New estimator not imported | Add the import at the top of `ML_v4.py`. |
| Results don't change after editing `config.yaml` | You edited the file *after* launching the script | The config is read once at import time; re‑run the script. |

---

## Notes & Known Limitations

- **Feature labels in output are cosmetic.** In `run_model_variant` / `run_ensemble_variant`, the `features` list uses a hardcoded placeholder name `'Sample_size_scaled'` for the scaled numeric column, and `VARIANT_DESCRIPTION` hardcodes `(x, label, color, batch)` in model names. The *actual* features used are whatever you configured in `numeric_cols` / `categorical_cols`. Adjust those strings if you want readable reports.
- **CSV is re‑read per variant.** Each variant call does its own `pd.read_csv`. This keeps variants isolated but multiplies I/O cost for large datasets; cache the frame and slice if needed.
- **`all_features_gridsearch` vs `gridsearch_with_categories`.** The two share the same pipeline and grid; they differ only in the *reported* feature list. If you add "batch" or other identity columns later, diverge the pipelines in `_preprocessing_steps` and `run_model_variant`.
- **`cross_val_score` is run on untuned pipelines** when the variant is not a grid variant. That is deliberate (so CV reflects `simple_kwargs`), but the CV score is **not** the same configuration as the one scored on the test set when `tuned=True`.
- **`error_score='raise'`** makes grid search fail fast instead of tolerating bad candidates. That is the intended behavior for this benchmark, but it means one bad combination can fail an entire variant. Change the wrapper if you prefer leniency.
- **Determinism.** Splits and `random_state` are fixed, but some estimators (`MLPRegressor`, `GaussianProcessRegressor`, `SGDRegressor`) can still vary slightly due to floating‑point non‑associativity and BLAS threading. Set `OMP_NUM_THREADS=1` for strict reproducibility.
- **GPR kernel strings.** `GaussianProcessRegressor` grid values are kernel *objects*; the `stringify_params: True` flag converts `best_params_` to a `str` so the CSV cell is printable. Other families store the raw dict (which may still contain non‑string objects).
- **No parallelization at the variant level.** Each task runs sequentially; parallelism is confined to `n_jobs=-1` inside `GridSearchCV`.
- **Toggles only control standalone families.** The `voting` and `stacking` ensembles internally build `ridge`, `dt`, and `knn` sub‑models regardless of whether the standalone `ridge`/`dt`/`knn` toggles are on. The toggles do not affect ensemble composition.

---

## License

Specify your license here (e.g. MIT, Apache‑2.0). The code is provided as‑is for benchmarking purposes.