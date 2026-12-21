# ModelArena — README

A configuration‑driven regression benchmarking harness that trains, tunes, and compares **30+ scikit‑learn / XGBoost regressors** and **two ensemble families** across six preprocessing and tuning variants, then writes reproducible CSV reports and a metadata document into a dedicated `Results/` directory.

---

## Table of Contents

1. [Purpose](#purpose)
2. [Repository Structure](#repository-structure)
3. [Quick Start](#quick-start)
4. [Dependencies](#dependencies)
5. [Version History & Why Each Change Happened](#version-history--why-each-change-happened)
6. [Applying ModelArena to Your Own Data](#applying-modelarena-to-your-own-data)
7. [Configuration — Variables You Can Change](#configuration--variables-you-can-change)
8. [Adding Models & Ensembles](#adding-models--ensembles)
9. [Code Walkthrough](#code-walkthrough)
10. [Projects Included](#projects-included)
11. [The `patches/` Folder](#the-patches-folder)
12. [Troubleshooting](#troubleshooting)
13. [Things to Improve](#things-to-improve)
14. [Known Limitations](#known-limitations)
15. [License](#license)

---

## Purpose

ModelArena is a **side‑by‑side benchmark tool for tabular regression**. Given a CSV, a target column, and lists of numeric/categorical features, it:

1. Sweeps every enabled model family through **six variants** (plain, categorical encoding, GridSearch, GridSearch + categorical, polynomial GridSearch, all‑features GridSearch).
2. Scores each configuration with `cross_val_score` and a held‑out test split (default `r2`).
3. Persists three lockstep‑versioned outputs into a `Results/` subdirectory — a compact summary CSV, a verbose per‑prediction CSV, and a `metadata.yaml` documenting the experiment — plus a rotating `log.txt` for failure diagnostics.

The intended use case is **model exploration and shortlisting**: rapidly find which algorithm + preprocessing combo performs best on your dataset before committing to a deeper, hand‑tuned study.

The repo also includes **two worked examples** (Diamond Price Prediction, Breast Cancer Wisconsin) that show how to apply the harness to real datasets, and a `patches/` folder with the auto‑generated Python scripts that produced the v5–v6 modifications.

---

## Repository Structure

```
ModelArena/
├── README.md                              ← you are here
├── Projects/
│   ├── Diamond_Price_Prediction/          # worked example #1
│   │   ├── README.md                      ← project-specific docs
│   │   ├── Data/                          # raw + cleaned data + preprocessing
│   │   └── Prediction/                    # ML_v6.py + config.yaml + Results/
│   └── Breast_Cancer_Wisconsin/           # worked example #2
│       ├── README.md                      ← project-specific docs
│       ├── Data/                          # original Wisconsin datasets
│       ├── Preprocessing/                 # preprocessing.py + df.csv
│       └── Prediction/                    # ML_v6.py + config.yaml + Results/
├── patches/                               # auto Python scripts that produced v5–v6
│   ├── patch_1.0
│   ├── patch_2.0
│   ├── patch_3.0
│   └── patch_4.0
├── v1/                                    # v1: Jupyter notebook, no config
│   └── ML_v1.ipynb                        # heavy, hard to read
├── v2/                                    # v2: refactored to registry + factory
│   └── ML_v2.py
├── v3/                                    # v3: first version with config.yaml
│   ├── ML_v3.py
│   ├── config.yaml
│   └── Changelog_v3.md
├── v4/                                    # v4: slimming pass (removed cache + probe)
│   ├── ML_v4.py
│   ├── config.yaml
│   └── Changelog_v4.md
├── v5/                                    # v5: metadata.yaml + lockstep versioning
│   ├── ML_v5.py
│   ├── config.yaml
│   └── Changelog_v5.md
└── v6/                                    # v6: Results/ subdirectory (CURRENT)
    ├── ML_v6.py
    ├── config.yaml
    ├── README.md                          ← detailed harness docs
    └── Changelog_v6.md
```

Each version folder contains its own `Changelog_vN.md`. The `Projects/` folder contains complete end‑to‑end examples using the current harness (`v6`).

---

## Quick Start

**Option A — try it on a worked example:**

```bash
cd Projects/Breast_Cancer_Wisconsin
# follow the project's README:
#   Preprocessing → Prediction → Results
```

**Option B — apply ModelArena to your own data:**

```bash
# 1. Copy the harness into your project
cp v6/ML_v6.py /path/to/your/project/
cp v6/config.yaml /path/to/your/project/

# 2. Edit config.yaml (see "Configuration" below)
#    - data.file_path
#    - data.target_col
#    - data.numeric_cols / data.categorical_cols
#    - models.<family>: true for the families you want to run

# 3. Run it
cd /path/to/your/project/
python ML_v6.py

# 4. Inspect the outputs
ls Results/   # simple_results.csv, verbose_results.csv, metadata.yaml
```

> **Full `config.yaml` reference, variant system, model registry, ensemble registry, and code walkthrough** live in `v6/README.md`. This README only covers the repository‑level view and the "why" behind the version history.

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `pandas` | ≥ 1.5 | CSV I/O, result aggregation |
| `numpy` | ≥ 1.23 | Numeric ops (implied) |
| `scikit-learn` | ≥ 1.2 | All base estimators, pipelines, GridSearchCV |
| `xgboost` | ≥ 1.7 | `XGBRegressor`, `XGBRFRegressor` |
| `pyyaml` | ≥ 6.0 | `config.yaml` parsing + `metadata.yaml` writing |

Install:

```bash
pip install pandas numpy scikit-learn xgboost pyyaml
```

No build step is required; each `ML_vN.py` is a single self‑contained module.

---

## Version History & Why Each Change Happened

The repo captures every iteration of the harness. Each version reflects a specific design decision worth understanding — the changes are not just features added, they're **lessons learned** from running the previous version.

### At a glance

| Version | Files | What it is | Why it exists |
|---|---|---|---|
| **v1** | `ML_v1.ipynb` | Jupyter notebook, ~54 hand‑written `run_<family>_<variant>` functions, no config, no ensembles | The original proof of concept |
| **v2** | `ML_v2.py` | Refactored: registry + generic runner, config extracted, ~20 families added, ensembles added, caching wired in, runtime estimation lever | Remove copy‑paste, make data/toggles configurable |
| **v3** | `ML_v3.py` + `config.yaml` | Factory functions collapse ~180 near‑identical functions, CV for non‑grid variants, improved runtime estimation | Reduce maintainability burden even further |
| **v4** | `ML_v4.py` + `config.yaml` | Slimming pass: caching removed, runtime estimation removed, embedded docs removed | Caching was **producing stale results**; complexity removed |
| **v5** | `ML_v5.py` + `config.yaml` | Added `metadata.yaml`, lockstep versioning across all three outputs | Prevent drift when one file is deleted; record provenance |
| **v6** (current) | `ML_v6.py` + `config.yaml` + `README.md` | Moved all outputs to `Results/` subdirectory | Clean separation of code and artifacts |

### v1 → v2: the refactoring pass

**What changed:** extracted every hardcoded path/column/seed/toggle to `config.yaml`; replaced ~54 hand‑written `run_*` functions with one `MODEL_REGISTRY` + two generic runners (`run_model_variant`, `run_ensemble_variant`); added ~20 new families (ElasticNet, MLP, ExtraTrees, Lasso, Huber, Bagging, GPR, SGD, KernelRidge, BayesianRidge, TheilSen, RANSAC, OMP, ARD, Quantile, PassiveAggressive, RadiusNeighbors, PLS, XGBRF); added two ensembles (`VotingRegressor`, `StackingRegressor`); added runtime estimation lever; **wired caching into `build_results`**; added CV for non‑grid variants; added structured CSV output.

**Why:** v1 was a Jupyter notebook — re‑runnable only by executing cells in the right order. Every hyperparameter explanation was copy‑pasted across every variant function (6× per family). Adding a new family meant ~120 lines of boilerplate. The data assumptions were hardcoded (`df[['x']]`, `df['y']`, `['x', 'label', 'color', 'batch']`), so it couldn't be pointed at a different dataset without editing the notebook.

### v2 → v3: the factory‑collapse pass

**What changed:** collapsed ~180 near‑identical `run_<family>_<variant>` functions into a single `MODEL_REGISTRY` + uniform runner. Added `cross_val_score` to the two variants that previously evaluated on a single train/test split with no CV. Improved runtime estimation: instead of an analytic cost model, v3 times a **real probe fit** on a small sample of your actual CSV per enabled model and extrapolates.

**Why:** v2's registry was already a big improvement, but the code was still bloated with near‑identical variant functions. v2's `run_ridge_*` functions existed twice under the same "LinearRegression" header, and Python silently used whichever came later. Also fixed: KNN result names said `"Model N"` while every other family said `"RF N"`, `"Ridge N"`, etc. — inconsistent. And the Voting/Stacking ensembles used **different** base learners for numeric vs categorical variants — itself a form of duplication.

Smaller fixes: Polynomial variants now use the full `param_grid` + `poly__degree ∈ {2, 3}` (v2 sometimes hand‑trimmed the grid per variant); Ridge duplicate entry removed.

### v3 → v4: the slimming pass (and why caching was removed)

**What changed:** removed the **entire caching layer** (`functools`, `hashlib`, `time`, `joblib` imports; `USE_CACHE` / `CACHE_DIR` constants; `_get_cache_key` / `run_with_cache` functions; the `os.makedirs(CACHE_DIR)` side effect). Removed the **runtime estimation subsystem** (`ESTIMATE_RUNTIME`, `PROBE_ROWS`, `COMPLEXITY_EXPONENT`, `_grid_size`, `_format_seconds`, `_probe_fit_seconds`, `estimate_variant_runtime`, `print_runtime_estimates`). Removed **embedded documentation** (the v3 header comment block + per‑family hyperparameter explanations attached to every registry entry). Inlined the failure handling directly into `build_results`.

**Why — the caching removal is the important lesson:**

v3's cache key was computed from **label + filename + mtime** (an MD5 of those three). But the cache key did **not** include the config. So if you changed a model's `param_grid`, or its `base_kwargs`, or its `simple_kwargs`, or the `run` section (`test_size`, `random_state`, `cv_folds`, `scoring`) — **without changing the input CSV file** — the cache returned the old `.pkl` result, which was computed under the previous config. The cache silently served **stale results for a different experiment**. This is obviously wrong — you changed the model config, you expect the results to change.

The cache was a source of silent errors. v4 removed it entirely rather than trying to fix the key (which would have required hashing the full spec, the pipeline, the split seed, the scoring, the variant list — every knob that affects results).

**Why — the runtime estimation removal:**

v3's improved probe‑based runtime estimator was better than v2's analytic cost model, but it added significant code for a lever most users only touched once. Once you have a shortlist of fast families, you rarely need the runtime estimate again. Removed for code clarity.

**Why — the documentation removal:**

v3 attached a hyperparameter explanation to every registry entry (~30 families × several lines each). That prose was necessary in v1 where it was attached to each variant function, but in v3 the prose was duplicated across variants. v4 removed it entirely rather than de‑duplicating further. If you want it back, it's preserved in `v3/Changelog_v3.md`.

### v4 → v5: metadata + lockstep versioning

**What changed:** added a **third output file per run** (`metadata.yaml`), documenting what was tested against what — target column, feature lists, run settings, input CSV path, enabled model families. Added **lockstep versioning** across all three outputs.

**Why — metadata:** without `metadata.yaml`, there was no machine‑readable record of *which features, target, split settings, and enabled families* produced a given `simple_results.csv`. When you had five `simple_results_*.csv` files and couldn't remember the differences, there was no way to join them back to their provenance. `metadata.yaml` is that join key.

**Why — lockstep versioning:** in v4, `save_simple_results` and `save_verbose_results` each scanned forward for their own next free version **independently**. If you deleted `verbose_results_1.csv` but kept `simple_results_1.csv`, the next run wrote `simple_results_2.csv` and `verbose_results_1.csv` — **the two files drifted apart**. v5 computes **one** version number via `_choose_version()` and applies it to all three save calls, so the trio always stays aligned:

```
simple_results.csv   ↔  verbose_results.csv   ↔  metadata.yaml
simple_results_1.csv ↔  verbose_results_1.csv ↔  metadata_1.yaml
simple_results_2.csv ↔  verbose_results_2.csv ↔  metadata_2.yaml
```

**No file is ever overwritten, and the trio always matches.**

### v5 → v6: `Results/` subdirectory (current version)

**What changed:** every output now lives in a `Results/` subdirectory next to `ML_v6.py` — `_choose_version()` and the three save functions all prepend `RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Results')`. `os.makedirs(RESULTS_DIR, exist_ok=True)` runs at import time.

**Why:** v5 wrote the three output files to the **current working directory** — mixed with the user's own files, configs, and data. Running `python /path/to/ML_v6.py` from a different cwd dumped results in the wrong place. v6 anchors everything to the script directory and creates a clean separation between code (in the version folder) and artifacts (in `Results/`).

**Consequence (documented in `Changelog_v6.md`):** because `_choose_version()` scans `Results/` and not cwd, pre‑v6 outputs sitting in cwd are invisible to it. The first v6 run always lands at version 0 inside `Results/` — old cwd files are untouched and unshadowed. The version counter **restarts at 0 inside `Results/`**, independent of what's in cwd. This is intentional: no file is overwritten, and every v6+ run gets a clean, aligned trio.

**What did NOT change:** `log.txt` is still written relative to cwd — not moved into `Results/`. See [Known Limitations](#known-limitations).

---

## Applying ModelArena to Your Own Data

### Minimal path

1. **Prepare your CSV.** It needs a numeric target column, at least one numeric feature column, and optionally categorical feature columns.
2. **Copy the harness.** `cp v6/ML_v6.py /your/project/` and `cp v6/config.yaml /your/project/`.
3. **Edit `config.yaml`:**
   ```yaml
   data:
     file_path: 'your_data.csv'          # resolved against cwd
     target_col: 'your_target'
     numeric_cols: ['col1', 'col2', 'col3']
     categorical_cols: []                 # or ['cat1', 'cat2']
   run:
     test_size: 0.15
     random_state: 22
     cv_folds: 5
     scoring: 'r2'
   models:
     knn: true
     linear: true
     ridge: true
     # ... flip toggles you want to true
   ```
4. **Run** `python ML_v6.py` from your project directory.
5. **Inspect** `Results/simple_results.csv`, `Results/verbose_results.csv`, `Results/metadata.yaml`.

### Realistic path — with preprocessing

Both worked examples (`Projects/Diamond_Price_Prediction/` and `Projects/Breast_Cancer_Wisconsin/`) show this two‑stage flow:

```
raw CSV ──► Preprocessing script ──► cleaned CSV ──► ML_v6.py ──► Results/
```

- **Diamond example** shows a rich preprocessing pipeline: ordinal encoding of grade columns, outlier removal with physically motivated ranges, feature engineering (`volume`, `length_width_ratio`, `depth_ratio`), VIF multicollinearity check, optional scaling, plus a printed config suggestion for `config.yaml`.
- **Breast Cancer example** shows a minimal preprocessing pipeline: strip whitespace, normalize `"?"` sentinels to NaN, drop incomplete rows. Plus a staged multi‑round benchmarking approach (different model families in different rounds, tracked via `metadata.yaml`).

Follow whichever pattern matches your data's complexity.

### Enabling more models

ModelArena ships with **30 single‑model families** and **2 ensemble families**, all controlled by boolean toggles in `config.yaml`'s `models:` block. Enable the fast ones first (`knn`, `linear`, `ridge`, `rf`, `svr`, `gbr`, `dt`, `xgb`, `ada`, `histgb`, `lasso`, `huber`, `sgd`, `kr`, `br`, `omp`, `ard`, `qr`, `par`, `radiusnn`, `pls`, `xgbrf`), then enable the heavier ones (`en`, `mlp`, `ts`, `ransac`, `voting`, `bagging`, `et`, `gpr`, `stacking`) once you have a shortlist.

Each toggle has a `#1`–`#4` comment indicating rough relative cost — see the *Time Taken Scale* in `v6/README.md`.

---

## Configuration — Variables You Can Change

`config.yaml` is the **only file you edit** to control ModelArena's behavior. Three top‑level sections:

### `data:` — what to train on

| Key | What it does | Typical edit |
|---|---|---|
| `file_path` | Path to the input CSV (resolved against **cwd**, not script dir) | Point at your dataset |
| `target_col` | The column to predict. Must be numeric. **Don't also list in `numeric_cols`** | Your target column name |
| `numeric_cols` | List of numeric feature columns. **Empty → every model is skipped** | List your numeric features |
| `categorical_cols` | List of categorical feature columns. Empty → categorical variants (2, 4, 6) are skipped | List your categoricals, or leave `[]` |

### `run:` — how to split and score

| Key | What it does | Common values |
|---|---|---|
| `test_size` | Train/test split fraction | `0.15`–`0.20` typical; never `0` or `1` |
| `random_state` | Seed for the split and CV folds | Any int; change it to test ranking stability |
| `cv_folds` | Folds used by GridSearchCV and cross_val_score | `5` typical; `3` for fast screening; `10` for reliable estimate |
| `scoring` | Metric used by GridSearchCV and reported as `R2_Score` | `'r2'`, `'neg_root_mean_squared_error'`, `'neg_mean_absolute_error'`, etc. |

### `models:` — which families to run

A flat map of family key → `true`/`false`. **Only `true` families run.** All 30 single‑model families + 2 ensembles are listed — flip the ones you want.

Full details, examples, and the complete family table live in `v6/README.md`.

---

## Adding Models & Ensembles

### Adding a single‑model family

1. **Add an entry to `MODEL_REGISTRY`** in `ML_v6.py`:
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
2. **Add `my_model: false #1` to `config.yaml`'s `models:` block.**
3. **Import the estimator** at the top of `ML_v6.py`.
4. **Flip the toggle to `true`** and run.

**Important:** the `step` value becomes the grid‑search prefix (`mym__alpha`) and the key in the fitted `Pipeline.named_steps`. Don't reuse an existing step name within the same pipeline.

### Adding an ensemble

Follow the `ENSEMBLE_REGISTRY` shape: `display`, `full_name`, `kind` (`'voting'` or `'stacking'`), `sub_models` (tuples of `(name, cls, base_kwargs, simple_kwargs, grid)`), plus either `weight_grid` (voting) or `meta_estimator` + `cv` (stacking). Add a matching toggle to `config.yaml`.

---

## Code Walkthrough

Full code walkthrough lives in `v6/README.md`. Repository‑level summary of the key abstractions:

### The registry pattern

`MODEL_REGISTRY` is a dict of family key → declarative spec:

```python
'ridge': {
    'display': 'Ridge', 'full_name': 'Ridge',
    'estimator': Ridge, 'step': 'ridge',
    'complexity': 'linear',
    'base_kwargs': {'random_state': 42},
    'simple_kwargs': {'alpha': 1.0},
    'param_grid': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
},
```

`ENSEMBLE_REGISTRY` follows the same shape but with `sub_models`, `weight_grid` / `meta_estimator` instead of `estimator` / `param_grid`.

### The variant system

Every enabled family is trained in **six variants** numbered 1–6:

| # | Key | Preprocessing | Tuning | Feature set |
|---|---|---|---|---|
| 1 | `simple` | `StandardScaler` | none | numeric only |
| 2 | `with_categories` | `ColumnTransformer`: scale numeric + `OneHotEncoder` | none | numeric + one‑hot |
| 3 | `gridsearch_simple` | `StandardScaler` | full `GridSearchCV` | numeric only |
| 4 | `gridsearch_with_categories` | scale + one‑hot | full `GridSearchCV` | numeric + one‑hot |
| 5 | `polynomial_gridsearch` | `PolynomialFeatures(degree=3)` + scale | `GridSearchCV` + `poly__degree ∈ {2, 3}` | polynomial expansion |
| 6 | `all_features_gridsearch` | scale + one‑hot | full `GridSearchCV` | numeric + one‑hot (every listed feature) |

Families with `no_gridsearch: True` (currently `linear`) skip variants 3–6.

### The runners

Two generic runners replace v1's ~54 hand‑written functions:

- `run_model_variant(spec, variant, filepath)` — for `MODEL_REGISTRY` entries
- `run_ensemble_variant(spec, variant, filepath)` — for `ENSEMBLE_REGISTRY` entries (sub‑models wrapped in their own mini‑pipelines)

Both build the pipeline, split, fit (with or without GridSearch), score, extract the feature list, and return a result dict.

### The output layer

Three lockstep‑versioned save functions:

- `save_simple_results(results, version)` — one row per (family, variant)
- `save_verbose_results(results, version)` — one row per test sample
- `save_metadata(version)` — YAML document recording the run

`_choose_version()` scans `Results/` for the smallest `N` where none of `simple_results_N.csv`, `verbose_results_N.csv`, `metadata_N.yaml` exist, then applies `N` to all three save calls. **No file is ever overwritten; the trio always matches.**

### The main loop

`build_results(file_path)` iterates `_iter_tasks()` (every family × every variant), filters by `RUN_TOGGLES` and column availability, calls `run_variant(...)` inside a `try/except`, and wraps failures in a `(failed)` result with `score = nan` so one crashing family doesn't abort the run. Failures are also logged to `log.txt`.

---

## Projects Included

### `Projects/Diamond_Price_Prediction/`

A **rich preprocessing** example:

- **Preprocessing** (`Data/Preprocessing.py`): ordinal encoding for `cut`/`color`/`clarity` grades, outlier handling with physically motivated ranges, feature engineering (`volume`, `length_width_ratio`, `depth_ratio`), VIF multicollinearity check, optional scaling, plus a printed config suggestion.
- **Benchmarking**: `knn` and `linear` enabled in `config.yaml` — a fast two‑family sanity check to establish the nonlinear‑vs‑linear gap.
- **Result**: `KNN 3` at `R² = 0.969` vs `Linear 1` at `R² = 0.902` — a ~7‑point gap that confirms the diamond price relationship is highly nonlinear.

See `Projects/Diamond_Price_Prediction/README.md` for the full project walkthrough.

### `Projects/Breast_Cancer_Wisconsin/`

A **minimal preprocessing + staged benchmarking** example:

- **Preprocessing** (`Preprocessing/preprocessing.py`): delimiter sniffing, whitespace normalization, `"?"` sentinel normalization, row‑level drop for incomplete rows.
- **Benchmarking**: three staged rounds, each enabling a different slice of the model registry — `knn`+`linear` (round 1), `rf`+`ridge`+`svr` (round 2), `ada`+`dt`+`gbr`+`histgb`+`xgb` (round 3). Each round lands at a new lockstep version (`_0`, `_1`, `_2`) and records its `models_enabled` in the corresponding `metadata_N.yaml`.
- **Scope**: deliberately narrow — only 2 of the 9 Wisconsin features (`Mitoses`, `Clump Thickness`) are used, and the binary `Class` is treated as a continuous regression target. This is a testbed for algorithmic differences, not an accuracy maximization exercise.
- **Result**: `DT 5` (DecisionTree + Polynomial + GridSearch) at `R² = 0.6828` — the best of the 10 tested families. All five top models use tree‑based algorithms.

See `Projects/Breast_Cancer_Wisconsin/README.md` for the full project walkthrough.

---

## The `patches/` Folder

`patches/` contains **four Python scripts** (`patch_1.0`–`patch_4.0`) that were used to produce modifications programmatically rather than by hand. These are change‑application scripts, not part of the harness itself — you don't need to run them to use any version of ModelArena. They're preserved for reproducibility: if you want to see exactly what a version transition changed, the corresponding patch shows it. The full narrative of each change lives in the matching `Changelog_vN.md`.

---

## Troubleshooting

### Repository‑level

| Symptom | Cause | Fix |
|---|---|---|
| Confused about which version to use | Each `vN/` folder is a snapshot of one iteration | For new work, use `v6/ML_v6.py`. Older versions are preserved for history. |
| `Changelog_vN.md` missing | Each version folder has its own changelog | Check `v3/`–`v6/` folders. v1 and v2 predate the changelog convention — their history is documented in `Changelog_v3.md`'s "WHAT CHANGED FROM v2" section. |
| Can't find `config.yaml` in v1 or v2 | Config was extracted in v3 | v1 and v2 hardcode their settings at the top of the file. The config file exists only from v3 onward. |
| Want to reproduce a specific historical run | Old versions have different output paths and metadata behavior | v4 writes to cwd, v5 to cwd + metadata, v6 to `Results/`. Match your `_choose_version()` expectations to the version. |

### Harness‑level

Full harness troubleshooting lives in `v6/README.md` — configuration errors, model failures, `GridSearchCV` behavior, `ConvergenceWarning` spam, `CV_Score` vs `Score` interpretation, and more. Common issues:

| Symptom | Fix |
|---|---|
| `WARNING: config.yaml not found` | Place `config.yaml` next to `ML_v6.py` |
| Every model prints `Skipping … numeric_cols is empty` | Fill in `data.numeric_cols` |
| All toggles false → no output file | Enable at least one `models.<family>: true` |
| A row shows `(failed)` in `simple_results.csv` | Check `log.txt` for the exception |
| `log.txt` written to cwd, not `Results/` | Intentional — see [Known Limitations](#known-limitations) |
| Results don't change after editing `config.yaml` | Config is read at import time — re‑run the script |

### Project‑specific

Each project README has its own troubleshooting section covering preprocessing pitfalls (missing value sentinels, outlier ranges, VIF drops, double‑scaling) and result interpretation (why R² is what it is, why GridSearch can hurt small‑feature models, why polynomial features help some families and hurt others).

---

## Things to Improve

Things that would make ModelArena better, ordered roughly by impact:

### High impact

1. **`log.txt` should move to `Results/`.** It is the one output still written to cwd. Change `logging.basicConfig(filename='log.txt', ...)` to `filename=os.path.join(RESULTS_DIR, 'log.txt')`. The directory exists by the time `logging.basicConfig` runs (its `makedirs` is executed earlier), so this is a one‑line fix.

2. **Feature labels in output are cosmetic.** `run_model_variant` / `run_ensemble_variant` use the placeholder `'Sample_size_scaled'` in the `Features` column, and `VARIANT_DESCRIPTION` hardcodes `(x, label, color, batch)` in model names — leftovers from the original dataset. The *actual* features used are whatever you configured in `numeric_cols` / `categorical_cols`. Fix: template `VARIANT_DESCRIPTION` from the config at import time.

3. **CSV is re‑read per variant.** Each variant call does its own `pd.read_csv`. On large datasets this is a significant I/O multiplier. Fix: cache the frame once per run and slice in‑memory. This was tried in v3 via a `.pkl` cache and removed in v4 for a different reason (stale cache results, not I/O). A read‑once‑per‑run approach is safe — it doesn't persist between runs.

4. **`cross_val_score` runs on untuned pipelines for non‑grid variants.** The CV score therefore reflects `simple_kwargs`, not the tuned config. That's deliberate, but it means `CV_Score` and `Score` are not directly comparable for grid variants. Fix: run CV on the tuned config too, or label the columns clearly (`Simple_CV_Score` vs `Tuned_CV_Score`).

5. **`error_score='raise'`** makes grid search fail fast instead of tolerating bad candidates. One bad combination can fail an entire variant — which is the intended behavior for this benchmark, but makes the harness less resilient. Fix: make this a `config.yaml` toggle (currently only the wrapper default).

### Medium impact

6. **No variant‑level parallelization.** Each `(family, variant)` task runs sequentially. Parallelism is confined to `n_jobs=-1` inside `GridSearchCV`. On multi‑core machines, sweeping variants in parallel would cut wall time significantly. Fix: `multiprocessing.Pool` at the `_iter_tasks` level.

7. **Ensembles ignore toggles.** `voting` and `stacking` build `ridge`, `dt`, and `knn` sub‑models regardless of whether the standalone `ridge`/`dt`/`knn` toggles are on. The toggles don't affect ensemble composition. Fix: allow ensembles to list their sub‑models' toggles as dependencies, or expose sub‑model selection in config.

8. **`all_features_gridsearch` vs `gridsearch_with_categories` are identical.** They share the same pipeline and grid; they differ only in the *reported* feature list. If you don't add "batch" or other identity columns later, they're redundant variants. Fix: collapse them, or make `all_features_gridsearch` actually include extra columns (e.g. from a new `identity_cols` config key).

9. **Classification is not supported.** ModelArena is a regression harness. The Breast Cancer example treats binary `Class` (2 vs 4) as a continuous target and evaluates with R². For proper classification you'd need a separate pipeline. Fix: add a `task: regression | classification` config key that swaps the estimator set, the scorer, and the save logic.

10. **`dropna` policy is hardcoded in preprocessing, not configurable from the harness.** Both worked examples' preprocessing scripts have their own `dropna(how="any")` behavior. ModelArena doesn't see the preprocessing step at all. Fix: a `Preprocessing` abstraction in the harness — `data.preprocessing: 'minimal' | 'rich' | None`.

### Smaller improvements

11. **Determinism is not strict.** Splits and `random_state` are fixed, but `MLPRegressor`, `GaussianProcessRegressor`, and `SGDRegressor` can vary slightly due to floating‑point non‑associativity and BLAS threading. Document `OMP_NUM_THREADS=1` as the strict reproducibility setting.

12. **The "Time Taken Scale" is a comment, not a config hint.** Each toggle has `#1`, `#2`, `#3`, `#4` in `config.yaml`, but nothing in the harness reads or prints these. Fix: add a `--estimate-runtime` flag that reads these hints and gives a rough total without fitting anything (lightweight, no probe, no cache).

13. **No test suite.** The v1–v6 history is undocumented by tests. Fix: pytest suite that runs a tiny synthetic dataset through each version and verifies `simple_results.csv` columns and `metadata.yaml` schema.

14. **Missing `requirements.txt`.** Dependencies are listed in the READMEs but not pinned. Fix: add `requirements.txt` at repo root.

15. **No unified install/usage for the examples.** The two projects in `Projects/` have their own folders, their own READMEs, and their own copies of `ML_v6.py`. That's fine for self‑contained examples but means version drift is possible. Fix: use a shared module or symlink.

16. **Pre‑v6 output collision risk.** Because `_choose_version()` scans `Results/`, a user who has `simple_results.csv` in cwd (from a v4/v5 run) and starts a v6 run gets `Results/simple_results.csv` at version 0 — no collision, but also no version continuity. Fix: either document it more prominently (it's already in `Changelog_v6.md`) or make `_choose_version()` also check cwd. The former is cleaner; the current behavior is arguably correct.

17. **The `patches/` scripts are opaque.** They're auto‑generated Python that modifies the codebase. Without documentation on what they expect (repo state, target files), running them out of order could break things. Fix: a `patches/README.md` that documents the expected state before each patch.

---

## Known Limitations

- **`log.txt` is still written to cwd, not `Results/`.** The three result files moved into `Results/` in v6; the log file did not. `logging.basicConfig(filename='log.txt', ...)` resolves relative to the current working directory. See [Things to Improve](#things-to-improve).
- **Pre‑v6 outputs in cwd are invisible to `_choose_version()`.** Because it scans `Results/`, a pre‑existing `simple_results.csv` in cwd does not count as "version 0 taken". The first v6 run writes `Results/simple_results.csv` and the old files are untouched and unshadowed.
- **Version counter is independent of cwd.** If you want the v6 files to sit next to old files rather than under `Results/`, delete the `os.makedirs` line and the `os.path.join(RESULTS_DIR, ...)` wrappers — but then the cwd scan from v5 is back.
- **Toggles only control standalone families.** The `voting` and `stacking` ensembles build `ridge`, `dt`, and `knn` sub‑models regardless of whether the standalone `ridge`/`dt`/`knn` toggles are on.
- **CSV is re‑read per variant** — no cross‑variant frame sharing. Multiplies I/O cost on large datasets.
- **`cross_val_score` runs on untuned pipelines** when the variant is not a grid variant — the CV score reflects `simple_kwargs`, not the tuned configuration.
- **`error_score='raise'`** makes grid search fail fast instead of tolerating bad candidates. One bad combination can fail an entire variant.
- **Feature labels are cosmetic** — `'Sample_size_scaled'` placeholder in `Features` column, `(x, label, color, batch)` hardcoded in variant descriptions. The actual features are from `config.yaml`.
- **No classification support** — ModelArena is regression‑only. The Breast Cancer example treats binary classification as regression.
- **`all_features_gridsearch` vs `gridsearch_with_categories`** are effectively identical — the "all features" variant currently only differs in reported feature list, not pipeline.
- **The `Projects/` folder contains copies of `ML_v6.py`** — each project has its own copy. If you edit `v6/ML_v6.py`, you need to re‑copy it into each project.
- **The `patches/` scripts are opaque** — no documentation on how to apply them or what state they expect.
- **No pinned requirements file** — the versions in this README are minimums, not pinned versions.

---

## License

hmm...

---

## Cross‑References

- **`v6/README.md`** — full harness documentation: config walkthrough, variant system, model registry, ensemble registry, code walkthrough, adding models, troubleshooting.
- **`Projects/Diamond_Price_Prediction/README.md`** — rich preprocessing walkthrough (ordinal encoding, outlier handling, feature engineering, VIF, scaling).
- **`Projects/Breast_Cancer_Wisconsin/README.md`** — minimal preprocessing walkthrough + staged multi‑round benchmarking, plus R² interpretation for binary targets treated as regression.
- **`v3/Changelog_v3.md`** — the v2 → v3 refactor.
- **`v4/Changelog_v4.md`** — the v3 → v4 slimming pass (caching removal rationale, runtime estimation removal, doc removal).
- **`v5/Changelog_v5.md`** — the v4 → v5 metadata + lockstep versioning.
- **`v6/Changelog_v6.md`** — the v5 → v6 `Results/` subdirectory change.
- **`patches/patch_N.0`** — the auto Python scripts that produced the v5–v6 modifications.
