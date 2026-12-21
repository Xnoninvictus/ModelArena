# ML.py — v6.0

WHAT CHANGED FROM v5:

  v6 is a one-change housekeeping pass. It leaves v5's additions intact —
  `metadata.yaml`, `_choose_version`, `_versioned_filename`, and the
  three-file lockstep trio all stay exactly as they were — and redirects
  every output file into a dedicated `Results/` subdirectory next to
  `ML.py`. Nothing in the config-loading layer, the registries, the
  pipelines, the fit/score logic, or the `__main__` block changed.

  1. RESULTS SUBDIRECTORY — every output now lives in `Results/`, not in cwd.
     Added (immediately after the warnings filters, before the logging setup):
       - `RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
         'Results')`
       - `os.makedirs(RESULTS_DIR, exist_ok=True)` — executed at import time,
         so the folder exists before any save function runs.

     Changed (four call sites, all prepending `RESULTS_DIR`):
       - `_choose_version()` now checks `os.path.exists(os.path.join(
         RESULTS_DIR, _versioned_filename(name, version)))` instead of the
         bare filename.
       - `save_simple_results` writes via `os.path.join(RESULTS_DIR,
         _versioned_filename(base_filename, version))`.
       - `save_verbose_results` writes via `os.path.join(RESULTS_DIR,
         _versioned_filename(base_filename, version))`.
       - `save_metadata` writes via `os.path.join(RESULTS_DIR,
         _versioned_filename(base_filename, version))`.

     Behavior:
       - The lockstep trio behavior is unchanged — same version computed,
         same suffix applied, same alignment — but the files land in
         `Results/simple_results*.csv`, `Results/verbose_results*.csv`,
         `Results/metadata*.yaml`.
       - The `print(...)` lines inside the three save functions now show the
         full path (`Results/simple_results.csv`) instead of just the filename.
       - Because `_choose_version` scans `RESULTS_DIR` (which exists by the
         time it runs, thanks to the import-time `makedirs`), pre-v6 outputs
         sitting in cwd are invisible to it — the first v6 run uses version 0
         inside `Results/` even if `simple_results.csv` already exists in cwd.

  No new model families, no new variants, no new config keys, and no
  behavioral changes to fitting, scoring, the registry, the pipeline
  builders, or the version-scanning logic. The change is strictly the
  destination directory of the three output files.

A NOTE ON `log.txt`: the logging call is still
`logging.basicConfig(filename='log.txt', ...)` — i.e. the log file is still
written relative to cwd, **not** moved into `Results/`. This is a discrepancy
with the three output files, which now all live in `Results/`. If the intent
was to keep every artifact in one place, change `filename='log.txt'` to
`filename=os.path.join(RESULTS_DIR, 'log.txt')`. As written, `log.txt` is
written to whatever the cwd is at import time, not next to `ML.py` and not
inside `Results/`.

A NOTE ON PRE-v6 OUTPUTS: because `_choose_version()` scans `Results/` and
not cwd, a directory that already contains `simple_results.csv` (and its
siblings) from a v4/v5 run will not be seen as "version 0 taken". The first
v6 run in that directory lands at `Results/simple_results.csv` (version 0
inside `Results/`) — the old cwd files are untouched and unshadowed. Two
consequences:
  - No file is ever overwritten, but the version counter restarts at 0
    inside `Results/`, independent of what's in cwd.
  - If you want the v6 files to sit next to the v5 files (rather than under
    `Results/`), delete the `os.makedirs` line and the `os.path.join(RESULTS_DIR,
    ...)` wrapper in `_choose_version` / the three save functions — but then
    the cwd scan from v5 is back, and any number of pre-v6 files can block
    the next free version.

A NOTE ON SMALL BEHAVIOR CHANGES made alongside the housekeeping:
  - `save_simple_results`, `save_verbose_results`, and `save_metadata`
    signatures are unchanged (`(results, version=0, base_filename=...)` and
    `(version=0, base_filename=...)` respectively) — the directory change is
    entirely internal.
  - `_versioned_filename` is unchanged (version 0 → base filename, version ≥ 1
    → `stem_N.ext`); only its callers changed, prepending `RESULTS_DIR`.
  - `_choose_version` logic is unchanged — smallest N where none of the three
    candidate files exist — but the candidate paths are now resolved inside
    `RESULTS_DIR`.
  - `save_metadata` payload is unchanged: `generated_at`, `target_col`,
    `numeric_cols`, `categorical_cols`, `file_path`, `run`, `models_enabled`,
    written with `yaml.safe_dump(..., sort_keys=False, default_flow_style=False)`.
  - `__main__` is unchanged — still `version = _choose_version()` followed by
    the three save calls.
  - Config layer is unchanged from v5: `CONFIG_PATH` is already anchored to
    the script directory, `load_config` already treats an empty `config.yaml`
    as `{}`, and the per-section merge against `_DEFAULT_CONFIG` is already
    in place. None of that moved in v6.
  - Unchanged behaviorally from v5: `MODEL_REGISTRY`, `ENSEMBLE_REGISTRY`,
    `VARIANTS`, `CATEGORICAL_VARIANTS`, `GRID_VARIANTS`, `VARIANT_NUMBER`,
    `VARIANT_DESCRIPTION`, `_fresh`, `_preprocessing_steps`,
    `build_pipeline`, `run_model_variant`, `build_ensemble_pipeline`,
    `_ensemble_param_grid`, `run_ensemble_variant`, `run_variant`,
    `_iter_tasks`, `build_results` (and its inline try/except failure
    handling), the `GridSearchCV` wrapper, and the warnings filters.
============================================================