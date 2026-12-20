# ============================================================
# ML.py — v4.0
# ============================================================
# WHAT CHANGED FROM v3:
#
#   v4 is a slimming pass. It keeps v3's registry/factory architecture,
#   variant system, and cross-validated scoring exactly as-is, and removes
#   the two subsystems that v3 added on top: the caching layer and the
#   runtime-estimation (probe) subsystem. All per-family hyperparameter
#   commentary and the v3 header change-log are also gone. No new model
#   families, no new variants, no behavioral changes to fitting or
#   scoring.
#
#   1. CACHING LAYER REMOVED — the whole persistence layer that v3 wired
#      into build_results is gone. That includes the imports functools,
#      hashlib, time, joblib; the config keys run.use_cache and
#      run.cache_dir; the constants USE_CACHE and CACHE_DIR; the functions
#      _get_cache_key and run_with_cache; and the side effect
#      os.makedirs(CACHE_DIR, exist_ok=True) at import time. Every variant
#      is now fitted fresh on every run — no .pkl results are written or
#      reloaded between runs.
#
#   2. RUNTIME-ESTIMATION / PROBE SUBSYSTEM REMOVED — the "estimate before
#      you commit" lever is gone. Removed: the config keys
#      run.estimate_runtime and run.probe_rows; the constants
#      ESTIMATE_RUNTIME and PROBE_ROWS; the COMPLEXITY_EXPONENT dict; the
#      functions _grid_size, _format_seconds, _probe_fit_seconds,
#      estimate_variant_runtime, print_runtime_estimates; the early return
#      in build_results (if ESTIMATE_RUNTIME: print_runtime_estimates(...);
#      return []); and the runtime_summary.txt output file (no longer
#      written).
#
#   3. EMBEDDED DOCUMENTATION REMOVED — the long v3 header comment block
#      (the "WHAT CHANGED FROM v2" note + the notes on small behavior
#      changes) and the per-family hyperparameter explanations attached to
#      every MODEL_REGISTRY / ENSEMBLE_REGISTRY entry
#      (e.g. "# n_estimators: number of trees…",
#      "# alpha: L2 regularization strength…") are gone. Roughly 30
#      families × several lines of comment each. Only functional code and
#      `#` section dividers remain.
#
#   4. INLINE FAILURE HANDLING MOVED INTO build_results — the only
#      structural addition. In v3 the try/except that produced a (failed)
#      placeholder result lived inside run_with_cache; in v4 it lives
#      directly in the build_results loop around run_variant(...). Same
#      behavior (a crashing family yields a (failed) entry instead of
#      aborting the run), but the indirection through the cache wrapper is
#      gone.
#
# A NOTE ON THE COMMENTS: v3 repeated the same hyperparameter explanations
# once per family in the registry. v4 removes them entirely rather than
# de-duplicating further. Nothing functional is lost — the estimator
# construction, param_grid values, and step names all still live in
# MODEL_REGISTRY / ENSEMBLE_REGISTRY. If you want the prose back, preserve
# the v3 header block as Change_log_v3.md in the repo.
#
# A NOTE ON SMALL BEHAVIOR CHANGES made while slimming:
#   - _DEFAULT_CONFIG['run'] is trimmed: v3 had use_cache, cache_dir,
#     estimate_runtime, probe_rows, test_size, random_state, cv_folds,
#     scoring; v4 has test_size, random_state, cv_folds, scoring only.
#   - build_results signature changed from build_results(file_path,
#     use_cache) to build_results(file_path).
#   - The __main__ call changed from build_results(FILE_PATH, USE_CACHE)
#     to build_results(FILE_PATH).
#   - Model invocation changed from functools.partial(run_variant, ...)
#     → run_with_cache(func, ...) to a direct
#     run_variant(file_path, family_key=..., variant=..., is_ensemble=...)
#     call inside try/except.
#   - File size shrank substantially; the file is dominated by comments in
#     v3 and by functional code in v4.
#   - Unchanged behaviorally from v3: MODEL_REGISTRY, ENSEMBLE_REGISTRY,
#     VARIANTS, _fresh, _preprocessing_steps, build_pipeline,
#     run_model_variant, build_ensemble_pipeline, _ensemble_param_grid,
#     run_ensemble_variant, run_variant, _iter_tasks, save_simple_results,
#     save_verbose_results, the GridSearchCV wrapper, logging setup, and
#     the warnings filters.
# ============================================================