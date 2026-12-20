# ============================================================
# ML.py — v2.0.0
# ============================================================
# WHAT CHANGED FROM v1:
#
#   1. CONFIG FILE — every hardcoded path, column-list, seed, split param,
#      CV fold, scoring metric, cache toggle, runtime-estimation toggle,
#      and per-family toggle that used to live at the top of ML_v1.ipynb
#      now lives in config.yaml. Point this script at a different dataset
#      or flip a lever by editing the YAML, not the code. The hardcoded
#      df[['x']] / df['y'] / ['x','label','color','batch'] assumptions
#      from v1 are gone.
#
#   2. UNIFIED MODEL REGISTRY — each family is now a declarative spec:
#      estimator, step name, base_kwargs, simple_kwargs, param_grid,
#      complexity, plus per-family flags (no_gridsearch, gridsearch_kwargs,
#      stringify_params). v1's ~54 hand-written run_<family>_<variant>
#      functions collapse into two generic runners (run_model_variant,
#      run_ensemble_variant). Adding a family is now ~10 lines of dict
#      instead of ~120 lines of copy-paste.
#
#   3. MODEL COVERAGE EXPANDED — v1 (as provided) had 9 families (KNN,
#      Linear/Ridge, RF, SVR, GBR, DT, XGB, ADA, HistGB) plus a duplicated
#      Ridge block under "Linear". v2 has 29 base families (adds
#      ElasticNet, MLP, ExtraTrees, Lasso, Huber, Bagging, GPR, SGD,
#      KernelRidge, BayesianRidge, TheilSen, RANSAC, OMP, ARD, Quantile,
#      PassiveAggressive, RadiusNeighbors, PLS, XGBRF) + 2 ensemble
#      families (VotingRegressor, StackingRegressor) with sub-model grids
#      and meta-estimator tuning.
#
#   4. ENSEMBLE SUPPORT — VotingRegressor with a weight grid and
#      StackingRegressor with a tuned Ridge meta-estimator, each with their
#      own composed parameter grids. v1 had no ensembles; v2 benchmarks
#      them on the same variants as base models.
#
#   5. LEVER: ESTIMATE_RUNTIME — set run.estimate_runtime: true in
#      config.yaml and NOTHING trains. Instead, an analytic cost model per
#      complexity class (COMPLEXITY_COST), hyperparameter scaling
#      (_hyperparam_multiplier), and a work-unit calibration persisted to
#      runtime_calibration.json are used to produce per-variant and
#      per-family totals (print_runtime_estimates), written out to
#      runtime_summary.txt. One small calibration fit per family on
#      calibration_rows rows lets you size a run on the full dataset
#      without touching it.
#
#   6. CACHING NOW WIRED IN — run_with_cache + _get_cache_key (label +
#      filename + mtime -> MD5) are actually invoked from build_results via
#      functools.partial, with cache files in cache_dir. v1 defined the
#      cache helpers but the shown cells never called them; v2 persists and
#      reloads every variant's result dict (.pkl) between runs.
#
#   7. CROSS-VALIDATION FOR NON-GRID VARIANTS — non-grid variants now also
#      report a mean CV score via cross_val_score(...) on a fresh pipeline.
#      Every row in verbose_results.csv has both a test R2_Score and a
#      CV_Score, so grid vs. simple variants are comparable on the same
#      footing.
#
#   8. STRUCTURED RESULT OUTPUT — save_simple_results (Index, Model,
#      R2_Score) and save_verbose_results (Model, Score, Features,
#      Best_Params, CV_Score, Prediction, Actual), both auto-versioned to
#      avoid overwriting. v1 only had print_simple_results to stdout; v2
#      writes machine-readable CSVs suitable for downstream analysis.
#
#   9. INFRASTRUCTURE — logging to log.txt; warnings filters for
#      Convergence/FitFailed/UserWarning; GridSearchCV wrapper defaulting
#      error_score='raise' and verbose=1; per-variant failure isolation in
#      build_results so a crashing family yields a (failed) entry instead
#      of aborting the run; _fresh() cloning estimator objects so shared
#      registry entries aren't mutated across variants; stringify_params
#      for GPR (kernel objects aren't JSON-friendly).
#
# A NOTE ON THE COMMENTS: v1 repeated the same hyperparameter explanations
# inside every hand-written run_* function. Nothing here has been deleted —
# each explanation now lives ONCE, attached to the model family it
# describes in MODEL_REGISTRY / ENSEMBLE_REGISTRY, instead of being
# copy-pasted across every variant.
#
# A NOTE ON SMALL BEHAVIOR CHANGES made while de-duplicating:
#   - Entry point changed from Jupyter notebook cells with manual execution
#     order to `python ML.py` + config.yaml.
#   - Data assumptions changed from hardcoded 'x', 'y', 'label', 'color',
#     'batch' to data.numeric_cols / categorical_cols / target_col.
#   - Split params changed from literals test_size=0.15, random_state=22
#     repeated in every function to being read from run.*.
#   - Preprocessing changed from inlined per function to
#     _preprocessing_steps() dispatch on 'plain' / 'categorical' / 'poly'.
#   - Grid params changed from duplicated per variant to spec['param_grid']
#     with f"{spec['step']}__{key}" namespacing.
#   - Variant identity changed from "function name = variant" to a VARIANTS
#     list + VARIANT_NUMBER / VARIANT_DESCRIPTION for names.
#   - Model list changed from implicit (functions present) to explicit,
#     toggleable via the models: block.
#   - Result naming changed from hand-written "KNN 1: Simple KNN (x)" to
#     generated from display + variant template.
#   - Per-family handwritten run_* functions (KNN, Linear/Ridge, RF, SVR,
#     GBR, DT, XGB, ADA, HistGB x 6 variants) were removed.
#   - print_simple_results (console printer) was replaced by CSV output.
#   - Hardcoded feature-name strings per function were partially removed.
#   - The unused duplicate run_ridge_* functions under the "LinearRegression"
#     header were removed (v1 had run_linear_simple,
#     run_linear_with_categories, then four run_ridge_* under the same
#     family).
# ============================================================