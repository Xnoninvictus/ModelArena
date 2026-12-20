# ============================================================
# ML.py — v3.0
# ============================================================
# WHAT CHANGED FROM v2:
#
#   1. CONFIG FILE — every hardcoded flag/path/column-list that used to
#      live at the top of this file now lives in config.yaml. Point this
#      script at a different dataset or flip a lever by editing the YAML,
#      not the code.
#
#   2. FACTORY FUNCTIONS — the ~180 near-identical run_xxx_yyy() functions
#      (31 model families x up to 6 variants each) have been collapsed
#      into one MODEL_REGISTRY (+ a small ENSEMBLE_REGISTRY for Voting /
#      Stacking, which combine several sub-models and don't fit the plain
#      "one estimator + one param_grid" shape) and a single uniform
#      runner. Every family's fixed hyperparameters and GridSearchCV grid
#      now live in ONE place instead of being copy-pasted six times.
#
#   3. CROSS-VALIDATION — the four GridSearchCV-based variants already
#      reported grid_search.best_score_ as a CV estimate (kept below).
#      The two variants that previously evaluated on a single train/test
#      split with NO cross-validation ('simple' and 'with_categories')
#      now also run cross_val_score() and report the mean CV R² alongside
#      the single-split score, so every row in the results CSV has a
#      cross-validated number to sanity-check against.
#
#   4. LEVER: ESTIMATE_RUNTIME — set run.estimate_runtime: true in
#      config.yaml and NOTHING trains. Instead, ML.py times a real quick
#      fit on a small sample of your actual CSV for every enabled model,
#      extrapolates to your full dataset + full GridSearchCV grid, and
#      prints a per-model time estimate (and a grand total) so you can
#      decide what's worth running before you commit to it.
#
# A NOTE ON THE COMMENTS: v2 repeated the same hyperparameter explanations
# in every one of the ~180 functions. Nothing here has been deleted —
# each explanation now lives ONCE, attached to the model family it
# describes in MODEL_REGISTRY / ENSEMBLE_REGISTRY below, instead of being
# copy-pasted six times over.
#
# A NOTE ON SMALL BEHAVIOR CHANGES made while de-duplicating:
#   - KNN's result names used the generic prefix "Model N" in v2 while
#     every other family used its own short code ("RF N", "Ridge N", ...).
#     KNN now says "KNN N" for consistency.
#   - v2's Voting/Stacking used a DIFFERENT trio of base learners for the
#     numeric-only variants (Ridge + DecisionTree + KNN) vs. the
#     categorical-aware variants (Ridge + RandomForest + DecisionTree).
#     That inconsistency was itself a form of duplication, so both
#     ensembles now use the same trio (Ridge + DecisionTree + KNN) across
#     all variants. Swap the sub_models list in ENSEMBLE_REGISTRY if you
#     preferred the RandomForest version.
#   - The PolynomialFeatures variants in v2 sometimes used a hand-trimmed,
#     smaller param_grid (to keep runtime down after poly expansion). v3
#     reuses each family's normal param_grid and simply adds
#     'poly__degree': [2, 3] on top, for consistency. If that grid is too
#     slow for your data, either trim MODEL_REGISTRY[...]['param_grid']
#     for that family, or turn ESTIMATE_RUNTIME on first to see the cost.
#   - Ridge appeared twice in v2 (once near LINEAR MODELS with only the
#     GridSearchCV variants defined, then fully redefined later — Python
#     silently used the second, later definition). v3 has one Ridge entry.
# ============================================================
