# ============================================================
# ML.py — v5.0
# ============================================================
# WHAT CHANGED FROM v4:
#
#   v5 is an additive pass. It leaves v4's slimming intact — the registry/
#   factory architecture, variant system, cross-validated scoring, and the
#   removal of the caching and probe subsystems are all unchanged — and
#   adds one new output artifact plus a versioning change that ties the
#   three outputs together.
#
#   1. NEW THIRD OUTPUT FILE — metadata.yaml — every run now writes a
#      YAML file documenting what was tested against what: the target
#      column, the numeric and categorical feature lists, the run settings
#      (test_size, random_state, cv_folds, scoring), the input CSV path,
#      and the enabled model families. Filename is `metadata.yaml` on the
#      first run, `metadata_1.yaml` on the second, `metadata_2.yaml` on
#      the third, etc. YAML matches config.yaml — lists like numeric_cols
#      survive natively and the file is human-readable without a parser.
#      Added: `import datetime`; the function `save_metadata(version=0,
#      base_filename="metadata.yaml")`; and the `save_metadata(version=...)`
#      call in `__main__` alongside the two existing save calls.
#
#   2. LOCKSTEP VERSIONING ACROSS ALL THREE OUTPUTS — previously
#      `save_simple_results` and `save_verbose_results` each scanned for
#      their own next free version independently, so deleting one file
#      could drift the two apart (`simple_results_1.csv` next to
#      `verbose_results.csv`). v5 computes ONE version number for the
#      whole run and applies it to all three outputs, so the trio always
#      stays aligned:
#
#          simple_results.csv   ↔  verbose_results.csv   ↔  metadata.yaml
#          simple_results_1.csv ↔  verbose_results_1.csv ↔  metadata_1.yaml
#          simple_results_2.csv ↔  verbose_results_2.csv ↔  metadata_2.yaml
#
#      Added: `_versioned_filename(base_filename, version)` (returns
#      `base_filename` for version 0, `stem_N.ext` for N >= 1) and
#      `_choose_version()` (returns the smallest N >= 0 at which none of
#      simple_results_N.csv, verbose_results_N.csv, metadata_N.yaml
#      exists). `save_simple_results` and `save_verbose_results` now take
#      a `version=0` parameter and call `_versioned_filename` instead of
#      running their own while-loop; their per-function version-scanning
#      loops are gone. `__main__` calls `version = _choose_version()` once
#      and passes `version=version` to all three save functions.
#
#   3. `save_metadata` PAYLOAD — the YAML keys are: generated_at (ISO-8601
#      timestamp, seconds precision), target_col, numeric_cols,
#      categorical_cols, file_path, run (nested dict of test_size,
#      random_state, cv_folds, scoring), and models_enabled (sorted list
#      of family keys with toggle = true, derived from RUN_TOGGLES).
#      Written with `yaml.safe_dump(..., sort_keys=False,
#      default_flow_style=False)` so top-level key order is preserved and
#      lists render one-per-line. `generated_at` comes from
#      `datetime.datetime.now().isoformat(timespec='seconds')`; this is
#      the one new import v5 adds.
#
#   No new model families, no new variants, and no behavioral changes to
#   fitting, scoring, the registry, or the pipeline builders. The change
#   is strictly in the post-run output layer.
#
# A NOTE ON VERSIONING EDGE CASES: _choose_version() returns the smallest
# N where NONE of the three target files exist. Consequences:
#   - Fresh directory → version 0 → simple_results.csv, verbose_results.csv,
#     metadata.yaml.
#   - Previous run at version 0 → version 1 → _1 suffix across the board.
#   - Pre-v5 directory with simple_results.csv, _1, _2 and no metadata
#     files → version 3, because versions 0/1/2 are each "taken" by a
#     simple/verbose file even though no metadata exists for them. The
#     older runs simply won't have matching metadata (they predate v5);
#     the new run lands cleanly at _3 with its own trio.
#   - Partial deletion (e.g. verbose_results_1.csv gone but
#     simple_results_1.csv kept) → version 1 is still taken by the
#     surviving simple file, so the next run lands on version 2. No file
#     is ever overwritten, and the trio stays consistent.
#
# A NOTE ON SMALL BEHAVIOR CHANGES made alongside the addition:
#   - save_simple_results signature changed from save_simple_results(results,
#     base_filename="simple_results.csv") to save_simple_results(results,
#     version=0, base_filename="simple_results.csv"). Same for
#     save_verbose_results. Existing callers that pass only `results`
#     still work (version defaults to 0), but a caller that previously
#     relied on the function finding its own next-free version must now
#     pass `version=version` explicitly — which is what __main__ does.
#   - The version-scanning while-loop that lived inside
#     save_simple_results and the identical one inside save_verbose_results
#     are both removed; the logic is centralized in _choose_version +
#     _versioned_filename.
#   - __main__ changed from:
#         save_simple_results(results)
#         save_verbose_results(results)
#     to:
#         version = _choose_version()
#         save_simple_results(results, version=version)
#         save_verbose_results(results, version=version)
#         save_metadata(version=version)
#   - Compatibility with the separate CSV comment-header patch (if applied):
#     that patch routes the two CSV writers through
#     _write_csv_with_header(df, filename) instead of
#     df.to_csv(filename, index=False). Both patches coexist; the only
#     adjustment is keeping that one line in each save function while
#     adopting the v5 version/filename handling around it. The metadata
#     file is unaffected either way.
#   - Unchanged behaviorally from v4: MODEL_REGISTRY, ENSEMBLE_REGISTRY,
#     VARIANTS, _fresh, _preprocessing_steps, build_pipeline,
#     run_model_variant, build_ensemble_pipeline, _ensemble_param_grid,
#     run_ensemble_variant, run_variant, _iter_tasks, build_results (and
#     its inline try/except failure handling), the GridSearchCV wrapper,
#     logging setup, and the warnings filters.
# ============================================================