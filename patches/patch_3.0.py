import re
import os
import sys

# ----------------------------------------------------------------------
# Helper: read file with encoding fallback
# ----------------------------------------------------------------------
def read_file_with_fallback(filename):
    encodings = ['utf-8', 'cp1252', 'latin-1']
    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"Could not read {filename} with any of {encodings}")

# ----------------------------------------------------------------------
# Read the original file
# ----------------------------------------------------------------------
try:
    content = read_file_with_fallback('ML.py')
except FileNotFoundError:
    print("ML.py not found in current directory.")
    sys.exit(1)

# ------------------------------------------------------------------------
# 1. Unify feature variables: remove SIMPLE_NUMERIC and ADDITIONAL_NUMERIC,
#    rename CATEGORICAL_COLS to categorical_cols, create numeric_cols.
# ------------------------------------------------------------------------

# Replace SIMPLE_NUMERIC with numeric_cols (everywhere)
content = re.sub(r'\bSIMPLE_NUMERIC\b', 'numeric_cols', content)

# Replace CATEGORICAL_COLS with categorical_cols
content = re.sub(r'\bCATEGORICAL_COLS\b', 'categorical_cols', content)

# Remove ADDITIONAL_NUMERIC occurrences:
# 1) Remove '+ ADDITIONAL_NUMERIC' from list concatenations
content = re.sub(r'\s*\+\s*ADDITIONAL_NUMERIC\b', '', content)
# 2) Replace direct usage '[SIMPLE_NUMERIC[0], ADDITIONAL_NUMERIC[0]]' with 'numeric_cols'
content = re.sub(r'\[SIMPLE_NUMERIC\[0\],\s*ADDITIONAL_NUMERIC\[0\]\]', 'numeric_cols', content)
# 3) Remove the definition line of ADDITIONAL_NUMERIC (keep the comment line)
content = re.sub(r'^ADDITIONAL_NUMERIC\s*=\s*\[.*\]\s*#.*$\n?', '', content, flags=re.MULTILINE)

# Rename the configuration block: replace SIMPLE_NUMERIC definition with numeric_cols,
# and ensure we have both numeric_cols and categorical_cols.
config_pattern = r'# ============================================================\n# DATA CONFIGURATION — change these for a new dataset\n# ============================================================\nTARGET_COL = .*\nSIMPLE_NUMERIC = .*\nCATEGORICAL_COLS = .*\nADDITIONAL_NUMERIC = .*'
new_config = '''# ============================================================
# DATA CONFIGURATION — change these for a new dataset
# ============================================================
TARGET_COL = 'Maximum longevity (yrs)'
# Define numeric and categorical feature columns
numeric_cols = ['Adult weight (g)', 'Metabolic rate (W)']   # all numeric features
categorical_cols = ['Class', 'Order', 'Family']            # all categorical features
'''
content = re.sub(config_pattern, new_config, content, flags=re.DOTALL)

# ------------------------------------------------------------------------
# 2. Fix model toggles: add toggle-checking logic in build_results()
# ------------------------------------------------------------------------

# We will replace the entire build_results function with a new version
# that includes the toggle mapping and checks.

new_build_results = '''
# Helper to build results list conditionally
def build_results(file_path, use_cache):
    from collections import OrderedDict
    # Define all model functions with their requirements
    # Format: (func, requires_categories, requires_additional_numeric)
    model_specs = [
        
# ============================================================
# KNN MODELS
# ============================================================
# KNN Models
        (run_knn_simple, False, False),
        (run_knn_with_categories, True, False),
        (run_knn_gridsearch_simple, False, False),
        (run_knn_gridsearch_with_categories, True, False),
        (run_knn_polynomial_gridsearch, False, False),
        (run_knn_all_features_gridsearch, True, True),
        # Linear Models
        (run_linear_simple, False, False),
        (run_linear_with_categories, True, False),
        (run_ridge_gridsearch_simple, False, False),
        (run_ridge_gridsearch_with_categories, True, False),
        (run_ridge_polynomial_gridsearch, False, False),
        (run_ridge_all_features_gridsearch, True, True),
        # Random Forest Models
        (run_rf_simple, False, False),
        (run_rf_with_categories, True, False),
        (run_rf_gridsearch_simple, False, False),
        (run_rf_gridsearch_with_categories, True, False),
        (run_rf_polynomial_gridsearch, False, False),
        (run_rf_all_features_gridsearch, True, True),
        
# ============================================================
# SVR MODELS
# ============================================================
# SVR Models
        (run_svr_simple, False, False),
        (run_svr_with_categories, True, False),
        (run_svr_gridsearch_simple, False, False),
        (run_svr_gridsearch_with_categories, True, False),
        (run_svr_polynomial_gridsearch, False, False),
        (run_svr_all_features_gridsearch, True, True),
        # Gradient Boosting Models
        (run_gbr_simple, False, False),
        (run_gbr_with_categories, True, False),
        (run_gbr_gridsearch_simple, False, False),
        (run_gbr_gridsearch_with_categories, True, False),
        (run_gbr_polynomial_gridsearch, False, False),
        (run_gbr_all_features_gridsearch, True, True),
        # XGBoost Models
        (run_xgb_simple, False, False),
        (run_xgb_with_categories, True, False),
        (run_xgb_gridsearch_simple, False, False),
        (run_xgb_gridsearch_with_categories, True, False),
        (run_xgb_polynomial_gridsearch, False, False),
        (run_xgb_all_features_gridsearch, True, True),
        # Decision Tree Models
        (run_dt_simple, False, False),
        (run_dt_with_categories, True, False),
        (run_dt_gridsearch_simple, False, False),
        (run_dt_gridsearch_with_categories, True, False),
        (run_dt_polynomial_gridsearch, False, False),
        (run_dt_all_features_gridsearch, True, True),
        # AdaBoost Models
        (run_ada_simple, False, False),
        (run_ada_with_categories, True, False),
        (run_ada_gridsearch_simple, False, False),
        (run_ada_gridsearch_with_categories, True, False),
        (run_ada_polynomial_gridsearch, False, False),
        (run_ada_all_features_gridsearch, True, True),
        # HistGradientBoosting Models
        (run_histgb_simple, False, False),
        (run_histgb_with_categories, True, False),
        (run_histgb_gridsearch_simple, False, False),
        (run_histgb_gridsearch_with_categories, True, False),
        (run_histgb_polynomial_gridsearch, False, False),
        (run_histgb_all_features_gridsearch, True, True),
        # ElasticNet Models
        (run_en_simple, False, False),
        (run_en_with_categories, True, False),
        (run_en_gridsearch_simple, False, False),
        (run_en_gridsearch_with_categories, True, False),
        (run_en_polynomial_gridsearch, False, False),
        (run_en_all_features_gridsearch, True, True),
        # MLP Models
        (run_mlp_simple, False, False),
        (run_mlp_with_categories, True, False),
        (run_mlp_gridsearch_simple, False, False),
        (run_mlp_gridsearch_with_categories, True, False),
        (run_mlp_polynomial_gridsearch, False, False),
        (run_mlp_all_features_gridsearch, True, True),
        # ExtraTrees Models
        (run_et_simple, False, False),
        (run_et_with_categories, True, False),
        (run_et_gridsearch_simple, False, False),
        (run_et_gridsearch_with_categories, True, False),
        (run_et_polynomial_gridsearch, False, False),
        (run_et_all_features_gridsearch, True, True),
        # Lasso Models
        (run_lasso_simple, False, False),
        (run_lasso_with_categories, True, False),
        (run_lasso_gridsearch_simple, False, False),
        (run_lasso_gridsearch_with_categories, True, False),
        (run_lasso_polynomial_gridsearch, False, False),
        (run_lasso_all_features_gridsearch, True, True),
        # Huber Models
        (run_huber_simple, False, False),
        (run_huber_with_categories, True, False),
        (run_huber_gridsearch_simple, False, False),
        (run_huber_gridsearch_with_categories, True, False),
        (run_huber_polynomial_gridsearch, False, False),
        (run_huber_all_features_gridsearch, True, True),
        # Ridge Models
        (run_ridge_simple, False, False),
        (run_ridge_with_categories, True, False),
        (run_ridge_gridsearch_simple, False, False),
        (run_ridge_gridsearch_with_categories, True, False),
        (run_ridge_polynomial_gridsearch, False, False),
        (run_ridge_all_features_gridsearch, True, True),
        # Bagging Models
        (run_bagging_simple, False, False),
        (run_bagging_with_categories, True, False),
        (run_bagging_gridsearch_simple, False, False),
        (run_bagging_gridsearch_with_categories, True, False),
        (run_bagging_polynomial_gridsearch, False, False),
        (run_bagging_all_features_gridsearch, True, True),
        # Gaussian Process Models
        (run_gpr_simple, False, False),
        (run_gpr_with_categories, True, False),
        (run_gpr_gridsearch_simple, False, False),
        (run_gpr_gridsearch_with_categories, True, False),
        (run_gpr_polynomial_gridsearch, False, False),
        (run_gpr_all_features_gridsearch, True, True),
        # SGD Models
        (run_sgd_simple, False, False),
        (run_sgd_with_categories, True, False),
        (run_sgd_gridsearch_simple, False, False),
        (run_sgd_gridsearch_with_categories, True, False),
        (run_sgd_polynomial_gridsearch, False, False),
        (run_sgd_all_features_gridsearch, True, True),
        # KernelRidge Models
        (run_kr_simple, False, False),
        (run_kr_with_categories, True, False),
        (run_kr_gridsearch_simple, False, False),
        (run_kr_gridsearch_with_categories, True, False),
        (run_kr_polynomial_gridsearch, False, False),
        (run_kr_all_features_gridsearch, True, True),
        # BayesianRidge Models
        (run_br_simple, False, False),
        (run_br_with_categories, True, False),
        (run_br_gridsearch_simple, False, False),
        (run_br_gridsearch_with_categories, True, False),
        (run_br_polynomial_gridsearch, False, False),
        (run_br_all_features_gridsearch, True, True),
        # TheilSen Models
        (run_ts_simple, False, False),
        (run_ts_with_categories, True, False),
        (run_ts_gridsearch_simple, False, False),
        (run_ts_gridsearch_with_categories, True, False),
        (run_ts_polynomial_gridsearch, False, False),
        (run_ts_all_features_gridsearch, True, True),
        # RANSAC Models
        (run_ransac_simple, False, False),
        (run_ransac_with_categories, True, False),
        (run_ransac_gridsearch_simple, False, False),
        (run_ransac_gridsearch_with_categories, True, False),
        (run_ransac_polynomial_gridsearch, False, False),
        (run_ransac_all_features_gridsearch, True, True),
        # OMP Models
        (run_omp_simple, False, False),
        (run_omp_with_categories, True, False),
        (run_omp_gridsearch_simple, False, False),
        (run_omp_gridsearch_with_categories, True, False),
        (run_omp_polynomial_gridsearch, False, False),
        (run_omp_all_features_gridsearch, True, True),
        # ARD Models
        (run_ard_simple, False, False),
        (run_ard_with_categories, True, False),
        (run_ard_gridsearch_simple, False, False),
        (run_ard_gridsearch_with_categories, True, False),
        (run_ard_polynomial_gridsearch, False, False),
        (run_ard_all_features_gridsearch, True, True),
        # Quantile Models
        (run_qr_simple, False, False),
        (run_qr_with_categories, True, False),
        (run_qr_gridsearch_simple, False, False),
        (run_qr_gridsearch_with_categories, True, False),
        (run_qr_polynomial_gridsearch, False, False),
        (run_qr_all_features_gridsearch, True, True),
        # PassiveAggressive Models
        (run_par_simple, False, False),
        (run_par_with_categories, True, False),
        (run_par_gridsearch_simple, False, False),
        (run_par_gridsearch_with_categories, True, False),
        (run_par_polynomial_gridsearch, False, False),
        (run_par_all_features_gridsearch, True, True),
        # Voting Models
        (run_voting_simple, False, False),
        (run_voting_with_categories, True, False),
        (run_voting_gridsearch_simple, False, False),
        (run_voting_gridsearch_with_categories, True, False),
        (run_voting_polynomial_gridsearch, False, False),
        (run_voting_all_features_gridsearch, True, True),
        # Stacking Models
        (run_stacking_simple, False, False),
        (run_stacking_with_categories, True, False),
        (run_stacking_gridsearch_simple, False, False),
        (run_stacking_gridsearch_with_categories, True, False),
        (run_stacking_polynomial_gridsearch, False, False),
        (run_stacking_all_features_gridsearch, True, True),
        # RadiusNN Models
        (run_radiusnn_simple, False, False),
        (run_radiusnn_with_categories, True, False),
        (run_radiusnn_gridsearch_simple, False, False),
        (run_radiusnn_gridsearch_with_categories, True, False),
        (run_radiusnn_polynomial_gridsearch, False, False),
        (run_radiusnn_all_features_gridsearch, True, True),
        # PLS Models
        (run_pls_simple, False, False),
        (run_pls_with_categories, True, False),
        (run_pls_gridsearch_simple, False, False),
        (run_pls_gridsearch_with_categories, True, False),
        (run_pls_polynomial_gridsearch, False, False),
        (run_pls_all_features_gridsearch, True, True),
        # XGBRF Models
        (run_xgbrf_simple, False, False),
        (run_xgbrf_with_categories, True, False),
        (run_xgbrf_gridsearch_simple, False, False),
        (run_xgbrf_gridsearch_with_categories, True, False),
        (run_xgbrf_polynomial_gridsearch, False, False),
        (run_xgbrf_all_features_gridsearch, True, True),
    ]

    # Toggle mapping: function prefix -> toggle variable
    toggle_map = {
        'run_knn': RUN_KNN,
        'run_linear': RUN_LINEAR,
        'run_rf': RUN_RF,
        'run_svr': RUN_SVR,
        'run_gbr': RUN_GBR,
        'run_dt': RUN_DT,
        'run_xgb': RUN_XGB,
        'run_ada': RUN_ADA,
        'run_histgb': RUN_HISTGB,
        'run_en': RUN_EN,
        'run_mlp': RUN_MLP,
        'run_et': RUN_ET,
        'run_lasso': RUN_LASSO,
        'run_huber': RUN_HUBER,
        'run_ridge': RUN_RIDGE,
        'run_bagging': RUN_BAGGING,
        'run_gpr': RUN_GPR,
        'run_sgd': RUN_SGD,
        'run_kr': RUN_KR,
        'run_br': RUN_BR,
        'run_ts': RUN_TS,
        'run_ransac': RUN_RANSAC,
        'run_omp': RUN_OMP,
        'run_ard': RUN_ARD,
        'run_qr': RUN_QR,
        'run_par': RUN_PAR,
        'run_voting': RUN_VOTING,
        'run_stacking': RUN_STACKING,
        'run_radiusnn': RUN_RADIUSNN,
        'run_pls': RUN_PLS,
        'run_xgbrf': RUN_XGBRF
    }

    results = []
    for func, needs_cat, needs_add in model_specs:
        # Determine toggle
        toggle = None
        for prefix, flag in toggle_map.items():
            if func.__name__.startswith(prefix):
                toggle = flag
                break
        if toggle is not None and not toggle:
            print(f"Skipping {func.__name__} because toggle is False")
            continue
        if needs_cat and not categorical_cols:
            print(f"Skipping {func.__name__} because categorical_cols is empty")
            continue
        if needs_add and not numeric_cols:  # after removing ADDITIONAL_NUMERIC, we treat additional as all numeric
            print(f"Skipping {func.__name__} because numeric_cols is empty")
            continue
        results.append(run_with_cache(func, file_path, use_cache=use_cache))
    return results
'''

# Replace the build_results function from start to the line before 'if __name__'
lines = content.splitlines()
start_idx = None
end_idx = None
for i, line in enumerate(lines):
    if line.strip().startswith('def build_results('):
        start_idx = i
    if start_idx is not None and line.strip().startswith('if __name__ == "__main__":'):
        end_idx = i
        break
if start_idx is not None and end_idx is not None:
    # Replace from start_idx to end_idx-1 with new_build_results
    new_lines = lines[:start_idx] + new_build_results.splitlines() + lines[end_idx:]
    content = '\n'.join(new_lines)
else:
    print("Could not locate build_results function, manual check required.")

# ------------------------------------------------------------------------
# 3. Adjust model functions to use the new numeric_cols and categorical_cols
#    (the global replace already changed variable names, but we need to
#     ensure ColumnTransformer uses 'numeric_cols' not just first element)
# ------------------------------------------------------------------------

# In many ColumnTransformer definitions we have:
#   ('num', StandardScaler(), [numeric_cols[0]])   # only first numeric
# We want to scale ALL numeric columns, so replace with ('num', StandardScaler(), numeric_cols)
# Also for cases where we had two numeric columns: [numeric_cols[0], additional...] we already replaced.
content = re.sub(r'StandardScaler\(\),\s*\[numeric_cols\[0\]\]', 'StandardScaler(), numeric_cols', content)

# ------------------------------------------------------------------------
# Write the fixed file
# ------------------------------------------------------------------------
with open('ML_fixed.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed ML.py saved as ML_fixed.py. Please review and test.")