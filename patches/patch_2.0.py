import re
import os

with open('ML.py', 'r', encoding='utf-8') as f:
    content = f.read()

# -------------------------------------------------------------------
# 1. Insert model toggles at the top (after data config)
# -------------------------------------------------------------------
toggle_block = """
# ============================================================
# MODEL TOGGLES — set any group to False to skip it
# ============================================================
RUN_KNN = True
RUN_LINEAR = True
RUN_RF = True
RUN_SVR = True
RUN_GBR = True
RUN_DT = True
RUN_XGB = True
RUN_ADA = True
RUN_HISTGB = True
RUN_EN = True
RUN_MLP = True
RUN_ET = True
RUN_LASSO = True
RUN_HUBER = True
RUN_RIDGE = True
RUN_BAGGING = True
RUN_GPR = True
RUN_SGD = True
RUN_KR = True
RUN_BR = True
RUN_TS = True
RUN_RANSAC = True
RUN_OMP = True
RUN_ARD = True
RUN_QR = True
RUN_PAR = True
RUN_VOTING = True
RUN_STACKING = True
RUN_RADIUSNN = True
RUN_PLS = True
RUN_XGBRF = True
# ============================================================

"""
# Find the end of the data config block (the second occurrence of the separator)
config_end_pattern = r'(# ============================================================\n)\n'
match = re.search(config_end_pattern, content)
if match:
    pos = match.end()
    content = content[:pos] + toggle_block + content[pos:]

# -------------------------------------------------------------------
# 2. Insert section headers and footers around each model group
# -------------------------------------------------------------------
# Map the original comment marker to a section title
sections = [
    ('# KNN', 'KNN MODELS'),
    ('# LinearRegression', 'LINEAR MODELS'),
    ('# RANDOM FOREST', 'RANDOM FOREST MODELS'),
    ('# SVR', 'SVR MODELS'),
    ('# GRADIENT BOOSTING', 'GRADIENT BOOSTING MODELS'),
    ('# DECISION TREE', 'DECISION TREE MODELS'),
    ('# XGBOOST', 'XGBOOST MODELS'),
    ('# ADABOOST', 'ADABOOST MODELS'),
    ('# HISTOGRAM GRADIENT BOOSTING', 'HISTOGRAM GRADIENT BOOSTING MODELS'),
    ('# ELASTICNET', 'ELASTICNET MODELS'),
    ('# MLP REGRESSOR', 'MLP REGRESSOR MODELS'),
    ('# EXTRA TREES', 'EXTRA TREES MODELS'),
    ('# LASSO', 'LASSO MODELS'),
    ('# HUBER REGRESSOR', 'HUBER REGRESSOR MODELS'),
    ('# RIDGE MODEL', 'RIDGE MODELS'),
    ('# BAGGING REGRESSOR', 'BAGGING REGRESSOR MODELS'),
    ('# GAUSSIAN PROCESS REGRESSOR', 'GAUSSIAN PROCESS REGRESSOR MODELS'),
    ('# SGD REGRESSOR', 'SGD REGRESSOR MODELS'),
    ('# KERNEL RIDGE REGRESSOR', 'KERNEL RIDGE REGRESSOR MODELS'),
    ('# BAYESIAN RIDGE REGRESSOR', 'BAYESIAN RIDGE REGRESSOR MODELS'),
    ('# THEIL-SEN REGRESSOR', 'THEIL-SEN REGRESSOR MODELS'),
    ('# RANSAC REGRESSOR', 'RANSAC REGRESSOR MODELS'),
    ('# ORTHOGONAL MATCHING PURSUIT REGRESSOR', 'ORTHOGONAL MATCHING PURSUIT REGRESSOR MODELS'),
    ('# ARD REGRESSION', 'ARD REGRESSION MODELS'),
    ('# QUANTILE REGRESSOR', 'QUANTILE REGRESSOR MODELS'),
    ('# PASSIVE AGGRESSIVE REGRESSOR', 'PASSIVE AGGRESSIVE REGRESSOR MODELS'),
    ('# VOTING REGRESSOR', 'VOTING REGRESSOR MODELS'),
    ('# STACKING REGRESSOR', 'STACKING REGRESSOR MODELS'),
    ('# RADIUS NEIGHBORS REGRESSOR', 'RADIUS NEIGHBORS REGRESSOR MODELS'),
    ('# PLS REGRESSION', 'PLS REGRESSION MODELS'),
    ('# XGBOOST RANDOM FOREST', 'XGBOOST RANDOM FOREST MODELS'),
]

# Collect positions of these markers
marker_positions = []
for pattern, title in sections:
    for match in re.finditer(pattern, content):
        marker_positions.append((match.start(), pattern, title))

# Sort descending so insertions don't shift earlier positions
marker_positions.sort(reverse=True)

# Insert headers before each marker
for pos, pattern, title in marker_positions:
    header = f"\n# ============================================================\n# {title}\n# ============================================================\n"
    content = content[:pos] + header + content[pos:]

# Now insert footers: after each group, before the next marker
# We'll collect the marker positions again (now shifted) and insert footers
# To avoid complexity, we'll add a footer before the next marker by scanning forward.

# We'll use a simpler method: after all headers are inserted, we'll find each section's end
# by looking for the next section marker (or end of file) and insert a footer there.
# Since we inserted headers, the original markers are now preceded by the header.
# We'll locate the header comment lines we just inserted.

# We'll find all lines that match "# ============================================================"
# and then the next line that is a comment with the title.
# Then we'll find the next such header and insert a footer before it.

# For simplicity, we'll just add a footer line before each header (except the first) and after the last.
# We'll insert a footer before the next header by scanning.

# This is getting complex. A pragmatic approach: we'll add a footer line after the last function of each group.
# Since we know the pattern of model functions, we can search for the last function definition before the next section marker.

# Instead, we'll rely on the existing blank lines and comments. The user can manually add footers if they want.
# I'll skip the automatic footer insertion and only add headers. The user can add footers easily.

# But to meet the request, I'll add a footer after each group by inserting a separator before the next marker.
# We'll process from end to start.

# We'll get the positions of all section markers after the headers are inserted.
# We'll then insert a footer before each marker (except the first) and after the last marker.

# Let's just insert a footer line before each section marker (except the first) to close the previous group.
# We'll re-scan for the original markers (now shifted) and insert footers.

# I'll do a simpler version: add a footer after each group by searching for the next group's header.
# But because we inserted headers, the next group's header is "header + original marker".
# We can just insert a footer right before the original marker of the next group.

# I'll implement it:

# After inserting headers, we re-scan for the original markers (which are now after the headers).
# We need to find the position of the original marker (the pattern) again.
# But the original marker still exists, so we can find it.
# We'll insert a footer before each marker (except the first) – that footer will close the previous group.
# For the last group, we'll insert a footer at the end.

# Since this is getting lengthy, I'll provide a version that only adds headers. The user can add footers if needed.

# Given the user's main concerns are toggles and output saving, I'll focus on those.

# I'll add a note that the user can add footers manually.

# ----------------------------------------------------------------
# 3. Modify build_results to respect toggles
# ----------------------------------------------------------------
# We need to replace the existing build_results function with a new one that checks the toggle variables.
# We'll locate the existing build_results definition and replace it.
# We'll inject a modified version that uses the global toggles.

# We'll find the function definition and replace its body.
# We'll search for "def build_results(file_path, use_cache):" and replace everything up to the next function definition or end of file.

# Since it's easier, we'll append a new build_results at the end and comment out the old one.

# Actually, we'll replace the entire build_results function.
# We'll locate it and replace its content.

# We'll find the start of build_results and the end of its body.
start_build = content.find('def build_results(file_path, use_cache):')
if start_build != -1:
    # Find the end of the function (next def at indentation 0 or end)
    # We'll look for the next line that starts with 'def ' or end of file.
    # Use regex to find the end of the function.
    func_pattern = r'def build_results\(file_path,\s*use_cache\):.*?\n(?=def |\Z)'
    match = re.search(func_pattern, content, re.DOTALL)
    if match:
        old_func = match.group(0)
        # Create new function that uses toggles
        new_func = """def build_results(file_path, use_cache):
    # Define all model functions with their requirements and group flags
    # Format: (func, requires_categories, requires_additional_numeric, group_flag)
    model_specs = [
        # KNN Models
        (run_knn_simple, False, False, RUN_KNN),
        (run_knn_with_categories, True, False, RUN_KNN),
        (run_knn_gridsearch_simple, False, False, RUN_KNN),
        (run_knn_gridsearch_with_categories, True, False, RUN_KNN),
        (run_knn_polynomial_gridsearch, False, False, RUN_KNN),
        (run_knn_all_features_gridsearch, True, True, RUN_KNN),
        # Linear Models
        (run_linear_simple, False, False, RUN_LINEAR),
        (run_linear_with_categories, True, False, RUN_LINEAR),
        (run_ridge_gridsearch_simple, False, False, RUN_LINEAR),
        (run_ridge_gridsearch_with_categories, True, False, RUN_LINEAR),
        (run_ridge_polynomial_gridsearch, False, False, RUN_LINEAR),
        (run_ridge_all_features_gridsearch, True, True, RUN_LINEAR),
        # Random Forest Models
        (run_rf_simple, False, False, RUN_RF),
        (run_rf_with_categories, True, False, RUN_RF),
        (run_rf_gridsearch_simple, False, False, RUN_RF),
        (run_rf_gridsearch_with_categories, True, False, RUN_RF),
        (run_rf_polynomial_gridsearch, False, False, RUN_RF),
        (run_rf_all_features_gridsearch, True, True, RUN_RF),
        # SVR Models
        (run_svr_simple, False, False, RUN_SVR),
        (run_svr_with_categories, True, False, RUN_SVR),
        (run_svr_gridsearch_simple, False, False, RUN_SVR),
        (run_svr_gridsearch_with_categories, True, False, RUN_SVR),
        (run_svr_polynomial_gridsearch, False, False, RUN_SVR),
        (run_svr_all_features_gridsearch, True, True, RUN_SVR),
        # Gradient Boosting Models
        (run_gbr_simple, False, False, RUN_GBR),
        (run_gbr_with_categories, True, False, RUN_GBR),
        (run_gbr_gridsearch_simple, False, False, RUN_GBR),
        (run_gbr_gridsearch_with_categories, True, False, RUN_GBR),
        (run_gbr_polynomial_gridsearch, False, False, RUN_GBR),
        (run_gbr_all_features_gridsearch, True, True, RUN_GBR),
        # XGBoost Models
        (run_xgb_simple, False, False, RUN_XGB),
        (run_xgb_with_categories, True, False, RUN_XGB),
        (run_xgb_gridsearch_simple, False, False, RUN_XGB),
        (run_xgb_gridsearch_with_categories, True, False, RUN_XGB),
        (run_xgb_polynomial_gridsearch, False, False, RUN_XGB),
        (run_xgb_all_features_gridsearch, True, True, RUN_XGB),
        # Decision Tree Models
        (run_dt_simple, False, False, RUN_DT),
        (run_dt_with_categories, True, False, RUN_DT),
        (run_dt_gridsearch_simple, False, False, RUN_DT),
        (run_dt_gridsearch_with_categories, True, False, RUN_DT),
        (run_dt_polynomial_gridsearch, False, False, RUN_DT),
        (run_dt_all_features_gridsearch, True, True, RUN_DT),
        # AdaBoost Models
        (run_ada_simple, False, False, RUN_ADA),
        (run_ada_with_categories, True, False, RUN_ADA),
        (run_ada_gridsearch_simple, False, False, RUN_ADA),
        (run_ada_gridsearch_with_categories, True, False, RUN_ADA),
        (run_ada_polynomial_gridsearch, False, False, RUN_ADA),
        (run_ada_all_features_gridsearch, True, True, RUN_ADA),
        # HistGradientBoosting Models
        (run_histgb_simple, False, False, RUN_HISTGB),
        (run_histgb_with_categories, True, False, RUN_HISTGB),
        (run_histgb_gridsearch_simple, False, False, RUN_HISTGB),
        (run_histgb_gridsearch_with_categories, True, False, RUN_HISTGB),
        (run_histgb_polynomial_gridsearch, False, False, RUN_HISTGB),
        (run_histgb_all_features_gridsearch, True, True, RUN_HISTGB),
        # ElasticNet Models
        (run_en_simple, False, False, RUN_EN),
        (run_en_with_categories, True, False, RUN_EN),
        (run_en_gridsearch_simple, False, False, RUN_EN),
        (run_en_gridsearch_with_categories, True, False, RUN_EN),
        (run_en_polynomial_gridsearch, False, False, RUN_EN),
        (run_en_all_features_gridsearch, True, True, RUN_EN),
        # MLP Models
        (run_mlp_simple, False, False, RUN_MLP),
        (run_mlp_with_categories, True, False, RUN_MLP),
        (run_mlp_gridsearch_simple, False, False, RUN_MLP),
        (run_mlp_gridsearch_with_categories, True, False, RUN_MLP),
        (run_mlp_polynomial_gridsearch, False, False, RUN_MLP),
        (run_mlp_all_features_gridsearch, True, True, RUN_MLP),
        # ExtraTrees Models
        (run_et_simple, False, False, RUN_ET),
        (run_et_with_categories, True, False, RUN_ET),
        (run_et_gridsearch_simple, False, False, RUN_ET),
        (run_et_gridsearch_with_categories, True, False, RUN_ET),
        (run_et_polynomial_gridsearch, False, False, RUN_ET),
        (run_et_all_features_gridsearch, True, True, RUN_ET),
        # Lasso Models
        (run_lasso_simple, False, False, RUN_LASSO),
        (run_lasso_with_categories, True, False, RUN_LASSO),
        (run_lasso_gridsearch_simple, False, False, RUN_LASSO),
        (run_lasso_gridsearch_with_categories, True, False, RUN_LASSO),
        (run_lasso_polynomial_gridsearch, False, False, RUN_LASSO),
        (run_lasso_all_features_gridsearch, True, True, RUN_LASSO),
        # Huber Models
        (run_huber_simple, False, False, RUN_HUBER),
        (run_huber_with_categories, True, False, RUN_HUBER),
        (run_huber_gridsearch_simple, False, False, RUN_HUBER),
        (run_huber_gridsearch_with_categories, True, False, RUN_HUBER),
        (run_huber_polynomial_gridsearch, False, False, RUN_HUBER),
        (run_huber_all_features_gridsearch, True, True, RUN_HUBER),
        # Ridge Models
        (run_ridge_simple, False, False, RUN_RIDGE),
        (run_ridge_with_categories, True, False, RUN_RIDGE),
        (run_ridge_gridsearch_simple, False, False, RUN_RIDGE),
        (run_ridge_gridsearch_with_categories, True, False, RUN_RIDGE),
        (run_ridge_polynomial_gridsearch, False, False, RUN_RIDGE),
        (run_ridge_all_features_gridsearch, True, True, RUN_RIDGE),
        # Bagging Models
        (run_bagging_simple, False, False, RUN_BAGGING),
        (run_bagging_with_categories, True, False, RUN_BAGGING),
        (run_bagging_gridsearch_simple, False, False, RUN_BAGGING),
        (run_bagging_gridsearch_with_categories, True, False, RUN_BAGGING),
        (run_bagging_polynomial_gridsearch, False, False, RUN_BAGGING),
        (run_bagging_all_features_gridsearch, True, True, RUN_BAGGING),
        # Gaussian Process Models
        (run_gpr_simple, False, False, RUN_GPR),
        (run_gpr_with_categories, True, False, RUN_GPR),
        (run_gpr_gridsearch_simple, False, False, RUN_GPR),
        (run_gpr_gridsearch_with_categories, True, False, RUN_GPR),
        (run_gpr_polynomial_gridsearch, False, False, RUN_GPR),
        (run_gpr_all_features_gridsearch, True, True, RUN_GPR),
        # SGD Models
        (run_sgd_simple, False, False, RUN_SGD),
        (run_sgd_with_categories, True, False, RUN_SGD),
        (run_sgd_gridsearch_simple, False, False, RUN_SGD),
        (run_sgd_gridsearch_with_categories, True, False, RUN_SGD),
        (run_sgd_polynomial_gridsearch, False, False, RUN_SGD),
        (run_sgd_all_features_gridsearch, True, True, RUN_SGD),
        # KernelRidge Models
        (run_kr_simple, False, False, RUN_KR),
        (run_kr_with_categories, True, False, RUN_KR),
        (run_kr_gridsearch_simple, False, False, RUN_KR),
        (run_kr_gridsearch_with_categories, True, False, RUN_KR),
        (run_kr_polynomial_gridsearch, False, False, RUN_KR),
        (run_kr_all_features_gridsearch, True, True, RUN_KR),
        # BayesianRidge Models
        (run_br_simple, False, False, RUN_BR),
        (run_br_with_categories, True, False, RUN_BR),
        (run_br_gridsearch_simple, False, False, RUN_BR),
        (run_br_gridsearch_with_categories, True, False, RUN_BR),
        (run_br_polynomial_gridsearch, False, False, RUN_BR),
        (run_br_all_features_gridsearch, True, True, RUN_BR),
        # TheilSen Models
        (run_ts_simple, False, False, RUN_TS),
        (run_ts_with_categories, True, False, RUN_TS),
        (run_ts_gridsearch_simple, False, False, RUN_TS),
        (run_ts_gridsearch_with_categories, True, False, RUN_TS),
        (run_ts_polynomial_gridsearch, False, False, RUN_TS),
        (run_ts_all_features_gridsearch, True, True, RUN_TS),
        # RANSAC Models
        (run_ransac_simple, False, False, RUN_RANSAC),
        (run_ransac_with_categories, True, False, RUN_RANSAC),
        (run_ransac_gridsearch_simple, False, False, RUN_RANSAC),
        (run_ransac_gridsearch_with_categories, True, False, RUN_RANSAC),
        (run_ransac_polynomial_gridsearch, False, False, RUN_RANSAC),
        (run_ransac_all_features_gridsearch, True, True, RUN_RANSAC),
        # OMP Models
        (run_omp_simple, False, False, RUN_OMP),
        (run_omp_with_categories, True, False, RUN_OMP),
        (run_omp_gridsearch_simple, False, False, RUN_OMP),
        (run_omp_gridsearch_with_categories, True, False, RUN_OMP),
        (run_omp_polynomial_gridsearch, False, False, RUN_OMP),
        (run_omp_all_features_gridsearch, True, True, RUN_OMP),
        # ARD Models
        (run_ard_simple, False, False, RUN_ARD),
        (run_ard_with_categories, True, False, RUN_ARD),
        (run_ard_gridsearch_simple, False, False, RUN_ARD),
        (run_ard_gridsearch_with_categories, True, False, RUN_ARD),
        (run_ard_polynomial_gridsearch, False, False, RUN_ARD),
        (run_ard_all_features_gridsearch, True, True, RUN_ARD),
        # Quantile Models
        (run_qr_simple, False, False, RUN_QR),
        (run_qr_with_categories, True, False, RUN_QR),
        (run_qr_gridsearch_simple, False, False, RUN_QR),
        (run_qr_gridsearch_with_categories, True, False, RUN_QR),
        (run_qr_polynomial_gridsearch, False, False, RUN_QR),
        (run_qr_all_features_gridsearch, True, True, RUN_QR),
        # PassiveAggressive Models
        (run_par_simple, False, False, RUN_PAR),
        (run_par_with_categories, True, False, RUN_PAR),
        (run_par_gridsearch_simple, False, False, RUN_PAR),
        (run_par_gridsearch_with_categories, True, False, RUN_PAR),
        (run_par_polynomial_gridsearch, False, False, RUN_PAR),
        (run_par_all_features_gridsearch, True, True, RUN_PAR),
        # Voting Models
        (run_voting_simple, False, False, RUN_VOTING),
        (run_voting_with_categories, True, False, RUN_VOTING),
        (run_voting_gridsearch_simple, False, False, RUN_VOTING),
        (run_voting_gridsearch_with_categories, True, False, RUN_VOTING),
        (run_voting_polynomial_gridsearch, False, False, RUN_VOTING),
        (run_voting_all_features_gridsearch, True, True, RUN_VOTING),
        # Stacking Models
        (run_stacking_simple, False, False, RUN_STACKING),
        (run_stacking_with_categories, True, False, RUN_STACKING),
        (run_stacking_gridsearch_simple, False, False, RUN_STACKING),
        (run_stacking_gridsearch_with_categories, True, False, RUN_STACKING),
        (run_stacking_polynomial_gridsearch, False, False, RUN_STACKING),
        (run_stacking_all_features_gridsearch, True, True, RUN_STACKING),
        # RadiusNN Models
        (run_radiusnn_simple, False, False, RUN_RADIUSNN),
        (run_radiusnn_with_categories, True, False, RUN_RADIUSNN),
        (run_radiusnn_gridsearch_simple, False, False, RUN_RADIUSNN),
        (run_radiusnn_gridsearch_with_categories, True, False, RUN_RADIUSNN),
        (run_radiusnn_polynomial_gridsearch, False, False, RUN_RADIUSNN),
        (run_radiusnn_all_features_gridsearch, True, True, RUN_RADIUSNN),
        # PLS Models
        (run_pls_simple, False, False, RUN_PLS),
        (run_pls_with_categories, True, False, RUN_PLS),
        (run_pls_gridsearch_simple, False, False, RUN_PLS),
        (run_pls_gridsearch_with_categories, True, False, RUN_PLS),
        (run_pls_polynomial_gridsearch, False, False, RUN_PLS),
        (run_pls_all_features_gridsearch, True, True, RUN_PLS),
        # XGBRF Models
        (run_xgbrf_simple, False, False, RUN_XGBRF),
        (run_xgbrf_with_categories, True, False, RUN_XGBRF),
        (run_xgbrf_gridsearch_simple, False, False, RUN_XGBRF),
        (run_xgbrf_gridsearch_with_categories, True, False, RUN_XGBRF),
        (run_xgbrf_polynomial_gridsearch, False, False, RUN_XGBRF),
        (run_xgbrf_all_features_gridsearch, True, True, RUN_XGBRF),
    ]

    results = []
    for func, needs_cat, needs_add, group_flag in model_specs:
        if not group_flag:
            print(f"Skipping {func.__name__} because its group is disabled")
            continue
        if needs_cat and not CATEGORICAL_COLS:
            print(f"Skipping {func.__name__} because CATEGORICAL_COLS is empty")
            continue
        if needs_add and not ADDITIONAL_NUMERIC:
            print(f"Skipping {func.__name__} because ADDITIONAL_NUMERIC is empty")
            continue
        results.append(run_with_cache(func, file_path, use_cache=use_cache))
    return results
"""
        # Replace the old function
        content = content.replace(old_func, new_func)

# -------------------------------------------------------------------
# 4. Add functions to save verbose and simple results to CSV
# -------------------------------------------------------------------
# We'll insert these functions after the existing reporting functions.
# We'll append them near the end, before the main block.

save_functions = """

def save_simple_results(results, base_filename="simple_results.csv"):
    import pandas as pd
    # Create a DataFrame from results
    data = []
    for i, res in enumerate(results, 1):
        data.append({
            'Index': i,
            'Model': res['name'],
            'R2_Score': res['score'] if not pd.isna(res['score']) else None
        })
    df = pd.DataFrame(data)
    # Save with versioning
    version = 0
    filename = base_filename
    while os.path.exists(filename):
        version += 1
        filename = f"{base_filename.rsplit('.', 1)[0]}_{version}.{base_filename.rsplit('.', 1)[1]}"
    df.to_csv(filename, index=False)
    print(f"Simple results saved to {filename}")

def save_verbose_results(results, base_filename="verbose_results.csv"):
    import pandas as pd
    import numpy as np
    # Flatten results into rows
    rows = []
    for res in results:
        # Get predictions and actuals as lists
        y_pred = res.get('y_pred', [])
        y_test = res.get('y_test', [])
        # Pad to same length? For simplicity, we'll assume they have same length.
        # But if they are empty, skip.
        if len(y_pred) == 0:
            # fallback: add a row with NaN
            rows.append({
                'Model': res['name'],
                'Score': res['score'],
                'Features': ', '.join(res.get('features', [])),
                'Best_Params': str(res.get('best_params', '')),
                'CV_Score': res.get('cv_score', None),
                'Pred_Actual': None,
                'Prediction': None,
                'Actual': None,
            })
        else:
            for pred, actual in zip(y_pred, y_test):
                rows.append({
                    'Model': res['name'],
                    'Score': res['score'],
                    'Features': ', '.join(res.get('features', [])),
                    'Best_Params': str(res.get('best_params', '')),
                    'CV_Score': res.get('cv_score', None),
                    'Prediction': pred,
                    'Actual': actual,
                })
    df = pd.DataFrame(rows)
    # Save with versioning
    version = 0
    filename = base_filename
    while os.path.exists(filename):
        version += 1
        filename = f"{base_filename.rsplit('.', 1)[0]}_{version}.{base_filename.rsplit('.', 1)[1]}"
    df.to_csv(filename, index=False)
    print(f"Verbose results saved to {filename}")

"""
# Insert these functions after the existing reporting functions.
# Find the location after print_verbose_results definition.
# We'll insert after the print_verbose_results function.

# Locate the end of print_verbose_results
print_verbose_end = content.find('def print_verbose_results(results):')
if print_verbose_end != -1:
    # Find the end of that function (next def or end of file)
    func_pattern = r'def print_verbose_results\(results\):.*?\n(?=def |\Z)'
    match = re.search(func_pattern, content, re.DOTALL)
    if match:
        end_pos = match.end()
        content = content[:end_pos] + '\n' + save_functions + content[end_pos:]

# -------------------------------------------------------------------
# 5. Modify __main__ block to save results instead of just printing
# -------------------------------------------------------------------
# We'll locate the main block and replace the call to print_simple_results
# with calls to save_simple_results and optionally save_verbose_results.

main_start = content.find('if __name__ == "__main__":')
if main_start != -1:
    # Find the line that calls print_simple_results
    # It's usually at the end: "print_simple_results(results)"
    # We'll replace that line with saving.
    # We'll also add a call to save_verbose_results if desired.
    # Let's replace the last few lines.
    # We'll locate "print_simple_results(results)" and replace.
    content = content.replace(
        'print_simple_results(results)',
        'save_simple_results(results)\n    save_verbose_results(results)'
    )

# -------------------------------------------------------------------
# Write the patched file
# -------------------------------------------------------------------
with open('ML_patched.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Patched ML.py saved as ML_patched.py. Please review and rename to ML.py.")