# CTRL + K, then, CTRL + 0 to collapse all
# CTRL + K, then, CTRL + J to expand all

import functools
import hashlib
import logging
import os
import time
import joblib
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import (
    AdaBoostRegressor, BaggingRegressor, ExtraTreesRegressor,
    GradientBoostingRegressor, HistGradientBoostingRegressor,
    RandomForestRegressor, StackingRegressor, VotingRegressor,
)
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (
    ARDRegression, BayesianRidge, ElasticNet, HuberRegressor, Lasso,
    LinearRegression, OrthogonalMatchingPursuit, PassiveAggressiveRegressor,
    QuantileRegressor, RANSACRegressor, Ridge, SGDRegressor,
    TheilSenRegressor,
)
from sklearn.model_selection import (
    GridSearchCV as _OriginalGridSearchCV, cross_val_score, train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor, XGBRFRegressor

import warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FitFailedWarning)
warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# LOGGING SETUP
# ============================================================
logging.basicConfig(
    filename='log.txt',
    filemode='a',          # append each run
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.captureWarnings(True)   # redirect warnings to log

# Override GridSearchCV to raise errors and be verbose, everywhere it's used below
# *: is any number of unnamed arguments passed will be stored in args variable, unamed means it doesn't hold a value yet, e.g , if GridSearchCV(pipeline, param_grid, cv=5), then args becomes (pipeline, param_grid).
# **: is any number of named arguments passed will be stored in kwargs variable, named means it does hold a value, like cv=5 over there
# then we return our gridsearch with our default values that we passed in.

def GridSearchCV(*args, **kwargs):
    kwargs.setdefault('error_score', 'raise')
    kwargs.setdefault('verbose', 1)
    return _OriginalGridSearchCV(*args, **kwargs)





# ============================================================
# CONFIG LOADING
# ============================================================


# __file__ is current directory
# abspath converts __file__ into an absolute path like C:\\Users\\Bob\\Projects\\ML.py'
# dirname, gets the directory name like C:\\Users\\Bob\\Projects
# os.path.join takes in two strings and joins them, in this case, e.g C:\\Users\\Bob\\Projects + config.yaml
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')

_DEFAULT_CONFIG = {
    'data': {
        'file_path': 'dp_cleaned.csv',
        'target_col': 'price',
        'numeric_cols': [],
        'categorical_cols': [],
    },
    'run': {
        'use_cache': False,
        'cache_dir': 'model_cache',
        'estimate_runtime': False,
        'probe_rows': 200,
        'test_size': 0.15,
        'random_state': 22,
        'cv_folds': 5,
        'scoring': 'r2',
    },
    'models': {},
}
# safe_load is used instead of load because it doesn't run any code, for safe measure.
# The ** (double-star) gets a copy from default config and stores it in merged
# .get, looks for dictionary and if empty it return {}, and ** is to get a copy of it.
def load_config(path=CONFIG_PATH):
    if os.path.exists(path):
        with open(path, 'r') as f:
            
            cfg = yaml.safe_load(f) or {}
    else:
        print(f"WARNING: {path} not found — using built-in defaults. "
              f"Copy config.yaml next to ML.py to control settings.")
        cfg = {}
    merged = {**_DEFAULT_CONFIG}
    for section in ('data', 'run', 'models'):
        merged[section] = {**_DEFAULT_CONFIG.get(section, {}), **cfg.get(section, {})}
    return merged


CONFIG = load_config()

# --------------- DATA CONFIGURATION — change these in config.yaml ----------------
# Go to config, to section, to variable
FILE_PATH = CONFIG['data']['file_path']
TARGET_COL = CONFIG['data']['target_col']
numeric_cols = list(CONFIG['data']['numeric_cols'])          # used in 'simple' models (numeric-only)
categorical_cols = list(CONFIG['data']['categorical_cols'])  # used in '..._with_categories' models


# --------------- RUN SETTINGS — change these in config.yaml ----------------
USE_CACHE = CONFIG['run']['use_cache']
CACHE_DIR = CONFIG['run']['cache_dir']
ESTIMATE_RUNTIME = CONFIG['run']['estimate_runtime']   # LEVER — see item 4 in the header note
PROBE_ROWS = CONFIG['run']['probe_rows']
TEST_SIZE = CONFIG['run']['test_size']
RANDOM_STATE = CONFIG['run']['random_state']
CV_FOLDS = CONFIG['run']['cv_folds']
SCORING = CONFIG['run']['scoring']

# --------------- MODEL TOGGLES — change these in config.yaml ----------------
RUN_TOGGLES = CONFIG['models']
# exist_ok=True: If the folder already exists, Python shows no error
os.makedirs(CACHE_DIR, exist_ok=True)


# ============================================================
# CACHING
# ============================================================
# os: Creates folders, checks if files exist
# hashlib: Creates unique IDs for each model run
# joblib: Saves/loads Python objects efficiently (better than pickle for NumPy arrays)

def _get_cache_key(label, filepath):
    # Gets the last modified time of your CSV file (e.g., 1734567890.123)
    mtime = os.path.getmtime(filepath)
    # Making a key, with a label (model + variant), data filename, and time
    # os.path.basename(filepath): Extracts just the filename
    # like: "run_knn_simple_xdraw1.csv_1734567890.123"
    key_str = f"{label}_{os.path.basename(filepath)}_{mtime}"
    # hashlib.md5(): Creates an MD5 hash object (128-bit hash)
    # key_str.encode(): Converts the string to bytes (required for hashing)
    # hexdigest: Converts the hash to a 32-character hexadecimal string
    return hashlib.md5(key_str.encode()).hexdigest()


# func(our model), filepath(our data), use_cache(our master switch)
# label: human-readable name used for the cache key + log messages. With the
# factory refactor, `func` is usually a functools.partial (no useful
# __name__), so we pass the label explicitly instead of reading func.__name__.
def run_with_cache(func, filepath, use_cache=True, label=None):
    label = label or getattr(func, '__name__', 'model')

    # cache path, where the cache will be saved
    cache_key = _get_cache_key(label, filepath)
    # os.path.join(): Joins components with the correct path separator, like "model_cache\\a1b2c3d4.pkl"
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.pkl")

    # If cache is enabled(use_cache=True) and the cache file exists then use joblib to load it
    if use_cache and os.path.exists(cache_path):
        print(f"Loading cached result for {label}...")
        return joblib.load(cache_path)

    # Otherwise, compute the result
    print(f"Computing {label} (saving to cache)...")

    # --- WRAPPED WITH TRY/EXCEPT ---
    try:
        result = func(filepath)
    except Exception as e:
        print(f"ERROR: {label} failed: {e}")
        logging.error(f"Model {label} failed: {e}")
        # Return a dummy result so the script can continue
        return {
            'name': f"{label} (failed)",
            'score': float('nan'),
            'y_pred': [],
            'y_test': [],
            'features': []
        }
    # ---------------------------------

    # if cache is enabled, joblib.dump() saves the Python object to a file
    if use_cache:
        joblib.dump(result, cache_path)
        print(f"   Saved to cache at {cache_path}")
    return result


# Here we use the results list in the main function at the end of the code

def save_simple_results(results, base_filename="simple_results.csv"):
    data = []
    # for each res (result), we get an index number (i), starting from 1 (default is 0), then we append to data
    for i, res in enumerate(results, 1):
        data.append({
            'Index': i,
            'Model': res['name'],
            # if the score is NAN, appened none
            'R2_Score': res['score'] if not pd.isna(res['score']) else None
        })
    df = pd.DataFrame(data)
    version = 0
    filename = base_filename
    # is simple_results.csv exists, then make another one and add version number, like simple_results1.csv
    while os.path.exists(filename):
        version += 1
        filename = f"{base_filename.rsplit('.', 1)[0]}_{version}.{base_filename.rsplit('.', 1)[1]}"
    # no indexing, since we already did that
    df.to_csv(filename, index=False)
    print(f"Simple results saved to {filename}")


# Here we use the results list in the main function at the end of the code
def save_verbose_results(results, base_filename="verbose_results.csv"):
    rows = []
    # for each results
    for res in results:
        # get y_pred and y_test, if not then empty
        y_pred = res.get('y_pred', [])
        y_test = res.get('y_test', [])
        # if y_pred doesn't exist
        if len(y_pred) == 0:
            # append these
            rows.append({
                'Model': res['name'],
                'Score': res['score'],
                'Features': ', '.join(res.get('features', [])),
                'Best_Params': str(res.get('best_params', '')),
                'CV_Score': res.get('cv_score', None),
                'Prediction': None,
                'Actual': None,
            })
        else:
            # zip(), pairs each prediction to its actual value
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
    version = 0
    filename = base_filename
    while os.path.exists(filename):
        version += 1
        filename = f"{base_filename.rsplit('.', 1)[0]}_{version}.{base_filename.rsplit('.', 1)[1]}"
    df.to_csv(filename, index=False)
    print(f"Verbose results saved to {filename}")


# ============================================================
# ITEM 2: MODEL REGISTRY + FACTORY 
# ============================================================
# display: used in simple results
# full_name: used in verbose
# base kwargs:  parameters that are always used regardless
# simple kwargs: used only in simple models (no gridsearch)
# param_grid: used only for gridsearch models
# complexity: only used for runtime estimate
# no_gridsearch: some models don't have tunable hyperparameters, so we set this to true
# gridsearch_kwargs: changing a parameter for gridsearch, that is set to something else for the simple run

MODEL_REGISTRY = {

    'knn': {
        'display': 'KNN', 'full_name': 'KNN', 'estimator': KNeighborsRegressor, 'step': 'knn',
        'complexity': 'neighbors',
        'base_kwargs': {},
        # n_neighbors: how many nearby points to average. weights: 'uniform' (equal
        # vote) vs 'distance' (closer points count more). p: 1=Manhattan, 2=Euclidean.
        'simple_kwargs': {'n_neighbors': 5},
        'param_grid': {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance'], 'p': [1, 2]},
    },

    'linear': {
        'display': 'Linear', 'full_name': 'LinearRegression', 'estimator': LinearRegression, 'step': 'lr',
        'complexity': 'linear',
        'base_kwargs': {}, 'simple_kwargs': {},
        'param_grid': None,  # plain OLS has no meaningful hyperparameters to grid-search
        'no_gridsearch': True,
    },

    'ridge': {
        'display': 'Ridge', 'full_name': 'Ridge', 'estimator': Ridge, 'step': 'ridge',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42},
        # alpha: L2 regularization strength — higher shrinks coefficients harder.
        'simple_kwargs': {'alpha': 1.0},
        'param_grid': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
    },

    'rf': {
        'display': 'RF', 'full_name': 'RandomForest', 'estimator': RandomForestRegressor, 'step': 'rf',
        'complexity': 'tree',
        'base_kwargs': {'verbose': 1, 'n_jobs': -1, 'random_state': 42},
        # n_estimators: number of trees. max_depth: how deep each tree can grow
        # (None = unlimited). min_samples_split: min samples needed to split a node.
        'simple_kwargs': {'n_estimators': 100},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20, 30], 'min_samples_split': [2, 5, 10]},
    },

    'svr': {
        'display': 'SVR', 'full_name': 'SVR', 'estimator': SVR, 'step': 'svr',
        'complexity': 'svm',
        # SVR requires scaling — StandardScaler is always in the pipeline below.
        'base_kwargs': {'kernel': 'rbf'},
        # C: regularization (higher = fit training data more closely). gamma: how far a
        # single point's influence reaches. epsilon: width of the "no penalty" tube.
        'simple_kwargs': {'C': 1.0, 'gamma': 'scale', 'epsilon': 0.1},
        'param_grid': {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1, 1], 'epsilon': [0.05, 0.1, 0.2]},
    },

    'gbr': {
        'display': 'GBR', 'full_name': 'GradientBoosting', 'estimator': GradientBoostingRegressor, 'step': 'gbr',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},
        # Trees are built sequentially, each correcting the previous ones' errors.
        # learning_rate shrinks each new tree's contribution (lower = needs more trees).
        'simple_kwargs': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        'param_grid': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.05, 0.1, 0.2],
                        'max_depth': [3, 5, 7], 'min_samples_split': [2, 5, 10]},
    },

    'dt': {
        'display': 'DT', 'full_name': 'DecisionTree', 'estimator': DecisionTreeRegressor, 'step': 'dt',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42}, 'simple_kwargs': {},
        # max_depth controls complexity/overfitting. min_samples_split / min_samples_leaf
        # set the smallest node sizes the tree is allowed to create.
        'param_grid': {'max_depth': [None, 5, 10, 15, 20], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]},
    },

    'xgb': {
        'display': 'XGB', 'full_name': 'XGBoost', 'estimator': XGBRegressor, 'step': 'xgb',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42, 'verbosity': 0},
        # subsample / colsample_bytree: fraction of rows/columns each tree is allowed to
        # see — withholding data forces the ensemble to generalize instead of memorize.
        'simple_kwargs': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        'param_grid': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.05, 0.1, 0.2],
                        'max_depth': [3, 5, 7], 'subsample': [0.8, 1.0], 'colsample_bytree': [0.8, 1.0]},
    },

    'ada': {
        'display': 'ADA', 'full_name': 'AdaBoost', 'estimator': AdaBoostRegressor, 'step': 'ada',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},
        # loss: how a weak learner's error is scored — 'linear' (absolute), 'square'
        # (squared), or 'exponential' (heavily punishes large errors).
        'simple_kwargs': {'n_estimators': 50, 'learning_rate': 1.0},
        'param_grid': {'n_estimators': [50, 100, 200], 'learning_rate': [0.5, 1.0, 1.5, 2.0],
                        'loss': ['linear', 'square', 'exponential']},
    },

    'histgb': {
        'display': 'HistGB', 'full_name': 'HistGradientBoosting', 'estimator': HistGradientBoostingRegressor, 'step': 'histgb',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},
        # sklearn's fast, LightGBM-style gradient boosting. l2_regularization penalizes
        # large leaf values; min_samples_leaf sets the smallest allowed leaf size.
        'simple_kwargs': {'max_iter': 100, 'learning_rate': 0.1, 'max_depth': 3},
        'param_grid': {'max_iter': [50, 100, 200], 'learning_rate': [0.05, 0.1, 0.2], 'max_depth': [3, 5, 7],
                        'l2_regularization': [0.0, 0.1, 1.0], 'min_samples_leaf': [10, 20, 50]},
    },

    'en': {
        'display': 'EN', 'full_name': 'ElasticNet', 'estimator': ElasticNet, 'step': 'en',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42},
        # l1_ratio mixes Lasso (1.0, sparse) and Ridge (0.0, smooth) penalties.
        'simple_kwargs': {'alpha': 1.0, 'l1_ratio': 0.5},
        'param_grid': {'alpha': [0.01, 0.1, 1.0, 10.0], 'l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]},
    },

    'mlp': {
        'display': 'MLP', 'full_name': 'MLP', 'estimator': MLPRegressor, 'step': 'mlp',
        'complexity': 'nn',
        # MLP requires scaling — StandardScaler is always in the pipeline below.
        'base_kwargs': {'random_state': 42},
        # hidden_layer_sizes: network architecture. alpha: L2 penalty on weights.
        # learning_rate_init: starting step size for gradient descent.
        'simple_kwargs': {'hidden_layer_sizes': (100,), 'activation': 'relu', 'alpha': 0.0001,
                           'learning_rate_init': 0.001, 'max_iter': 200},
        'gridsearch_kwargs': {'max_iter': 500},  # tuned runs get more iterations to converge across the grid
        'param_grid': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['relu', 'tanh'],
                        'alpha': [0.0001, 0.001, 0.01], 'learning_rate_init': [0.001, 0.01]},
    },

    'et': {
        'display': 'ET', 'full_name': 'ExtraTrees', 'estimator': ExtraTreesRegressor, 'step': 'et',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},
        # Like RandomForest but splits are chosen randomly rather than optimally —
        # usually faster and sometimes less prone to overfitting.
        'simple_kwargs': {'n_estimators': 100},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20, 30],
                        'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
                        'max_features': ['sqrt', 'log2', None]},
    },

    'lasso': {
        'display': 'Lasso', 'full_name': 'Lasso', 'estimator': Lasso, 'step': 'lasso',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42, 'max_iter': 10000},
        # alpha: how aggressively unimportant features get zeroed out.
        'simple_kwargs': {'alpha': 1.0},
        'param_grid': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0], 'selection': ['cyclic', 'random']},
    },

    'huber': {
        'display': 'Huber', 'full_name': 'Huber', 'estimator': HuberRegressor, 'step': 'huber',
        'complexity': 'linear',
        'base_kwargs': {'max_iter': 100},
        # epsilon: errors below this use squared loss, above it use absolute loss
        # (makes Huber more robust to outliers than plain least squares).
        'simple_kwargs': {'epsilon': 1.35, 'alpha': 0.0001},
        'param_grid': {'epsilon': [1.0, 1.35, 1.5, 2.0], 'alpha': [0.0001, 0.001, 0.01, 0.1]},
    },

    'bagging': {
        'display': 'Bag', 'full_name': 'Bagging', 'estimator': BaggingRegressor, 'step': 'bag',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42, 'estimator': DecisionTreeRegressor(random_state=42)},
        # Trains many copies of the base estimator on bootstrapped samples and averages
        # them. max_samples/max_features: fraction of rows/columns each copy sees.
        'simple_kwargs': {'n_estimators': 100, 'max_samples': 1.0, 'max_features': 1.0,
                           'bootstrap': True, 'bootstrap_features': False},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_samples': [0.5, 0.7, 1.0],
                        'max_features': [0.5, 0.7, 1.0], 'bootstrap': [True, False]},
    },

    'gpr': {
        'display': 'GPR', 'full_name': 'GaussianProcess', 'estimator': GaussianProcessRegressor, 'step': 'gpr',
        'complexity': 'gp',
        # GPR requires scaling — StandardScaler is always in the pipeline below.
        'base_kwargs': {'random_state': 42, 'n_restarts_optimizer': 5},
        # kernel: defines how "similar" two points are. alpha: noise/jitter added for
        # numerical stability. RBF is infinitely smooth; Matern allows sharper kinks.
        'simple_kwargs': {'kernel': 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0), 'alpha': 1e-10},
        'param_grid': {
            'kernel': [
                RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
                Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1.0),
                RBF(length_scale=0.5) + WhiteKernel(noise_level=0.5),
                Matern(length_scale=0.5, nu=2.5) + WhiteKernel(noise_level=0.5),
            ],
            'alpha': [1e-10, 1e-8, 1e-6],
        },
        'stringify_params': True,  # kernel objects aren't cleanly CSV-serializable as-is
    },

    'sgd': {
        'display': 'SGD', 'full_name': 'SGD', 'estimator': SGDRegressor, 'step': 'sgd',
        'complexity': 'linear',
        # SGD requires scaling — StandardScaler is always in the pipeline below.
        'base_kwargs': {'random_state': 42, 'max_iter': 1000, 'tol': 1e-3},
        # loss: 'squared_error' punishes large errors heavily; 'huber'/'epsilon_insensitive'
        # are more outlier-robust. learning_rate schedule controls how the step size evolves.
        'simple_kwargs': {'loss': 'squared_error', 'penalty': 'l2', 'alpha': 0.0001,
                           'learning_rate': 'invscaling', 'eta0': 0.01},
        'param_grid': {'loss': ['squared_error', 'huber', 'epsilon_insensitive'],
                        'penalty': ['l2', 'l1', 'elasticnet'], 'alpha': [0.0001, 0.001, 0.01, 0.1],
                        'learning_rate': ['constant', 'optimal', 'invscaling', 'adaptive']},
    },

    'kr': {
        'display': 'KR', 'full_name': 'KernelRidge', 'estimator': KernelRidge, 'step': 'kr',
        'complexity': 'kernel',
        'base_kwargs': {},
        # kernel: 'rbf' (smooth similarity by distance), 'poly' (feature interactions),
        # 'sigmoid' (shallow-neural-net-like). gamma: spread of the rbf/poly kernel.
        'simple_kwargs': {'kernel': 'rbf', 'alpha': 1.0, 'gamma': None},
        'param_grid': {'kernel': ['rbf', 'poly', 'sigmoid'], 'alpha': [0.01, 0.1, 1.0, 10.0],
                        'gamma': [None, 0.01, 0.1, 1.0, 10.0]},
    },

    'br': {
        'display': 'BR', 'full_name': 'BayesianRidge', 'estimator': BayesianRidge, 'step': 'br',
        'complexity': 'linear',
        'base_kwargs': {'max_iter': 300, 'tol': 1e-3},
        # alpha_1/alpha_2 and lambda_1/lambda_2 are Gamma-prior shape/rate parameters for
        # the noise and coefficient precisions. 1e-6 ≈ "let the data decide" (weak prior).
        'simple_kwargs': {'alpha_1': 1e-6, 'alpha_2': 1e-6, 'lambda_1': 1e-6, 'lambda_2': 1e-6, 'fit_intercept': True},
        'param_grid': {'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3], 'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
                        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3], 'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3]},
    },

    'ts': {
        'display': 'TS', 'full_name': 'TheilSen', 'estimator': TheilSenRegressor, 'step': 'ts',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42},
        # Fits many lines to random subsets and takes the median slope — robust to
        # outliers. n_subsamples: points per subset (None = automatic).
        'simple_kwargs': {'n_subsamples': None, 'max_iter': 300, 'tol': 1e-3},
        'param_grid': {'n_subsamples': [None, 10, 20, 50], 'max_iter': [300, 500, 1000], 'tol': [1e-4, 1e-3, 1e-2]},
    },

    'ransac': {
        'display': 'RANSAC', 'full_name': 'RANSAC', 'estimator': RANSACRegressor, 'step': 'ransac',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42, 'estimator': LinearRegression()},
        # min_samples: fraction of data used per random trial. residual_threshold: max
        # error for a point to count as an inlier. max_trials: how many random subsets to try.
        'simple_kwargs': {'min_samples': 0.5, 'residual_threshold': 5.0, 'max_trials': 100},
        'param_grid': {'min_samples': [0.5, 0.7, 0.9], 'residual_threshold': [1.0, 3.0, 5.0, 10.0],
                        'max_trials': [100, 200, 500]},
    },

    'omp': {
        'display': 'OMP', 'full_name': 'OMP', 'estimator': OrthogonalMatchingPursuit, 'step': 'omp',
        'complexity': 'linear',
        'base_kwargs': {'fit_intercept': True},
        # n_nonzero_coefs: target number of non-zero weights kept (sparsity level; None
        # = let the algorithm decide). tol: residual-norm stopping criterion.
        'simple_kwargs': {'n_nonzero_coefs': None, 'tol': 1e-4},
        'param_grid': {'n_nonzero_coefs': [1, 2, 3, 4, 5, None], 'tol': [1e-5, 1e-4, 1e-3, 1e-2]},
    },

    'ard': {
        'display': 'ARD', 'full_name': 'ARD', 'estimator': ARDRegression, 'step': 'ard',
        'complexity': 'linear',
        'base_kwargs': {'max_iter': 300, 'tol': 1e-3, 'fit_intercept': True},
        # Like BayesianRidge but can prune irrelevant features entirely (automatic
        # relevance determination). threshold_lambda: cutoff for pruning a feature.
        'simple_kwargs': {'alpha_1': 1e-6, 'alpha_2': 1e-6, 'lambda_1': 1e-6, 'lambda_2': 1e-6,
                           'compute_score': False, 'threshold_lambda': 1e4},
        'param_grid': {'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3], 'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
                        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3], 'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3],
                        'threshold_lambda': [1e4, 1e5]},
    },

    'qr': {
        'display': 'QR', 'full_name': 'QuantileRegressor', 'estimator': QuantileRegressor, 'step': 'qr',
        'complexity': 'linear',
        'base_kwargs': {'solver': 'highs', 'fit_intercept': True},
        # quantile: which point of the conditional distribution to predict (0.5 = median).
        'simple_kwargs': {'quantile': 0.5, 'alpha': 1.0},
        'param_grid': {'quantile': [0.25, 0.5, 0.75], 'alpha': [0.01, 0.1, 1.0, 10.0]},
    },

    'par': {
        'display': 'PAR', 'full_name': 'PassiveAggressive', 'estimator': PassiveAggressiveRegressor, 'step': 'par',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42, 'max_iter': 1000, 'tol': 1e-3},
        # C: how aggressively the model updates on misses. epsilon: error tolerance
        # before a point counts as a "miss" at all.
        'simple_kwargs': {'C': 1.0, 'epsilon': 0.1, 'fit_intercept': True, 'loss': 'epsilon_insensitive'},
        'param_grid': {'C': [0.01, 0.1, 1.0, 10.0], 'epsilon': [0.01, 0.1, 0.5, 1.0],
                        'loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']},
    },

    'radiusnn': {
        'display': 'RNN', 'full_name': 'RadiusNeighbors', 'estimator': RadiusNeighborsRegressor, 'step': 'rnn',
        'complexity': 'neighbors',
        'base_kwargs': {'algorithm': 'auto', 'leaf_size': 30, 'metric': 'minkowski'},
        # radius: how far out neighbors are considered (vs. KNN's fixed neighbor count).
        # weights: 'uniform' or 'distance'-weighted average of in-radius points.
        'simple_kwargs': {'radius': 2.0, 'weights': 'uniform', 'p': 2},
        'param_grid': {'radius': [0.5, 1.0, 1.5, 2.0, 5.0], 'weights': ['uniform', 'distance'], 'p': [1, 2]},
    },

    'pls': {
        'display': 'PLS', 'full_name': 'PLS', 'estimator': PLSRegression, 'step': 'pls',
        'complexity': 'linear',
        # scale=False because StandardScaler already scaled the data upstream.
        'base_kwargs': {'scale': False},
        # n_components: number of latent factors kept — more captures more variance
        # but risks overfitting.
        'simple_kwargs': {'n_components': 1, 'max_iter': 500, 'tol': 1e-6, 'copy': True},
        'param_grid': {'n_components': [1, 2, 3, 4], 'max_iter': [500, 1000], 'tol': [1e-6, 1e-5]},
    },

    'xgbrf': {
        'display': 'XGBRF', 'full_name': 'XGBRF', 'estimator': XGBRFRegressor, 'step': 'xgbrf',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42, 'verbosity': 0, 'n_jobs': -1},
        # A random-forest-style ensemble trained with XGBoost's engine. colsample_bynode:
        # fraction of features considered at each split (forces diverse trees).
        'simple_kwargs': {'n_estimators': 100, 'learning_rate': 0.3, 'max_depth': 6},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_depth': [4, 6, 8],
                        'learning_rate': [0.1, 0.3, 0.5], 'subsample': [0.8, 1.0], 'colsample_bynode': [0.8, 1.0]},
    },
}


# ============================================================
# ENSEMBLE REGISTRY — Voting & Stacking
# ============================================================

# models that use submodels, so their registry is seprate
# kind: can be voting or stacking, voting is average of democracy, while stacking is trusting some group
# sub_models: each submodel and their chosen parameters
# weight_grid: trying different voting weights
# cv: number of cross validation
# meta_estimator: final blender 
ENSEMBLE_REGISTRY = {
    'voting': {
        'display': 'Vote', 'full_name': 'Voting', 'kind': 'voting',
        # (sub-model key, estimator class, base_kwargs, simple_kwargs, tuned param_grid)
        'sub_models': [
            ('ridge', Ridge, {'random_state': 42}, {'alpha': 1.0}, {'alpha': [0.1, 1.0, 10.0]}),
            ('dt', DecisionTreeRegressor, {'random_state': 42}, {'max_depth': 5}, {'max_depth': [3, 5, 7]}),
            ('knn', KNeighborsRegressor, {}, {'n_neighbors': 5}, {'n_neighbors': [3, 5, 7]}),
        ],
        # weights: how much each sub-model's prediction counts toward the average.
        'weight_grid': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]],
    },
    'stacking': {
        'display': 'Stack', 'full_name': 'Stacking', 'kind': 'stacking',
        'sub_models': [
            ('ridge', Ridge, {'random_state': 42}, {'alpha': 1.0}, {'alpha': [0.1, 1.0, 10.0]}),
            ('dt', DecisionTreeRegressor, {'random_state': 42}, {'max_depth': 5}, {'max_depth': [3, 5, 7]}),
            ('knn', KNeighborsRegressor, {}, {'n_neighbors': 5}, {'n_neighbors': [3, 5, 7]}),
        ],
        # The meta-estimator learns how to combine the base predictions. It receives
        # predictions (an array), not the original features, so it only needs scaling.
        'meta_estimator': (Ridge, {'random_state': 42}, {'alpha': 1.0}, {'alpha': [0.1, 1.0, 10.0]}),
        'cv': 5,
    },
}


# ============================================================
# VARIANT DEFINITIONS — the 6 ways every model family gets run
# ============================================================

# naming 6 different variant of each model
VARIANTS = ['simple', 'with_categories', 'gridsearch_simple',
            'gridsearch_with_categories', 'polynomial_gridsearch', 'all_features_gridsearch']
CATEGORICAL_VARIANTS = {'with_categories', 'gridsearch_with_categories', 'all_features_gridsearch'}
GRID_VARIANTS = {'gridsearch_simple', 'gridsearch_with_categories', 'polynomial_gridsearch', 'all_features_gridsearch'}
# assign a number to each variant, simple:1, ...
VARIANT_NUMBER = {v: i + 1 for i, v in enumerate(VARIANTS)}
VARIANT_DESCRIPTION = {
    'simple': "Simple {full} (x)",
    'with_categories': "{full} + OneHotEncoder (x, label, color)",
    'gridsearch_simple': "{full} + GridSearchCV (x)",
    'gridsearch_with_categories': "{full} + GridSearchCV + OneHotEncoder (x, label, color)",
    'polynomial_gridsearch': "{full} + PolynomialFeatures + GridSearchCV (x, x\u00b2, x\u00b3)",
    'all_features_gridsearch': "{full} + All Features + GridSearchCV (x, label, color, batch)",
}

# getting a copy
def _fresh(kwargs):
    fresh = {}
    for k, v in kwargs.items():
        if hasattr(v, 'get_params') and hasattr(v, 'set_params'):
            fresh[k] = clone(v)
        else:
            fresh[k] = v
    return fresh

# Scaling the data
# 'plain' → StandardScaler
# 'categorical' → ColumnTransformer
# 'poly': degree of 3
def _preprocessing_steps(preprocessing):
    if preprocessing == 'poly':
        return [('poly', PolynomialFeatures(degree=3, include_bias=False)), ('scaler', StandardScaler())]
    if preprocessing == 'categorical':
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ])
        return [('preprocessor', preprocessor)]
    return [('scaler', StandardScaler())]  # 'plain'

# Creating a pipeline
def build_pipeline(spec, preprocessing, tuned):
    # we get the scaler
    steps = _preprocessing_steps(preprocessing)
    # get a copy of a base argument
    kwargs = _fresh(spec['base_kwargs'])
    # if tuned: adds gridsearch_kwargs , else simple_kwargs
    if tuned:
        kwargs.update(_fresh(spec.get('gridsearch_kwargs', {})))
    else:
        kwargs.update(_fresh(spec.get('simple_kwargs', {})))
    # we put it all together and return
    steps.append((spec['step'], spec['estimator'](**kwargs)))
    return Pipeline(steps)

# Used only for runtime estimation
def _grid_size(param_grid, extra_options=1):
    size = extra_options
    for values in param_grid.values():
        size *= len(values)
    return size


def run_model_variant(spec, variant, filepath):
    use_cat = variant in CATEGORICAL_VARIANTS
    use_poly = variant == 'polynomial_gridsearch'
    use_grid = variant in GRID_VARIANTS
    preprocessing = 'poly' if use_poly else ('categorical' if use_cat else 'plain')

    df = pd.read_csv(filepath)
    cols = (numeric_cols + categorical_cols) if use_cat else numeric_cols
    X = df[cols]
    y = df[TARGET_COL]

    # test_size / random_state come from config.yaml (run.test_size / run.random_state)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    pipeline = build_pipeline(spec, preprocessing, tuned=use_grid)
    extra = {}

    if use_grid:
        param_grid = {f"{spec['step']}__{k}": v for k, v in spec['param_grid'].items()}
        if use_poly:
            param_grid['poly__degree'] = [2, 3]
        # cv folds / scoring metric come from config.yaml (run.cv_folds / run.scoring)
        grid_search = GridSearchCV(pipeline, param_grid, cv=CV_FOLDS, scoring=SCORING, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        fitted = grid_search.best_estimator_
        score = fitted.score(X_test, y_test)
        y_pred = fitted.predict(X_test)
        best_params = grid_search.best_params_
        extra['best_params'] = str(best_params) if spec.get('stringify_params') else best_params
        extra['cv_score'] = grid_search.best_score_
    else:
        pipeline.fit(X_train, y_train)
        fitted = pipeline
        score = fitted.score(X_test, y_test)
        y_pred = fitted.predict(X_test)
        # ITEM 3: 'simple' and 'with_categories' had no cross-validation at all in v1 —
        # add cross_val_score on the training split so every result row has a CV number.
        cv_scores = cross_val_score(build_pipeline(spec, preprocessing, tuned=False),
                                     X_train, y_train, cv=CV_FOLDS, scoring=SCORING)
        extra['cv_score'] = cv_scores.mean()

    if preprocessing == 'categorical':
        cat_features = fitted.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
        features = (list(numeric_cols) + list(cat_features)) if variant == 'all_features_gridsearch' \
            else (['Sample_size_scaled'] + list(cat_features))
    elif preprocessing == 'poly':
        features = ['Sample_size_scaled', 'x\u00b2_scaled', 'x\u00b3_scaled']
    else:
        features = ['Sample_size_scaled']

    name = f"{spec['display']} {VARIANT_NUMBER[variant]}: {VARIANT_DESCRIPTION[variant].format(full=spec['full_name'])}"
    return {'name': name, 'score': score, 'y_pred': y_pred, 'y_test': y_test, 'features': features, **extra}


def build_ensemble_pipeline(spec, preprocessing, tuned):
    """Factory for Voting/Stacking: builds one sub-pipeline per base learner (each
    with its own copy of the preprocessing steps) and combines them."""
    sub_pipelines = []
    for sub_name, cls, base_kwargs, simple_kwargs, _grid in spec['sub_models']:
        steps = _preprocessing_steps(preprocessing) if preprocessing != 'poly' else \
            [('preprocessor', Pipeline([('poly', PolynomialFeatures(degree=3, include_bias=False)),
                                         ('scaler', StandardScaler())]))]
        kwargs = _fresh(base_kwargs)
        if not tuned:
            kwargs.update(_fresh(simple_kwargs))
        steps.append((sub_name, cls(**kwargs)))
        sub_pipelines.append((sub_name, Pipeline(steps)))

    if spec['kind'] == 'voting':
        return VotingRegressor(sub_pipelines)

    meta_cls, meta_base, meta_simple, _meta_grid = spec['meta_estimator']
    meta_kwargs = _fresh(meta_base)
    if not tuned:
        meta_kwargs.update(_fresh(meta_simple))
    meta_pipeline = Pipeline([('scaler', StandardScaler()), ('meta', meta_cls(**meta_kwargs))])
    return StackingRegressor(estimators=sub_pipelines, final_estimator=meta_pipeline, cv=spec.get('cv', 5))


def _ensemble_param_grid(spec, preprocessing):
    param_grid = {}
    for sub_name, _cls, _base, _simple, grid in spec['sub_models']:
        for k, v in grid.items():
            param_grid[f'{sub_name}__{sub_name}__{k}'] = v
        if preprocessing == 'poly':
            param_grid[f'{sub_name}__preprocessor__poly__degree'] = [2, 3]
    if spec['kind'] == 'voting':
        param_grid['weights'] = spec['weight_grid']
    else:
        _meta_cls, _meta_base, _meta_simple, meta_grid = spec['meta_estimator']
        for k, v in meta_grid.items():
            param_grid[f'final_estimator__meta__{k}'] = v
    return param_grid


def run_ensemble_variant(spec, variant, filepath):
    """The uniform runner for Voting/Stacking (item 2's ensemble counterpart)."""
    use_cat = variant in CATEGORICAL_VARIANTS
    use_poly = variant == 'polynomial_gridsearch'
    use_grid = variant in GRID_VARIANTS
    preprocessing = 'poly' if use_poly else ('categorical' if use_cat else 'plain')

    df = pd.read_csv(filepath)
    cols = (numeric_cols + categorical_cols) if use_cat else numeric_cols
    X = df[cols]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    pipeline = build_ensemble_pipeline(spec, preprocessing, tuned=use_grid)
    extra = {}

    if use_grid:
        param_grid = _ensemble_param_grid(spec, preprocessing)
        grid_search = GridSearchCV(pipeline, param_grid, cv=CV_FOLDS, scoring=SCORING, n_jobs=-1)
        grid_search.fit(X_train, y_train)
        fitted = grid_search.best_estimator_
        score = fitted.score(X_test, y_test)
        y_pred = fitted.predict(X_test)
        extra['best_params'] = grid_search.best_params_
        extra['cv_score'] = grid_search.best_score_
    else:
        pipeline.fit(X_train, y_train)
        fitted = pipeline
        score = fitted.score(X_test, y_test)
        y_pred = fitted.predict(X_test)
        # ITEM 3: cross-validated score for the non-gridsearch ensemble variants too.
        cv_scores = cross_val_score(build_ensemble_pipeline(spec, preprocessing, tuned=False),
                                     X_train, y_train, cv=CV_FOLDS, scoring=SCORING)
        extra['cv_score'] = cv_scores.mean()

    if preprocessing == 'categorical':
        first_sub = spec['sub_models'][0][0]
        cat_features = fitted.named_estimators_[first_sub].named_steps['preprocessor'] \
            .named_transformers_['cat'].get_feature_names_out(categorical_cols)
        features = (list(numeric_cols) + list(cat_features)) if variant == 'all_features_gridsearch' \
            else (['Sample_size_scaled'] + list(cat_features))
    elif preprocessing == 'poly':
        features = ['Sample_size_scaled', 'x\u00b2_scaled', 'x\u00b3_scaled']
    else:
        features = ['Sample_size_scaled']

    name = f"{spec['display']} {VARIANT_NUMBER[variant]}: {VARIANT_DESCRIPTION[variant].format(full=spec['full_name'])}"
    return {'name': name, 'score': score, 'y_pred': y_pred, 'y_test': y_test, 'features': features, **extra}


def run_variant(filepath, family_key, variant, is_ensemble):
    """Thin dispatcher so run_with_cache can call one uniform (filepath) -> result
    function per (family, variant) pair without needing ~180 separate named functions."""
    if is_ensemble:
        return run_ensemble_variant(ENSEMBLE_REGISTRY[family_key], variant, filepath)
    return run_model_variant(MODEL_REGISTRY[family_key], variant, filepath)


def _iter_tasks():
    """Every (family_key, variant, is_ensemble) combination this script knows how to
    run, in registry order, skipping GridSearchCV variants for families (like
    LinearRegression) that opted out via 'no_gridsearch'."""
    for family_key, spec in MODEL_REGISTRY.items():
        for variant in VARIANTS:
            if spec.get('no_gridsearch') and variant in GRID_VARIANTS:
                continue
            yield family_key, variant, False
    for family_key in ENSEMBLE_REGISTRY:
        for variant in VARIANTS:
            yield family_key, variant, True


# ============================================================
# ITEM 4 — LEVER: ESTIMATE_RUNTIME
# ============================================================
# When ESTIMATE_RUNTIME is True (config.yaml: run.estimate_runtime), no model is
# ever fit for real. For every enabled model/variant we:
#   1. Fit the SAME pipeline shape once on a small random sample of your actual
#      CSV (PROBE_ROWS rows) and time it — a real measurement, not a guess.
#   2. Extrapolate that single-fit time up to your full dataset size using a
#      rough big-O exponent per model family (COMPLEXITY_EXPONENT) — e.g. tree
#      ensembles scale close to linearly, kernel methods and Gaussian Processes
#      scale much worse.
#   3. Multiply by how many times that fit actually has to happen: cv_folds x
#      grid size for GridSearchCV variants, or (1 fit + cv_folds cross_val_score
#      folds) for the two non-tuned variants (item 3 added CV there too).
#
# This is a heuristic, not a benchmark — real runtime depends on your CPU,
# memory, and how well-behaved the optimizer's convergence is. Treat it as a
# triage tool for deciding what's worth running, not a promise.
COMPLEXITY_EXPONENT = {
    'linear': 1.1,      # OLS/Ridge/Lasso/EN/Huber/BayesianRidge/ARD/OMP/QuantileRegressor/PAR/SGD/PLS/TheilSen/RANSAC
    'tree': 1.2,        # DecisionTree/RandomForest/ExtraTrees/GBR/HistGB/XGB/XGBRF/AdaBoost/Bagging
    'neighbors': 3,   # KNN/RadiusNeighbors — distance computations scale poorly with row count
    'svm': 2.2,         # SVR — training is often super-linear in the number of rows
    'kernel': 2.5,      # KernelRidge — solves a dense n x n linear system
    'gp': 3.0,          # GaussianProcess — Cholesky factorization of an n x n matrix
    'nn': 1.3,          # MLP — iterative gradient descent, mildly superlinear
}


def _format_seconds(s):
    if s is None:
        return "unknown"
    if s < 1:
        return f"{s * 1000:.0f}ms"
    if s < 60:
        return f"{s:.1f}s"
    if s < 3600:
        return f"{s / 60:.1f}m"
    return f"{s / 3600:.2f}h"


def _probe_fit_seconds(pipeline_builder, X, y, probe_rows):
    """Fits the given pipeline ONCE on a small random subsample and returns elapsed
    seconds, or None if even that tiny fit fails. Never used for scoring — only timing."""
    n = min(probe_rows, len(X))
    if n < 2:
        return None
    idx = X.sample(n=n, random_state=0).index if len(X) > n else X.index
    X_probe, y_probe = X.loc[idx], y.loc[idx]
    try:
        pipe = pipeline_builder()
        start = time.perf_counter()
        pipe.fit(X_probe, y_probe)
        return time.perf_counter() - start
    except Exception:
        return None


def estimate_variant_runtime(family_key, variant, spec, is_ensemble, df):
    use_cat = variant in CATEGORICAL_VARIANTS
    use_poly = variant == 'polynomial_gridsearch'
    use_grid = variant in GRID_VARIANTS
    preprocessing = 'poly' if use_poly else ('categorical' if use_cat else 'plain')

    cols = (numeric_cols + categorical_cols) if use_cat else numeric_cols
    X, y = df[cols], df[TARGET_COL]

    if is_ensemble:
        builder = lambda: build_ensemble_pipeline(spec, preprocessing, tuned=False)
        complexity = 'tree'  # ensembles here mix tree/linear/neighbor learners — 'tree' is a reasonable middle ground
        grid_size = _grid_size(_ensemble_param_grid(spec, preprocessing)) if use_grid else 1
    else:
        builder = lambda: build_pipeline(spec, preprocessing, tuned=False)
        complexity = spec.get('complexity', 'tree')
        if use_grid:
            base_grid = dict(spec['param_grid'])
            grid_size = _grid_size(base_grid, extra_options=2 if use_poly else 1)
        else:
            grid_size = 1

    probe_seconds = _probe_fit_seconds(builder, X, y, PROBE_ROWS)
    if probe_seconds is None:
        return None

    n_full, n_probe = len(X), min(PROBE_ROWS, len(X))
    exponent = COMPLEXITY_EXPONENT.get(complexity, 1.2)
    scale = (n_full / n_probe) ** exponent if n_probe > 0 else 1
    single_fit_estimate = probe_seconds * scale

    n_jobs = CONFIG['run'].get('n_jobs', 1)
    if n_jobs == -1:
        import os
        n_jobs = os.cpu_count() or 1
    total_fits = (CV_FOLDS * grid_size) if use_grid else (1 + CV_FOLDS)

    if use_grid:
        efficiency = CONFIG['run'].get('parallel_efficiency', 0.75)
        effective_parallel = max(1, n_jobs * efficiency)
        return single_fit_estimate * (total_fits / effective_parallel)
    else:
        return single_fit_estimate * total_fits


def print_runtime_estimates(file_path):
    df = pd.read_csv(file_path)
    print("=" * 70)
    print(" ESTIMATED RUNTIME — no models were trained (ESTIMATE_RUNTIME: true)")
    print("=" * 70)
    print(f" Dataset: {file_path}  ({len(df)} rows, {len(numeric_cols)} numeric cols, "
          f"{len(categorical_cols)} categorical cols)")
    print(f" Probe size: {PROBE_ROWS} rows per model | cv_folds={CV_FOLDS}")
    print("-" * 70)

    grand_total = 0.0
    any_estimated = False
    for family_key, variant, is_ensemble in _iter_tasks():
        toggle = RUN_TOGGLES.get(family_key, False)
        registry = ENSEMBLE_REGISTRY if is_ensemble else MODEL_REGISTRY
        spec = registry[family_key]
        label = f"{spec['display']} {VARIANT_NUMBER[variant]}: " \
                f"{VARIANT_DESCRIPTION[variant].format(full=spec['full_name'])}"

        if not toggle:
            continue
        if variant in CATEGORICAL_VARIANTS and not categorical_cols:
            print(f" {label:<65} skipped (no categorical_cols)")
            continue

        seconds = estimate_variant_runtime(family_key, variant, spec, is_ensemble, df)
        if seconds is None:
            print(f" {label:<65} could not probe (fit failed on sample)")
            continue
        any_estimated = True
        grand_total += seconds
        print(f" {label:<65} ~{_format_seconds(seconds)}")
        
        # --- Summary by model family ---
    family_totals = {}
    for family_key, variant, is_ensemble in _iter_tasks():
        toggle = RUN_TOGGLES.get(family_key, False)
        if not toggle:
            continue
        registry = ENSEMBLE_REGISTRY if is_ensemble else MODEL_REGISTRY
        spec = registry[family_key]
        if variant in CATEGORICAL_VARIANTS and not categorical_cols:
            continue
        seconds = estimate_variant_runtime(family_key, variant, spec, is_ensemble, df)
        if seconds is None:
            continue
        family_totals[family_key] = family_totals.get(family_key, 0.0) + seconds

    if family_totals:
        print("\n" + "=" * 70)
        print(" SUMMARY BY MODEL FAMILY (estimated total time)")
        print("-" * 70)
        sorted_families = sorted(family_totals.items(), key=lambda x: x[1], reverse=True)
        for i, (family, total_sec) in enumerate(sorted_families, 1):
            display = ENSEMBLE_REGISTRY.get(family, MODEL_REGISTRY.get(family, {})) \
                       .get('display', family.upper())
            print(f" {i:2}. {display:<12} ~{_format_seconds(total_sec)}")
        print("=" * 70)

        # Optionally save to a file
        try:
            with open("runtime_summary.txt", "w") as f:
                f.write("RUNTIME SUMMARY BY MODEL FAMILY\n")
                f.write("=" * 40 + "\n")
                for i, (family, total_sec) in enumerate(sorted_families, 1):
                    display = ENSEMBLE_REGISTRY.get(family, MODEL_REGISTRY.get(family, {})) \
                               .get('display', family.upper())
                    f.write(f"{i:2}. {display:<12} ~{_format_seconds(total_sec)}\n")
            print(f" Summary saved to runtime_summary.txt")
        except Exception as e:
            print(f" Could not write summary file: {e}")

    print("-" * 70)
    if any_estimated:
        print(f" TOTAL ESTIMATED TIME FOR ENABLED MODELS: ~{_format_seconds(grand_total)}")
    else:
        print(" No models are enabled in config.yaml (models: section) — nothing to estimate.")
    print("=" * 70)
    print(" Note: rough estimates extrapolated from a quick fit on a small sample of")
    print(" your real data. Actual runtime depends heavily on your CPU/data — use this")
    print(" to triage what's worth running, not as a precise benchmark.")
    print("=" * 70)


# ============================================================
# MAIN EXECUTION
# ============================================================
def build_results(file_path, use_cache):
    if ESTIMATE_RUNTIME:
        print_runtime_estimates(file_path)
        return []

    results = []
    for family_key, variant, is_ensemble in _iter_tasks():
        toggle = RUN_TOGGLES.get(family_key, False)
        label = f"run_{family_key}_{variant}"

        if not toggle:
            print(f"Skipping {label} because toggle is False")
            continue
        if variant in CATEGORICAL_VARIANTS and not categorical_cols:
            print(f"Skipping {label} because categorical_cols is empty")
            continue
        if not numeric_cols:
            print(f"Skipping {label} because numeric_cols is empty")
            continue

        func = functools.partial(run_variant, family_key=family_key, variant=variant, is_ensemble=is_ensemble)
        result = run_with_cache(func, file_path, use_cache=use_cache, label=label)
        results.append(result)
    return results


if __name__ == "__main__":
    results = build_results(FILE_PATH, USE_CACHE)
    if results:
        save_simple_results(results)
        save_verbose_results(results)
