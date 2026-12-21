import logging
import os
import pandas as pd
import yaml
import datetime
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

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Results')
os.makedirs(RESULTS_DIR, exist_ok=True)


logging.basicConfig(
    filename='log.txt',
    filemode='a',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.captureWarnings(True)


def GridSearchCV(*args, **kwargs):
    kwargs.setdefault('error_score', 'raise')
    kwargs.setdefault('verbose', 1)
    return _OriginalGridSearchCV(*args, **kwargs)


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config.yaml')


_DEFAULT_CONFIG = {
    'data': {
        'file_path': 'dp_cleaned.csv',
        'target_col': 'price',
        'numeric_cols': [],
        'categorical_cols': [],
    },
    'run': {
        'test_size': 0.15,
        'random_state': 22,
        'cv_folds': 5,
        'scoring': 'r2',
    },
    'models': {},
}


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


FILE_PATH = CONFIG['data']['file_path']
TARGET_COL = CONFIG['data']['target_col']
numeric_cols = list(CONFIG['data']['numeric_cols'])
categorical_cols = list(CONFIG['data']['categorical_cols'])


TEST_SIZE = CONFIG['run']['test_size']
RANDOM_STATE = CONFIG['run']['random_state']
CV_FOLDS = CONFIG['run']['cv_folds']
SCORING = CONFIG['run']['scoring']
RUN_TOGGLES = CONFIG['models']

def _versioned_filename(base_filename, version):
    """Return base_filename for version 0, or stem_N.ext for version N >= 1."""
    if version == 0:
        return base_filename
    stem, ext = base_filename.rsplit('.', 1)
    return f"{stem}_{version}.{ext}"


def _choose_version():
    """Find the smallest version N >= 0 where all three output files are free.

    Computing one version for the whole run keeps the trio in lockstep:
    simple_results_N.csv <-> verbose_results_N.csv <-> metadata_N.yaml
    """
    candidates = ('simple_results.csv', 'verbose_results.csv', 'metadata.yaml')
    version = 0
    while True:
        if not any(os.path.exists(os.path.join(RESULTS_DIR, _versioned_filename(name, version)))
                   for name in candidates):
            return version
        version += 1


def save_simple_results(results, version=0, base_filename="simple_results.csv"):
    data = []

    for i, res in enumerate(results, 1):
        data.append({
            'Index': i,
            'Model': res['name'],
            'R2_Score': res['score'] if not pd.isna(res['score']) else None
        })
    df = pd.DataFrame(data)
    filename = os.path.join(RESULTS_DIR, _versioned_filename(base_filename, version))
    df.to_csv(filename, index=False)
    print(f"Simple results saved to {filename}")


def save_verbose_results(results, version=0, base_filename="verbose_results.csv"):
    rows = []

    for res in results:
        y_pred = res.get('y_pred', [])
        y_test = res.get('y_test', [])

        if len(y_pred) == 0:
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
    filename = os.path.join(RESULTS_DIR, _versioned_filename(base_filename, version))
    df.to_csv(filename, index=False)
    print(f"Verbose results saved to {filename}")
    
    
def save_metadata(version=0, base_filename="metadata.yaml"):
    """Write a YAML file documenting what this run tested against what.

    Captures the target column, numeric and categorical feature lists,
    the run settings, the input CSV, and the enabled model families.
    YAML preserves list types natively and stays human-readable.
    """
    payload = {
        'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'target_col': TARGET_COL,
        'numeric_cols': list(numeric_cols),
        'categorical_cols': list(categorical_cols),
        'file_path': FILE_PATH,
        'run': {
            'test_size': TEST_SIZE,
            'random_state': RANDOM_STATE,
            'cv_folds': CV_FOLDS,
            'scoring': SCORING,
        },
        'models_enabled': sorted(k for k, v in RUN_TOGGLES.items() if v),
    }
    filename = os.path.join(RESULTS_DIR, _versioned_filename(base_filename, version))
    with open(filename, 'w') as f:
        yaml.safe_dump(payload, f, sort_keys=False, default_flow_style=False)
    print(f"Metadata saved to {filename}")

MODEL_REGISTRY = {

    'knn': {
        'display': 'KNN', 'full_name': 'KNN', 'estimator': KNeighborsRegressor, 'step': 'knn',
        'complexity': 'neighbors',
        'base_kwargs': {},


        'simple_kwargs': {'n_neighbors': 5},
        'param_grid': {'n_neighbors': [3, 5, 7, 9, 11], 'weights': ['uniform', 'distance'], 'p': [1, 2]},
    },

    'linear': {
        'display': 'Linear', 'full_name': 'LinearRegression', 'estimator': LinearRegression, 'step': 'lr',
        'complexity': 'linear',
        'base_kwargs': {}, 'simple_kwargs': {},
        'param_grid': None,
        'no_gridsearch': True,
    },

    'ridge': {
        'display': 'Ridge', 'full_name': 'Ridge', 'estimator': Ridge, 'step': 'ridge',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42},

        'simple_kwargs': {'alpha': 1.0},
        'param_grid': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
    },

    'rf': {
        'display': 'RF', 'full_name': 'RandomForest', 'estimator': RandomForestRegressor, 'step': 'rf',
        'complexity': 'tree',
        'base_kwargs': {'verbose': 1, 'n_jobs': -1, 'random_state': 42},


        'simple_kwargs': {'n_estimators': 100},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20, 30], 'min_samples_split': [2, 5, 10]},
    },

    'svr': {
        'display': 'SVR', 'full_name': 'SVR', 'estimator': SVR, 'step': 'svr',
        'complexity': 'svm',

        'base_kwargs': {'kernel': 'rbf'},


        'simple_kwargs': {'C': 1.0, 'gamma': 'scale', 'epsilon': 0.1},
        'param_grid': {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto', 0.1, 1], 'epsilon': [0.05, 0.1, 0.2]},
    },

    'gbr': {
        'display': 'GBR', 'full_name': 'GradientBoosting', 'estimator': GradientBoostingRegressor, 'step': 'gbr',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},


        'simple_kwargs': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        'param_grid': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.05, 0.1, 0.2],
                        'max_depth': [3, 5, 7], 'min_samples_split': [2, 5, 10]},
    },

    'dt': {
        'display': 'DT', 'full_name': 'DecisionTree', 'estimator': DecisionTreeRegressor, 'step': 'dt',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42}, 'simple_kwargs': {},


        'param_grid': {'max_depth': [None, 5, 10, 15, 20], 'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4]},
    },

    'xgb': {
        'display': 'XGB', 'full_name': 'XGBoost', 'estimator': XGBRegressor, 'step': 'xgb',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42, 'verbosity': 0},


        'simple_kwargs': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3},
        'param_grid': {'n_estimators': [50, 100, 200], 'learning_rate': [0.01, 0.05, 0.1, 0.2],
                        'max_depth': [3, 5, 7], 'subsample': [0.8, 1.0], 'colsample_bytree': [0.8, 1.0]},
    },

    'ada': {
        'display': 'ADA', 'full_name': 'AdaBoost', 'estimator': AdaBoostRegressor, 'step': 'ada',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},


        'simple_kwargs': {'n_estimators': 50, 'learning_rate': 1.0},
        'param_grid': {'n_estimators': [50, 100, 200], 'learning_rate': [0.5, 1.0, 1.5, 2.0],
                        'loss': ['linear', 'square', 'exponential']},
    },

    'histgb': {
        'display': 'HistGB', 'full_name': 'HistGradientBoosting', 'estimator': HistGradientBoostingRegressor, 'step': 'histgb',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},


        'simple_kwargs': {'max_iter': 100, 'learning_rate': 0.1, 'max_depth': 3},
        'param_grid': {'max_iter': [50, 100, 200], 'learning_rate': [0.05, 0.1, 0.2], 'max_depth': [3, 5, 7],
                        'l2_regularization': [0.0, 0.1, 1.0], 'min_samples_leaf': [10, 20, 50]},
    },

    'en': {
        'display': 'EN', 'full_name': 'ElasticNet', 'estimator': ElasticNet, 'step': 'en',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42},

        'simple_kwargs': {'alpha': 1.0, 'l1_ratio': 0.5},
        'param_grid': {'alpha': [0.01, 0.1, 1.0, 10.0], 'l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]},
    },

    'mlp': {
        'display': 'MLP', 'full_name': 'MLP', 'estimator': MLPRegressor, 'step': 'mlp',
        'complexity': 'nn',

        'base_kwargs': {'random_state': 42},


        'simple_kwargs': {'hidden_layer_sizes': (100,), 'activation': 'relu', 'alpha': 0.0001,
                           'learning_rate_init': 0.001, 'max_iter': 200},
        'gridsearch_kwargs': {'max_iter': 500},
        'param_grid': {'hidden_layer_sizes': [(50,), (100,), (50, 50)], 'activation': ['relu', 'tanh'],
                        'alpha': [0.0001, 0.001, 0.01], 'learning_rate_init': [0.001, 0.01]},
    },

    'et': {
        'display': 'ET', 'full_name': 'ExtraTrees', 'estimator': ExtraTreesRegressor, 'step': 'et',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42},


        'simple_kwargs': {'n_estimators': 100},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_depth': [None, 10, 20, 30],
                        'min_samples_split': [2, 5, 10], 'min_samples_leaf': [1, 2, 4],
                        'max_features': ['sqrt', 'log2', None]},
    },

    'lasso': {
        'display': 'Lasso', 'full_name': 'Lasso', 'estimator': Lasso, 'step': 'lasso',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42, 'max_iter': 10000},

        'simple_kwargs': {'alpha': 1.0},
        'param_grid': {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0], 'selection': ['cyclic', 'random']},
    },

    'huber': {
        'display': 'Huber', 'full_name': 'Huber', 'estimator': HuberRegressor, 'step': 'huber',
        'complexity': 'linear',
        'base_kwargs': {'max_iter': 100},


        'simple_kwargs': {'epsilon': 1.35, 'alpha': 0.0001},
        'param_grid': {'epsilon': [1.0, 1.35, 1.5, 2.0], 'alpha': [0.0001, 0.001, 0.01, 0.1]},
    },

    'bagging': {
        'display': 'Bag', 'full_name': 'Bagging', 'estimator': BaggingRegressor, 'step': 'bag',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42, 'estimator': DecisionTreeRegressor(random_state=42)},


        'simple_kwargs': {'n_estimators': 100, 'max_samples': 1.0, 'max_features': 1.0,
                           'bootstrap': True, 'bootstrap_features': False},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_samples': [0.5, 0.7, 1.0],
                        'max_features': [0.5, 0.7, 1.0], 'bootstrap': [True, False]},
    },

    'gpr': {
        'display': 'GPR', 'full_name': 'GaussianProcess', 'estimator': GaussianProcessRegressor, 'step': 'gpr',
        'complexity': 'gp',

        'base_kwargs': {'random_state': 42, 'n_restarts_optimizer': 5},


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
        'stringify_params': True,
    },

    'sgd': {
        'display': 'SGD', 'full_name': 'SGD', 'estimator': SGDRegressor, 'step': 'sgd',
        'complexity': 'linear',

        'base_kwargs': {'random_state': 42, 'max_iter': 1000, 'tol': 1e-3},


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


        'simple_kwargs': {'kernel': 'rbf', 'alpha': 1.0, 'gamma': None},
        'param_grid': {'kernel': ['rbf', 'poly', 'sigmoid'], 'alpha': [0.01, 0.1, 1.0, 10.0],
                        'gamma': [None, 0.01, 0.1, 1.0, 10.0]},
    },

    'br': {
        'display': 'BR', 'full_name': 'BayesianRidge', 'estimator': BayesianRidge, 'step': 'br',
        'complexity': 'linear',
        'base_kwargs': {'max_iter': 300, 'tol': 1e-3},


        'simple_kwargs': {'alpha_1': 1e-6, 'alpha_2': 1e-6, 'lambda_1': 1e-6, 'lambda_2': 1e-6, 'fit_intercept': True},
        'param_grid': {'alpha_1': [1e-6, 1e-5, 1e-4, 1e-3], 'alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
                        'lambda_1': [1e-6, 1e-5, 1e-4, 1e-3], 'lambda_2': [1e-6, 1e-5, 1e-4, 1e-3]},
    },

    'ts': {
        'display': 'TS', 'full_name': 'TheilSen', 'estimator': TheilSenRegressor, 'step': 'ts',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42},


        'simple_kwargs': {'n_subsamples': None, 'max_iter': 300, 'tol': 1e-3},
        'param_grid': {'n_subsamples': [None, 10, 20, 50], 'max_iter': [300, 500, 1000], 'tol': [1e-4, 1e-3, 1e-2]},
    },

    'ransac': {
        'display': 'RANSAC', 'full_name': 'RANSAC', 'estimator': RANSACRegressor, 'step': 'ransac',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42, 'estimator': LinearRegression()},


        'simple_kwargs': {'min_samples': 0.5, 'residual_threshold': 5.0, 'max_trials': 100},
        'param_grid': {'min_samples': [0.5, 0.7, 0.9], 'residual_threshold': [1.0, 3.0, 5.0, 10.0],
                        'max_trials': [100, 200, 500]},
    },

    'omp': {
        'display': 'OMP', 'full_name': 'OMP', 'estimator': OrthogonalMatchingPursuit, 'step': 'omp',
        'complexity': 'linear',
        'base_kwargs': {'fit_intercept': True},


        'simple_kwargs': {'n_nonzero_coefs': None, 'tol': 1e-4},
        'param_grid': {'n_nonzero_coefs': [1, 2, 3, 4, 5, None], 'tol': [1e-5, 1e-4, 1e-3, 1e-2]},
    },

    'ard': {
        'display': 'ARD', 'full_name': 'ARD', 'estimator': ARDRegression, 'step': 'ard',
        'complexity': 'linear',
        'base_kwargs': {'max_iter': 300, 'tol': 1e-3, 'fit_intercept': True},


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

        'simple_kwargs': {'quantile': 0.5, 'alpha': 1.0},
        'param_grid': {'quantile': [0.25, 0.5, 0.75], 'alpha': [0.01, 0.1, 1.0, 10.0]},
    },

    'par': {
        'display': 'PAR', 'full_name': 'PassiveAggressive', 'estimator': PassiveAggressiveRegressor, 'step': 'par',
        'complexity': 'linear',
        'base_kwargs': {'random_state': 42, 'max_iter': 1000, 'tol': 1e-3},


        'simple_kwargs': {'C': 1.0, 'epsilon': 0.1, 'fit_intercept': True, 'loss': 'epsilon_insensitive'},
        'param_grid': {'C': [0.01, 0.1, 1.0, 10.0], 'epsilon': [0.01, 0.1, 0.5, 1.0],
                        'loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']},
    },

    'radiusnn': {
        'display': 'RNN', 'full_name': 'RadiusNeighbors', 'estimator': RadiusNeighborsRegressor, 'step': 'rnn',
        'complexity': 'neighbors',
        'base_kwargs': {'algorithm': 'auto', 'leaf_size': 30, 'metric': 'minkowski'},


        'simple_kwargs': {'radius': 2.0, 'weights': 'uniform', 'p': 2},
        'param_grid': {'radius': [0.5, 1.0, 1.5, 2.0, 5.0], 'weights': ['uniform', 'distance'], 'p': [1, 2]},
    },

    'pls': {
        'display': 'PLS', 'full_name': 'PLS', 'estimator': PLSRegression, 'step': 'pls',
        'complexity': 'linear',

        'base_kwargs': {'scale': False},


        'simple_kwargs': {'n_components': 1, 'max_iter': 500, 'tol': 1e-6, 'copy': True},
        'param_grid': {'n_components': [1, 2, 3, 4], 'max_iter': [500, 1000], 'tol': [1e-6, 1e-5]},
    },

    'xgbrf': {
        'display': 'XGBRF', 'full_name': 'XGBRF', 'estimator': XGBRFRegressor, 'step': 'xgbrf',
        'complexity': 'tree',
        'base_kwargs': {'random_state': 42, 'verbosity': 0, 'n_jobs': -1},


        'simple_kwargs': {'n_estimators': 100, 'learning_rate': 0.3, 'max_depth': 6},
        'param_grid': {'n_estimators': [50, 100, 200], 'max_depth': [4, 6, 8],
                        'learning_rate': [0.1, 0.3, 0.5], 'subsample': [0.8, 1.0], 'colsample_bynode': [0.8, 1.0]},
    },
}


ENSEMBLE_REGISTRY = {
    'voting': {
        'display': 'Vote', 'full_name': 'Voting', 'kind': 'voting',

        'sub_models': [
            ('ridge', Ridge, {'random_state': 42}, {'alpha': 1.0}, {'alpha': [0.1, 1.0, 10.0]}),
            ('dt', DecisionTreeRegressor, {'random_state': 42}, {'max_depth': 5}, {'max_depth': [3, 5, 7]}),
            ('knn', KNeighborsRegressor, {}, {'n_neighbors': 5}, {'n_neighbors': [3, 5, 7]}),
        ],

        'weight_grid': [[1, 1, 1], [2, 1, 1], [1, 2, 1], [1, 1, 2]],
    },
    'stacking': {
        'display': 'Stack', 'full_name': 'Stacking', 'kind': 'stacking',
        'sub_models': [
            ('ridge', Ridge, {'random_state': 42}, {'alpha': 1.0}, {'alpha': [0.1, 1.0, 10.0]}),
            ('dt', DecisionTreeRegressor, {'random_state': 42}, {'max_depth': 5}, {'max_depth': [3, 5, 7]}),
            ('knn', KNeighborsRegressor, {}, {'n_neighbors': 5}, {'n_neighbors': [3, 5, 7]}),
        ],


        'meta_estimator': (Ridge, {'random_state': 42}, {'alpha': 1.0}, {'alpha': [0.1, 1.0, 10.0]}),
        'cv': 5,
    },
}


VARIANTS = ['simple', 'with_categories', 'gridsearch_simple',
            'gridsearch_with_categories', 'polynomial_gridsearch', 'all_features_gridsearch']
CATEGORICAL_VARIANTS = {'with_categories', 'gridsearch_with_categories', 'all_features_gridsearch'}
GRID_VARIANTS = {'gridsearch_simple', 'gridsearch_with_categories', 'polynomial_gridsearch', 'all_features_gridsearch'}

VARIANT_NUMBER = {v: i + 1 for i, v in enumerate(VARIANTS)}
VARIANT_DESCRIPTION = {
    'simple': "Simple {full} (x)",
    'with_categories': "{full} + OneHotEncoder (x, label, color)",
    'gridsearch_simple': "{full} + GridSearchCV (x)",
    'gridsearch_with_categories': "{full} + GridSearchCV + OneHotEncoder (x, label, color)",
    'polynomial_gridsearch': "{full} + PolynomialFeatures + GridSearchCV (x, x\u00b2, x\u00b3)",
    'all_features_gridsearch': "{full} + All Features + GridSearchCV (x, label, color, batch)",
}


def _fresh(kwargs):
    fresh = {}
    for k, v in kwargs.items():
        if hasattr(v, 'get_params') and hasattr(v, 'set_params'):
            fresh[k] = clone(v)
        else:
            fresh[k] = v
    return fresh


def _preprocessing_steps(preprocessing):
    if preprocessing == 'poly':
        return [('poly', PolynomialFeatures(degree=3, include_bias=False)), ('scaler', StandardScaler())]
    if preprocessing == 'categorical':
        preprocessor = ColumnTransformer([
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
        ])
        return [('preprocessor', preprocessor)]
    return [('scaler', StandardScaler())]


def build_pipeline(spec, preprocessing, tuned):

    steps = _preprocessing_steps(preprocessing)

    kwargs = _fresh(spec['base_kwargs'])

    if tuned:
        kwargs.update(_fresh(spec.get('gridsearch_kwargs', {})))
    else:
        kwargs.update(_fresh(spec.get('simple_kwargs', {})))

    steps.append((spec['step'], spec['estimator'](**kwargs)))
    return Pipeline(steps)


def run_model_variant(spec, variant, filepath):
    use_cat = variant in CATEGORICAL_VARIANTS
    use_poly = variant == 'polynomial_gridsearch'
    use_grid = variant in GRID_VARIANTS
    preprocessing = 'poly' if use_poly else ('categorical' if use_cat else 'plain')

    df = pd.read_csv(filepath)
    cols = (numeric_cols + categorical_cols) if use_cat else numeric_cols
    X = df[cols]
    y = df[TARGET_COL]


    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    pipeline = build_pipeline(spec, preprocessing, tuned=use_grid)
    extra = {}

    if use_grid:
        param_grid = {f"{spec['step']}__{k}": v for k, v in spec['param_grid'].items()}
        if use_poly:
            param_grid['poly__degree'] = [2, 3]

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
    if is_ensemble:
        return run_ensemble_variant(ENSEMBLE_REGISTRY[family_key], variant, filepath)
    return run_model_variant(MODEL_REGISTRY[family_key], variant, filepath)


def _iter_tasks():
    for family_key, spec in MODEL_REGISTRY.items():
        for variant in VARIANTS:
            if spec.get('no_gridsearch') and variant in GRID_VARIANTS:
                continue
            yield family_key, variant, False
    for family_key in ENSEMBLE_REGISTRY:
        for variant in VARIANTS:
            yield family_key, variant, True


def build_results(file_path):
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

        print(f"Computing {label}...")
        try:
            result = run_variant(
                file_path,
                family_key=family_key,
                variant=variant,
                is_ensemble=is_ensemble,
            )
        except Exception as e:
            print(f"ERROR: {label} failed: {e}")
            logging.error(f"Model {label} failed: {e}")
            result = {
                'name': f"{label} (failed)",
                'score': float('nan'),
                'y_pred': [],
                'y_test': [],
                'features': [],
            }
        results.append(result)
    return results


if __name__ == "__main__":
    results = build_results(FILE_PATH)
    if results:
        version = _choose_version()
        save_simple_results(results, version=version)
        save_verbose_results(results, version=version)
        save_metadata(version=version)
