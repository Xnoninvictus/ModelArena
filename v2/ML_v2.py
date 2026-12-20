# Imports
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor, RadiusNeighborsRegressor
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LinearRegression, Ridge, SGDRegressor, ElasticNet, HuberRegressor, Lasso, BayesianRidge, TheilSenRegressor, RANSACRegressor, OrthogonalMatchingPursuit, ARDRegression, QuantileRegressor, PassiveAggressiveRegressor
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor, AdaBoostRegressor, HistGradientBoostingRegressor, BaggingRegressor, ExtraTreesRegressor, VotingRegressor, StackingRegressor, RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, Matern
from sklearn.kernel_ridge import KernelRidge
from xgboost import XGBRegressor, XGBRFRegressor
from sklearn.exceptions import ConvergenceWarning

# Suppress convergence warnings from linear modelsimport warnings
import warnings
from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FitFailedWarning)
warnings.filterwarnings("ignore", category=UserWarning)



# ============================================================
# LOGGING SETUP
# ============================================================
import logging
logging.basicConfig(
    filename='log.txt',
    filemode='a',          # append each run
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logging.captureWarnings(True)   # redirect warnings to log

# Override GridSearchCV to raise errors and be verbose
from sklearn.model_selection import GridSearchCV as _OriginalGridSearchCV
def GridSearchCV(*args, **kwargs):
    kwargs.setdefault('error_score', 'raise')
    kwargs.setdefault('verbose', 1)
    return _OriginalGridSearchCV(*args, **kwargs)
# ============================================================

# CTRL + K, then, CTRL + 0 to collapse all
# CTRL + K, then, CTRL + J to expand all



# ============================================================
# CONFIGURATION — change these before running
# ============================================================
FILE_PATH = 'dp_cleaned.csv'   # your data file
USE_CACHE = False                    # True = use cached results



# ============================================================
# DATA CONFIGURATION — change these for a new dataset
# ============================================================
TARGET_COL = 'price'
numeric_cols = ['carat', 'depth', 'table', 'cut_ord', 'color_ord', 'clarity_ord', 'volume', 'length_width_ratio', 'depth_ratio' ]          # used in 'simple' models (just one column)
categorical_cols = []          # used in 'with_categories' models

# --------------- Automatic columns selection ----------------
"""

# After loading the CSV, you can do:
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
#Exclude the target column
numeric_cols.remove(TARGET_COL)
#Optionally, exclude other columns you don't want 

# """
# ============================================================


# ============================================================
# MODEL TOGGLES — set any group to False to skip it
# ============================================================
RUN_KNN = False
RUN_LINEAR = False
RUN_RF = True
RUN_SVR = False
RUN_GBR = False
RUN_DT = False
RUN_XGB = False
RUN_ADA = False
RUN_HISTGB = False
RUN_EN = False
RUN_MLP = False
RUN_ET = False
RUN_LASSO = False
RUN_HUBER = False
RUN_RIDGE = False
RUN_BAGGING = False
RUN_GPR = False
RUN_SGD = False
RUN_KR = False
RUN_BR = False
RUN_TS = False
RUN_RANSAC = False
RUN_OMP = False
RUN_ARD = False
RUN_QR = False
RUN_PAR = False
RUN_VOTING = False
RUN_STACKING = False
RUN_RADIUSNN = False
RUN_PLS = False
RUN_XGBRF = False
# ============================================================


# ============================================================
# CACHING
# ============================================================
# os: Creates folders, checks if files exist
# hashlib: 	Creates unique IDs for each model run
# joblib: Saves/loads Python objects efficiently (better than pickle for NumPy arrays)

import os
import hashlib
import joblib  # Efficiently saves large NumPy arrays

# Directory where cache files will be stored
CACHE_DIR = "model_cache"
# Creates the folder if it doesn't already exist
# Exist_ok: If the folder already exists, do nothing (don't raise an error)
os.makedirs(CACHE_DIR, exist_ok=True)

# Function for getting a cache key, using function name(our models) and file path(data)

def _get_cache_key(func_name, filepath):
    # Gets the last modified time of your CSV file (e.g., 1734567890.123)
    mtime = os.path.getmtime(filepath)
    # Making a key, with function name, data filename, and time
    # os.path.basename(filepath): Extracts just the filename
    # like: "run_knn_simple_xdraw1.csv_1734567890.123"
    key_str = f"{func_name}_{os.path.basename(filepath)}_{mtime}"
    # hashlib.md5(): Creates an MD5 hash object (128-bit hash)	
    # key_str.encode(): Converts the string to bytes (required for hashing)	
    # hexdigest: Converts the hash to a 32-character hexadecimal string	
    return hashlib.md5(key_str.encode()).hexdigest()


# func(our model), filepath(our data), use_cache(our master switch)
def run_with_cache(func, filepath, use_cache=True):

    # func.__name__: Returns the function's name(our model, since func is our models) as a string	
    # _get_cache_key(): we get the cache key we made before
    cache_key = _get_cache_key(func.__name__, filepath)
    # cache path, where the cache will be saved
    # os.path.join(): Joins components with the correct path separator, like "model_cache\\a1b2c3d4.pkl"
    cache_path = os.path.join(CACHE_DIR, f"{cache_key}.pkl")
    
    # If cache is enabled(use_cache=True) and the cache file exists then use jonlib to load it
    if use_cache and os.path.exists(cache_path):
        print(f"Loading cached result for {func.__name__}...")
        return joblib.load(cache_path)
    
    # Otherwise, compute the result
    print(f"Computing {func.__name__} (saving to cache)...")
    
    # --- WRAPPED WITH TRY/EXCEPT ---
    try:
        result = func(filepath)
    except Exception as e:
        print(f"ERROR: {func.__name__} failed: {e}")
        # Return a dummy result so the script can continue
        return {
            'name': f"{func.__name__} (failed)",
            'score': float('nan'),
            'y_pred': [],
            'y_test': [],
            'features': []
        }
    # ---------------------------------
    
    # if cache is enabled
    # joblib.dump(): Saves the Python object to a file
    # we defined result = func(filepath), we dump the result into the cache_path
    if use_cache:
        joblib.dump(result, cache_path)
        print(f"   Saved to cache at {cache_path}")
    # Returning the result
    return result

# Here we use the results list in the main function at the end of the code
def save_simple_results(results, base_filename="simple_results.csv"):
    import pandas as pd
    import os
    data = []
    for i, res in enumerate(results, 1):
        data.append({
            'Index': i,
            'Model': res['name'],
            'R2_Score': res['score'] if not pd.isna(res['score']) else None
        })
    df = pd.DataFrame(data)
    version = 0
    filename = base_filename
    while os.path.exists(filename):
        version += 1
        filename = f"{base_filename.rsplit('.', 1)[0]}_{version}.{base_filename.rsplit('.', 1)[1]}"
    df.to_csv(filename, index=False)
    print(f"Simple results saved to {filename}")

# Here we use the results list in the main function at the end of the code
def save_verbose_results(results, base_filename="verbose_results.csv"):
    import pandas as pd
    import os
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
    version = 0
    filename = base_filename
    while os.path.exists(filename):
        version += 1
        filename = f"{base_filename.rsplit('.', 1)[0]}_{version}.{base_filename.rsplit('.', 1)[1]}"
    df.to_csv(filename, index=False)
    print(f"Verbose results saved to {filename}")
    
    
# ============================================================
# KNN MODELS
# ============================================================

# MODEL 1: Simple KNN (just 'x')
# -------------------------------------------------------------
# -------------------------------------------------------------
def run_knn_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    # test_size=0.15 means we retain 15% of the data for testing and the rest for learning
    # random_state=22 is basically a seed of splitting
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Creating a pipeline with scaler and knn as metrics
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=5))
    ])
    
    # Train our model on 85% of the data using the pipeline metrics on them
    pipeline.fit(X_train, y_train)
    # Predict Y based on X_test
    y_pred = pipeline.predict(X_test)
    # Use the actual data of y_test to determine score
    score = pipeline.score(X_test, y_test)
    
    
    return {
        'name': 'Model 1: Simple KNN (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# MODEL 2: KNN + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_knn_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Defining a preprocessor, encoding label and color into numbers
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('knn', KNeighborsRegressor(n_neighbors=5))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    # Extract feature names
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Model 2: KNN + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# MODEL 3: Simple KNN + GridSearchCV (x)
# -------------------------------------------------------------
def run_knn_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor())
    ])
    
    # Defining metrics to check for our gridsearch(model optimization)
    # Neighbors: how many to consider
    # Weights: uniform (equal power for all neighbors), distance (more power to the closest)
    # P: p=1 (Manhattan Distance), p=2 (Euclidean Distance)
    param_grid = {
        'knn__n_neighbors': [3, 5, 7, 9, 11],
        'knn__weights': ['uniform', 'distance'],
        'knn__p': [1, 2]
    }
    
    # passing our pipeline, or metrics, cv=5 means 5 different slices trained on each other, n_jobs=-1 means use all cpu power, scoring='r2' is between 0 to 1
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Model 3: KNN + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# MODEL 4: KNN + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_knn_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('knn', KNeighborsRegressor())
    ])
    
    param_grid = {
        'knn__n_neighbors': [3, 5, 7, 9, 11],
        'knn__weights': ['uniform', 'distance'],
        'knn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    # Extract feature names
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Model 4: KNN + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# MODEL 5: KNN + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_knn_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Adding poly to scale x to higher degrees, hoping for better scores, for now degree=3
    # By default poly adds a column of all 1s, but we set include_bias to False to reduce noise
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor())
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'knn__n_neighbors': [3, 5, 7, 9, 11],
        'knn__weights': ['uniform', 'distance'],
        'knn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Model 5: KNN + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']  # approximate, since degree is tuned
    }


# -------------------------------------------------------------
# MODEL 6: KNN + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_knn_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('knn', KNeighborsRegressor())
    ])
    
    param_grid = {
        'knn__n_neighbors': [3, 5, 7, 9, 11],
        'knn__weights': ['uniform', 'distance'],
        'knn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    # Extract feature names
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Model 6: KNN + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# LINEAR MODELS
# ============================================================

# LINEAR MODEL 1: Simple LinearRegression (just 'x')
# -------------------------------------------------------------
# -------------------------------------------------------------
def run_linear_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    
# ============================================================
# LINEAR MODELS
# ============================================================
# LinearRegression as metric
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('lr', LinearRegression())
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Linear 1: Simple LinearRegression (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# LINEAR MODEL 2: LinearRegression + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_linear_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('lr', LinearRegression())
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Linear 2: LinearRegression + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# LINEAR MODEL 3: Ridge + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_ridge_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge())
    ])
    
    # Ridge's alpha controls regularization strength (higher = more penalty)
    param_grid = {
        'ridge__alpha': [0.01, 0.1, 1, 10, 100]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Linear 3: Ridge + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# LINEAR MODEL 4: Ridge + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_ridge_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Ridge restricts absurd numbers
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge())
    ])
    
    # Alpha is the degree of restriction 0.01 is too loose and 100 is too restricted, but with gridsearch we optimize
    param_grid = {
        'ridge__alpha': [0.01, 0.1, 1, 10, 100]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Linear 4: Ridge + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# LINEAR MODEL 5: Ridge + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_ridge_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', Ridge())
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'ridge__alpha': [0.01, 0.1, 1, 10, 100]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Linear 5: Ridge + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# LINEAR MODEL 6: Ridge + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_ridge_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge())
    ])
    
    param_grid = {
        'ridge__alpha': [0.01, 0.1, 1, 10, 100]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Linear 6: Ridge + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# RANDOM FOREST MODELS
# ============================================================

# RANDOM FOREST MODEL 1: Simple RandomForest (just 'x')
# -------------------------------------------------------------
def run_rf_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Scaling not required for trees, but kept for consistency
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, n_estimators=100, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'RF 1: Simple RandomForest (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# RANDOM FOREST MODEL 2: RandomForest + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_rf_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, n_estimators=100, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'RF 2: RandomForest + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# RANDOM FOREST MODEL 3: RandomForest + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_rf_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    # Hyperparameters to tune
    param_grid = {
        'rf__n_estimators': [50, 100, 200],          # number of trees
        'rf__max_depth': [None, 10, 20, 30],         # maximum depth of each tree
        'rf__min_samples_split': [2, 5, 10]          # minimum samples to split a node
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'RF 3: RandomForest + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# RANDOM FOREST MODEL 4: RandomForest + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_rf_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    param_grid = {
    # number of trees
    'rf__n_estimators': [50, 100, 200],          
    # maximum depth of each tree (The maximum number of decisions (splits) a tree can make from the top (root) to the bottom (leaf).)
    'rf__max_depth': [None, 10, 20, 30],   
    # minimum samples (how many likeminded stuff to see) to split a node (branch)      
    'rf__min_samples_split': [2, 5, 10]         
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'RF 4: RandomForest + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# RANDOM FOREST MODEL 5: RandomForest + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_rf_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'rf__n_estimators': [50, 100, 200],
        'rf__max_depth': [None, 10, 20],
        'rf__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'RF 5: RandomForest + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# RANDOM FOREST MODEL 6: RandomForest + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_rf_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    param_grid = {
        'rf__n_estimators': [50, 100, 200],
        'rf__max_depth': [None, 10, 20, 30],
        'rf__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'RF 6: RandomForest + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# SVR MODELS
# ============================================================
# SVR MODEL 1: Simple SVR (just 'x')
# -------------------------------------------------------------
def run_svr_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    
# ============================================================
# SVR MODELS
# ============================================================
# SVR with RBF kernel (good for non-linear patterns)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  
# ============================================================
# SVR MODELS
# ============================================================
# SVR REQUIRES scaling!
        ('svr', SVR(kernel='rbf', C=1.0, gamma='scale', epsilon=0.1))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'SVR 1: Simple SVR (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# SVR MODEL 2: SVR + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_svr_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('svr', SVR(kernel='rbf', C=1.0, gamma='scale', epsilon=0.1))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'SVR 2: SVR + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# SVR MODEL 3: SVR + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_svr_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # kernel alternatives: 'linear', 'poly', 'sigmoid', rbf (Radial Basis Function) is the magic that lets SVR handle curves
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf'))
    ])
    
    # Hyperparameters for SVR
    # C: Regularization (higher = less penalty, more complex)
    # gamma: Influence of a single training point (higher = more influence, more complex)
    # epsilon: Width of the "tube" of acceptable error (larger = less sensitive to noise)
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__epsilon': [0.05, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'SVR 3: SVR + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# SVR MODEL 4: SVR + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_svr_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('svr', SVR(kernel='rbf'))
    ])
    
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__epsilon': [0.05, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'SVR 4: SVR + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# SVR MODEL 5: SVR + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_svr_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('svr', SVR(kernel='rbf'))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 0.1, 1],
        'svr__epsilon': [0.05, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'SVR 5: SVR + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# SVR MODEL 6: SVR + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_svr_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('svr', SVR(kernel='rbf'))
    ])
    
    param_grid = {
        'svr__C': [0.1, 1, 10],
        'svr__gamma': ['scale', 'auto', 0.1, 1],
        'svr__epsilon': [0.05, 0.1, 0.2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'SVR 6: SVR + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# GRADIENT BOOSTING MODELS
# ============================================================

# GRADIENT BOOSTING MODEL 1: Simple GBR (just 'x')
# -------------------------------------------------------------
def run_gbr_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Gradient Boosting builds trees sequentially, each correcting the previous errors
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('gbr', GradientBoostingRegressor(
            n_estimators=100, 
            learning_rate=0.1, 
            max_depth=3,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'GBR 1: Simple GradientBoosting (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# GRADIENT BOOSTING MODEL 2: GBR + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_gbr_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('gbr', GradientBoostingRegressor(
            n_estimators=100, 
            learning_rate=0.1, 
            max_depth=3,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'GBR 2: GradientBoosting + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# GRADIENT BOOSTING MODEL 3: GBR + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_gbr_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('gbr', GradientBoostingRegressor(random_state=42))
    ])
    
    # Hyperparameters for Gradient Boosting
    # n_estimators: Number of sequential trees
    # learning_rate: How much each tree contributes (shrinkage)
    # max_depth: Maximum depth of each tree
    # min_samples_split: Minimum samples required to split a node
    param_grid = {
        'gbr__n_estimators': [50, 100, 200],
        'gbr__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'gbr__max_depth': [3, 5, 7],
        'gbr__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'GBR 3: GradientBoosting + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# GRADIENT BOOSTING MODEL 4: GBR + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_gbr_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Gbr is a method that builds trees sequentially, where each new tree corrects the errors of the previous ones.
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('gbr', GradientBoostingRegressor(random_state=42))
    ])
    
    # gbr estimators: Number of sequential trees
    # learning rate: Each tree's contribution is scaled by this. Lower = more conservative, needs more trees
    # depth: Maximum depth of each tree. Shallower trees = weaker learners 
    # Minimum samples to split a node (branching). Higher = prevents overfitting.
    param_grid = {
        'gbr__n_estimators': [50, 100, 200],
        'gbr__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'gbr__max_depth': [3, 5, 7],
        'gbr__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'GBR 4: GradientBoosting + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# GRADIENT BOOSTING MODEL 5: GBR + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_gbr_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('gbr', GradientBoostingRegressor(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'gbr__n_estimators': [50, 100, 200],
        'gbr__learning_rate': [0.01, 0.05, 0.1],
        'gbr__max_depth': [3, 5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'GBR 5: GradientBoosting + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# GRADIENT BOOSTING MODEL 6: GBR + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_gbr_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('gbr', GradientBoostingRegressor(random_state=42))
    ])
    
    param_grid = {
        'gbr__n_estimators': [50, 100, 200],
        'gbr__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'gbr__max_depth': [3, 5, 7],
        'gbr__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'GBR 6: GradientBoosting + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# DECISION TREE MODELS
# ============================================================

# DECISION TREE MODEL 1: Simple DecisionTree (just 'x')
# -------------------------------------------------------------
def run_dt_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Decision Tree with default parameters
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'DT 1: Simple DecisionTree (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# DECISION TREE MODEL 2: DecisionTree + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_dt_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'DT 2: DecisionTree + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# DECISION TREE MODEL 3: DecisionTree + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_dt_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    # Hyperparameters for Decision Tree
    # max_depth: Maximum depth of the tree (controls complexity)
    # min_samples_split: Minimum samples required to split an internal node
    # min_samples_leaf: Minimum samples required to be at a leaf node
    param_grid = {
        'dt__max_depth': [None, 5, 10, 15, 20],
        'dt__min_samples_split': [2, 5, 10],
        'dt__min_samples_leaf': [1, 2, 4]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'DT 3: DecisionTree + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# DECISION TREE MODEL 4: DecisionTree + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_dt_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    param_grid = {
        'dt__max_depth': [None, 5, 10, 15, 20],
        'dt__min_samples_split': [2, 5, 10],
        'dt__min_samples_leaf': [1, 2, 4]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'DT 4: DecisionTree + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# DECISION TREE MODEL 5: DecisionTree + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_dt_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'dt__max_depth': [None, 5, 10, 15],
        'dt__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'DT 5: DecisionTree + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# DECISION TREE MODEL 6: DecisionTree + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_dt_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    param_grid = {
        'dt__max_depth': [None, 5, 10, 15, 20],
        'dt__min_samples_split': [2, 5, 10],
        'dt__min_samples_leaf': [1, 2, 4]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'DT 6: DecisionTree + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# XGBOOST MODELS
# ============================================================

# XGBOOST MODEL 1: Simple XGBoost (just 'x')
# -------------------------------------------------------------
def run_xgb_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # XGBoost with default parameters
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('xgb', XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
            verbosity=0  # Suppress warnings
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'XGB 1: Simple XGBoost (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# XGBOOST MODEL 2: XGBoost + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_xgb_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Verbosity: Suppresses XGBoost's training output (keeps your console clean).
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgb', XGBRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42,
            verbosity=0
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'XGB 2: XGBoost + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# XGBOOST MODEL 3: XGBoost + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_xgb_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('xgb', XGBRegressor(random_state=42, verbosity=0))
    ])
    
    # Hyperparameters for XGBoost
    # n_estimators: Number of boosting rounds
    # learning_rate: Step size shrinkage (eta)
    # max_depth: Maximum tree depth
    # subsample: Fraction of samples used per tree
    # colsample_bytree: Fraction of features used per tree
    param_grid = {
        'xgb__n_estimators': [50, 100, 200],
        'xgb__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'xgb__max_depth': [3, 5, 7],
        'xgb__subsample': [0.8, 1.0],
        'xgb__colsample_bytree': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'XGB 3: XGBoost + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# XGBOOST MODEL 4: XGBoost + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_xgb_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgb', XGBRegressor(random_state=42, verbosity=0))
    ])
    
    param_grid = {
        'xgb__n_estimators': [50, 100, 200],
        'xgb__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'xgb__max_depth': [3, 5, 7],
        'xgb__subsample': [0.8, 1.0],
        'xgb__colsample_bytree': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'XGB 4: XGBoost + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# XGBOOST MODEL 5: XGBoost + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_xgb_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('xgb', XGBRegressor(random_state=42, verbosity=0))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'xgb__n_estimators': [50, 100, 200],
        'xgb__learning_rate': [0.01, 0.05, 0.1],
        'xgb__max_depth': [3, 5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'XGB 5: XGBoost + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# XGBOOST MODEL 6: XGBoost + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_xgb_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgb', XGBRegressor(random_state=42, verbosity=0))
    ])
    
    param_grid = {
        'xgb__n_estimators': [50, 100, 200],
        'xgb__learning_rate': [0.01, 0.05, 0.1, 0.2],
        'xgb__max_depth': [3, 5, 7],
        'xgb__subsample': [0.8, 1.0],
        'xgb__colsample_bytree': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'XGB 6: XGBoost + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# ADABOOST MODELS
# ============================================================

# ADABOOST MODEL 1: Simple AdaBoost (just 'x')
# -------------------------------------------------------------
def run_ada_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # AdaBoost with default weak learner (decision stump)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('ada', AdaBoostRegressor(
            n_estimators=50,
            learning_rate=1.0,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'ADA 1: Simple AdaBoost (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# ADABOOST MODEL 2: AdaBoost + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_ada_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ada', AdaBoostRegressor(
            n_estimators=50,
            learning_rate=1.0,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'ADA 2: AdaBoost + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# ADABOOST MODEL 3: AdaBoost + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_ada_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ada', AdaBoostRegressor(random_state=42))
    ])
    
    # Hyperparameters for AdaBoost
    # n_estimators: Number of weak learners
    # learning_rate: Shrinkage factor (higher = more complex)
    # loss: Loss function ('linear', 'square', 'exponential'): How to measure errors (linear = absolute, square = squared, exponential = penalizes large errors heavily).
    param_grid = {
        'ada__n_estimators': [50, 100, 200],
        'ada__learning_rate': [0.5, 1.0, 1.5, 2.0],
        'ada__loss': ['linear', 'square', 'exponential']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'ADA 3: AdaBoost + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# ADABOOST MODEL 4: AdaBoost + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_ada_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ada', AdaBoostRegressor(random_state=42))
    ])
    
    param_grid = {
        'ada__n_estimators': [50, 100, 200],
        'ada__learning_rate': [0.5, 1.0, 1.5, 2.0],
        'ada__loss': ['linear', 'square', 'exponential']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'ADA 4: AdaBoost + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# ADABOOST MODEL 5: AdaBoost + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_ada_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ada', AdaBoostRegressor(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'ada__n_estimators': [50, 100, 200],
        'ada__learning_rate': [0.5, 1.0, 1.5],
        'ada__loss': ['linear', 'square']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'ADA 5: AdaBoost + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# ADABOOST MODEL 6: AdaBoost + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_ada_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ada', AdaBoostRegressor(random_state=42))
    ])
    
    param_grid = {
        'ada__n_estimators': [50, 100, 200],
        'ada__learning_rate': [0.5, 1.0, 1.5, 2.0],
        'ada__loss': ['linear', 'square', 'exponential']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'ADA 6: AdaBoost + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# HISTOGRAM GRADIENT BOOSTING MODELS
# ============================================================
# HISTOGRAM GRADIENT BOOSTING MODEL 1: Simple HistGBR (just 'x')
# -------------------------------------------------------------
def run_histgb_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # HistGradientBoosting is sklearn's fast GBT (like LightGBM)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('histgb', HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'HistGB 1: Simple HistGradientBoosting (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# HISTOGRAM GRADIENT BOOSTING MODEL 2: HistGB + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_histgb_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # max_iter the same as n_estimators
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('histgb', HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'HistGB 2: HistGradientBoosting + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# HISTOGRAM GRADIENT BOOSTING MODEL 3: HistGB + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_histgb_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('histgb', HistGradientBoostingRegressor(random_state=42))
    ])
    
    # Hyperparameters for HistGradientBoosting
    # max_iter: Number of boosting iterations (like n_estimators)
    # learning_rate: Shrinkage factor
    # max_depth: Maximum depth of trees
    # l2_regularization: Regularization strength (higher = more penalty)
    # min_samples_leaf: Minimum samples per leaf
    param_grid = {
        'histgb__max_iter': [50, 100, 200],
        'histgb__learning_rate': [0.05, 0.1, 0.2],
        'histgb__max_depth': [3, 5, 7],
        'histgb__l2_regularization': [0.0, 0.1, 1.0],
        'histgb__min_samples_leaf': [10, 20, 50]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'HistGB 3: HistGradientBoosting + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# HISTOGRAM GRADIENT BOOSTING MODEL 4: HistGB + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_histgb_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('histgb', HistGradientBoostingRegressor(random_state=42))
    ])
    
    param_grid = {
        'histgb__max_iter': [50, 100, 200],
        'histgb__learning_rate': [0.05, 0.1, 0.2],
        'histgb__max_depth': [3, 5, 7],
        'histgb__l2_regularization': [0.0, 0.1, 1.0],
        'histgb__min_samples_leaf': [10, 20, 50]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'HistGB 4: HistGradientBoosting + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# HISTOGRAM GRADIENT BOOSTING MODEL 5: HistGB + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_histgb_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('histgb', HistGradientBoostingRegressor(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'histgb__max_iter': [50, 100, 200],
        'histgb__learning_rate': [0.05, 0.1],
        'histgb__max_depth': [3, 5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'HistGB 5: HistGradientBoosting + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# HISTOGRAM GRADIENT BOOSTING MODEL 6: HistGB + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_histgb_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('histgb', HistGradientBoostingRegressor(random_state=42))
    ])
    
    param_grid = {
        'histgb__max_iter': [50, 100, 200],
        'histgb__learning_rate': [0.05, 0.1, 0.2],
        'histgb__max_depth': [3, 5, 7],
        'histgb__l2_regularization': [0.0, 0.1, 1.0],
        'histgb__min_samples_leaf': [10, 20, 50]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'HistGB 6: HistGradientBoosting + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# ELASTICNET MODELS
# ============================================================

# ELASTICNET MODEL 1: Simple ElasticNet (just 'x')
# -------------------------------------------------------------
def run_en_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # ElasticNet with default parameters (alpha=1.0, l1_ratio=0.5)

    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Scaling is critical for penalized linear models
        ('en', ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'EN 1: Simple ElasticNet (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# ELASTICNET MODEL 2: ElasticNet + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_en_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('en', ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'EN 2: ElasticNet + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# ELASTICNET MODEL 3: ElasticNet + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_en_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('en', ElasticNet(random_state=42))
    ])
    
    # Hyperparameters for ElasticNet
    # alpha: Regularization strength (higher = more regularization)
    # l1_ratio: Mixing parameter (0 = Ridge, 1 = Lasso). Whether to prefer sparse features (higher l1_ratio) or spread penalties (lower).
    param_grid = {
        'en__alpha': [0.01, 0.1, 1.0, 10.0],
        'en__l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'EN 3: ElasticNet + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# ELASTICNET MODEL 4: ElasticNet + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_en_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('en', ElasticNet(random_state=42))
    ])
    
    param_grid = {
        'en__alpha': [0.01, 0.1, 1.0, 10.0],
        'en__l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'EN 4: ElasticNet + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# ELASTICNET MODEL 5: ElasticNet + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_en_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('en', ElasticNet(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'en__alpha': [0.01, 0.1, 1.0, 10.0],
        'en__l1_ratio': [0.1, 0.5, 0.9, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'EN 5: ElasticNet + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# ELASTICNET MODEL 6: ElasticNet + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_en_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('en', ElasticNet(random_state=42))
    ])
    
    param_grid = {
        'en__alpha': [0.01, 0.1, 1.0, 10.0],
        'en__l1_ratio': [0.1, 0.5, 0.7, 0.9, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'EN 6: ElasticNet + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# MLP REGRESSOR MODELS
# ============================================================
# MLP REGRESSOR MODEL 1: Simple MLP (just 'x')
# -------------------------------------------------------------
def run_mlp_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Hidden layer: Architecture of the neural network (number of neurons per hidden layer)
    # Activation: 'relu', 'tanh', 'logistic',	How neurons fire. ReLU is popular for speed and performance.
    # Alpha: Penalty to prevent overfitting.
    # Learning rate: How fast the model learns. Too high = unstable; too low = slow.
    # Max iteration: How many passes over the data.
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # MLP REQUIRES scaling!
        ('mlp', MLPRegressor(
            hidden_layer_sizes=(100,),
            activation='relu',
            alpha=0.0001,
            learning_rate_init=0.001,
            max_iter=200,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'MLP 1: Simple MLP (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# MLP REGRESSOR MODEL 2: MLP + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_mlp_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('mlp', MLPRegressor(
            hidden_layer_sizes=(100,),
            activation='relu',
            alpha=0.0001,
            learning_rate_init=0.001,
            max_iter=200,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'MLP 2: MLP + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# MLP REGRESSOR MODEL 3: MLP + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_mlp_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(max_iter=500, random_state=42))
    ])
    
    # Hyperparameters for MLP
    # hidden_layer_sizes: Architecture of hidden layers (tuple)
    # activation: Activation function
    # alpha: L2 regularization penalty
    # learning_rate_init: Initial learning rate
    param_grid = {
        'mlp__hidden_layer_sizes': [(50,), (100,), (50, 50)],
        'mlp__activation': ['relu', 'tanh'],
        'mlp__alpha': [0.0001, 0.001, 0.01],
        'mlp__learning_rate_init': [0.001, 0.01]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'MLP 3: MLP + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# MLP REGRESSOR MODEL 4: MLP + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_mlp_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('mlp', MLPRegressor(max_iter=500, random_state=42))
    ])
    
    param_grid = {
        'mlp__hidden_layer_sizes': [(50,), (100,), (50, 50)],
        'mlp__activation': ['relu', 'tanh'],
        'mlp__alpha': [0.0001, 0.001, 0.01],
        'mlp__learning_rate_init': [0.001, 0.01]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'MLP 4: MLP + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# MLP REGRESSOR MODEL 5: MLP + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_mlp_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('mlp', MLPRegressor(max_iter=500, random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'mlp__hidden_layer_sizes': [(50,), (100,)],
        'mlp__activation': ['relu', 'tanh'],
        'mlp__alpha': [0.0001, 0.001],
        'mlp__learning_rate_init': [0.001, 0.01]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'MLP 5: MLP + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# MLP REGRESSOR MODEL 6: MLP + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_mlp_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('mlp', MLPRegressor(max_iter=500, random_state=42))
    ])
    
    param_grid = {
        'mlp__hidden_layer_sizes': [(50,), (100,), (50, 50)],
        'mlp__activation': ['relu', 'tanh'],
        'mlp__alpha': [0.0001, 0.001, 0.01],
        'mlp__learning_rate_init': [0.001, 0.01]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'MLP 6: MLP + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# EXTRA TREES MODELS
# ============================================================

# EXTRA TREES MODEL 1: Simple ExtraTrees (just 'x')
# -------------------------------------------------------------
def run_et_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # ExtraTrees with default parameters (100 trees)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('et', ExtraTreesRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'ET 1: Simple ExtraTrees (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# EXTRA TREES MODEL 2: ExtraTrees + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_et_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('et', ExtraTreesRegressor(
            n_estimators=100,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'ET 2: ExtraTrees + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# EXTRA TREES MODEL 3: ExtraTrees + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_et_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('et', ExtraTreesRegressor(random_state=42))
    ])
    
    # Hyperparameters for ExtraTrees
    # n_estimators: Number of trees
    # max_depth: Maximum depth of each tree
    # min_samples_split: Minimum samples to split
    # min_samples_leaf: Minimum samples at leaf
    # max_features: Number of features to consider for best split
    param_grid = {
        'et__n_estimators': [50, 100, 200],
        'et__max_depth': [None, 10, 20, 30],
        'et__min_samples_split': [2, 5, 10],
        'et__min_samples_leaf': [1, 2, 4],
        'et__max_features': ['sqrt', 'log2', None]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'ET 3: ExtraTrees + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# EXTRA TREES MODEL 4: ExtraTrees + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_et_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('et', ExtraTreesRegressor(random_state=42))
    ])
    
    param_grid = {
        'et__n_estimators': [50, 100, 200],
        'et__max_depth': [None, 10, 20, 30],
        'et__min_samples_split': [2, 5, 10],
        'et__min_samples_leaf': [1, 2, 4],
        'et__max_features': ['sqrt', 'log2', None]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'ET 4: ExtraTrees + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# EXTRA TREES MODEL 5: ExtraTrees + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_et_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('et', ExtraTreesRegressor(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'et__n_estimators': [50, 100, 200],
        'et__max_depth': [None, 10, 20],
        'et__min_samples_split': [2, 5, 10]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'ET 5: ExtraTrees + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# EXTRA TREES MODEL 6: ExtraTrees + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_et_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('et', ExtraTreesRegressor(random_state=42))
    ])
    
    param_grid = {
        'et__n_estimators': [50, 100, 200],
        'et__max_depth': [None, 10, 20, 30],
        'et__min_samples_split': [2, 5, 10],
        'et__min_samples_leaf': [1, 2, 4],
        'et__max_features': ['sqrt', 'log2', None]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'ET 6: ExtraTrees + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# LASSO MODELS
# ============================================================
# LASSO MODEL 1: Simple Lasso (just 'x')
# -------------------------------------------------------------
def run_lasso_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Lasso with default parameters (alpha=1.0)
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Scaling is critical for Lasso
        ('lasso', Lasso(alpha=1.0, random_state=42, max_iter=10000))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Lasso 1: Simple Lasso (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# LASSO MODEL 2: Lasso + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_lasso_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('lasso', Lasso(alpha=1.0, random_state=42, max_iter=10000))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Lasso 2: Lasso + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# LASSO MODEL 3: Lasso + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_lasso_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('lasso', Lasso(random_state=42, max_iter=10000))
    ])
    
    # Hyperparameters for Lasso
    # alpha: Regularization strength (higher = more sparsity), How aggressive to zero out unimportant features.
    # selection: 'cyclic' or 'random' (which coefficients to update), Whether to update features in order or randomly (random can be faster for large datasets)
    param_grid = {
        'lasso__alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
        'lasso__selection': ['cyclic', 'random']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Lasso 3: Lasso + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# LASSO MODEL 4: Lasso + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_lasso_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('lasso', Lasso(random_state=42, max_iter=10000))
    ])
    
    param_grid = {
        'lasso__alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
        'lasso__selection': ['cyclic', 'random']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Lasso 4: Lasso + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# LASSO MODEL 5: Lasso + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_lasso_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('lasso', Lasso(random_state=42, max_iter=10000))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'lasso__alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Lasso 5: Lasso + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# LASSO MODEL 6: Lasso + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_lasso_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('lasso', Lasso(random_state=42, max_iter=10000))
    ])
    
    param_grid = {
        'lasso__alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
        'lasso__selection': ['cyclic', 'random']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Lasso 6: Lasso + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# HUBER REGRESSOR MODELS
# ============================================================
# HUBER REGRESSOR MODEL 1: Simple Huber (just 'x')
# -------------------------------------------------------------
def run_huber_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Epsilon: Threshold for Huber loss. Errors smaller than epsilon use squared loss; errors larger use absolute loss. Higher = treats more points as "normal" (less robust).
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('huber', HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=100))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Huber 1: Simple Huber (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# HUBER REGRESSOR MODEL 2: Huber + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_huber_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('huber', HuberRegressor(epsilon=1.35, alpha=0.0001, max_iter=100))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Huber 2: Huber + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# HUBER REGRESSOR MODEL 3: Huber + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_huber_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('huber', HuberRegressor(max_iter=100))
    ])
    
    param_grid = {
        'huber__epsilon': [1.0, 1.35, 1.5, 2.0],
        'huber__alpha': [0.0001, 0.001, 0.01, 0.1]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Huber 3: Huber + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# HUBER REGRESSOR MODEL 4: Huber + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_huber_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('huber', HuberRegressor(max_iter=100))
    ])
    
    param_grid = {
        'huber__epsilon': [1.0, 1.35, 1.5, 2.0],
        'huber__alpha': [0.0001, 0.001, 0.01, 0.1]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Huber 4: Huber + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# HUBER REGRESSOR MODEL 5: Huber + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_huber_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('huber', HuberRegressor(max_iter=100))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'huber__epsilon': [1.0, 1.35, 1.5],
        'huber__alpha': [0.0001, 0.001, 0.01]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Huber 5: Huber + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# HUBER REGRESSOR MODEL 6: Huber + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_huber_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('huber', HuberRegressor(max_iter=100))
    ])
    
    param_grid = {
        'huber__epsilon': [1.0, 1.35, 1.5, 2.0],
        'huber__alpha': [0.0001, 0.001, 0.01, 0.1]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Huber 6: Huber + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# RIDGE MODELS
# ============================================================
# RIDGE MODEL 1: Simple Ridge (just 'x')
# -------------------------------------------------------------
def run_ridge_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Ridge with default alpha=1.0
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Scaling is critical for Ridge
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Ridge 1: Simple Ridge (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# RIDGE MODEL 2: Ridge + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_ridge_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Ridge 2: Ridge + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# RIDGE MODEL 3: Ridge + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_ridge_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    # Hyperparameter for Ridge: alpha (regularization strength)
    param_grid = {
        'ridge__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Ridge 3: Ridge + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# RIDGE MODEL 4: Ridge + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_ridge_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    param_grid = {
        'ridge__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Ridge 4: Ridge + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# RIDGE MODEL 5: Ridge + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_ridge_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'ridge__alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Ridge 5: Ridge + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# RIDGE MODEL 6: Ridge + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_ridge_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    param_grid = {
        'ridge__alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Ridge 6: Ridge + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# BAGGING REGRESSOR MODELS
# ============================================================
# BAGGING REGRESSOR MODEL 1: Simple Bagging (just 'x')
# -------------------------------------------------------------
def run_bagging_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Bagging with default DecisionTreeRegressor as base estimator
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('bag', BaggingRegressor(
            n_estimators=100,
            max_samples=1.0,
            max_features=1.0,
            bootstrap=True,
            bootstrap_features=False,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Bag 1: Simple Bagging (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# BAGGING REGRESSOR MODEL 2: Bagging + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_bagging_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('bag', BaggingRegressor(
            n_estimators=100,
            max_samples=1.0,
            max_features=1.0,
            bootstrap=True,
            bootstrap_features=False,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Bag 2: Bagging + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# BAGGING REGRESSOR MODEL 3: Bagging + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_bagging_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('bag', BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=42),
            random_state=42
        ))
    ])
    
    # Hyperparameters for Bagging
    # n_estimators: Number of base estimators
    # max_samples: Fraction of samples used for each estimator
    # max_features: Fraction of features used for each estimator
    # bootstrap: Whether to use bootstrap samples (sampling with replacement)
    param_grid = {
        'bag__n_estimators': [50, 100, 200],
        'bag__max_samples': [0.5, 0.7, 1.0],
        'bag__max_features': [0.5, 0.7, 1.0],
        'bag__bootstrap': [True, False]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Bag 3: Bagging + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# BAGGING REGRESSOR MODEL 4: Bagging + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_bagging_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('bag', BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=42),
            random_state=42
        ))
    ])
    
    param_grid = {
        'bag__n_estimators': [50, 100, 200],
        'bag__max_samples': [0.5, 0.7, 1.0],
        'bag__max_features': [0.5, 0.7, 1.0],
        'bag__bootstrap': [True, False]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Bag 4: Bagging + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# BAGGING REGRESSOR MODEL 5: Bagging + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_bagging_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('bag', BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=42),
            random_state=42
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'bag__n_estimators': [50, 100, 200],
        'bag__max_samples': [0.5, 0.7, 1.0],
        'bag__max_features': [0.5, 0.7, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Bag 5: Bagging + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# BAGGING REGRESSOR MODEL 6: Bagging + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_bagging_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('bag', BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=42),
            random_state=42
        ))
    ])
    
    param_grid = {
        'bag__n_estimators': [50, 100, 200],
        'bag__max_samples': [0.5, 0.7, 1.0],
        'bag__max_features': [0.5, 0.7, 1.0],
        'bag__bootstrap': [True, False]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Bag 6: Bagging + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# GAUSSIAN PROCESS REGRESSOR MODELS
# ============================================================
# GAUSSIAN PROCESS REGRESSOR MODEL 1: Simple GPR (just 'x')
# -------------------------------------------------------------
def run_gpr_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Gaussian Process with RBF kernel
    # Omitting the (1.0 *) and having just (RBF(...)) fixes the height to exactly 1.0 forever, which is bad if your y is not around ±1.
    # RBF measures similarities between two points
    # length_scale=1.0, how far things are related to each other
    # Noise level: 0.1 (very clean data), 10.0 (very noisy data).
    kernel = 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    
    
    # Alpha adds jitter, not as strong as noise
    # n restarts: how many random points to start from until we come up with the best answer
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # GPR REQUIRES scaling!
        ('gpr', GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-10,
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'GPR 1: Simple GaussianProcess (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# GAUSSIAN PROCESS REGRESSOR MODEL 2: GPR + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_gpr_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    kernel = 1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('gpr', GaussianProcessRegressor(
            kernel=kernel,
            alpha=1e-10,
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'GPR 2: GaussianProcess + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# GAUSSIAN PROCESS REGRESSOR MODEL 3: GPR + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_gpr_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    # Hyperparameters for GaussianProcess
    # kernel: Different kernel functions to try
    # alpha: Regularization parameter (noise level)
    # nu=1.5 → function is rough enough to have sudden slope changes. 
    # nu=2.5 → function is smoother, allowing gradual acceleration changes.
    # 1: Infinitely smooth, moderate range (1.0), moderate noise (1.0). Amplitude is fixed to 1.0 (cannot change).
    # 2: Matérn with nu=1.5 = function is only once-differentiable (allows slight kinks). Same range and noise.
    # 3: Infinitely smooth, but very short range (0.5) = wiggly and fast-changing. Lower noise (0.5).
    # 4: Matérn with nu=2.5 = twice-differentiable (smoother than 1.5, but rougher than RBF). Short range (0.5), low noise (0.5).
    
    param_grid = {
        'gpr__kernel': [
            RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
            Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1.0),
            RBF(length_scale=0.5) + WhiteKernel(noise_level=0.5),
            Matern(length_scale=0.5, nu=2.5) + WhiteKernel(noise_level=0.5)
        ],
        'gpr__alpha': [1e-10, 1e-8, 1e-6]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'GPR 3: GaussianProcess + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': str(grid_search.best_params_),  # Convert to string for readability
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# GAUSSIAN PROCESS REGRESSOR MODEL 4: GPR + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_gpr_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('gpr', GaussianProcessRegressor(
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    param_grid = {
        'gpr__kernel': [
            RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
            Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1.0),
            RBF(length_scale=0.5) + WhiteKernel(noise_level=0.5),
            Matern(length_scale=0.5, nu=2.5) + WhiteKernel(noise_level=0.5)
        ],
        'gpr__alpha': [1e-10, 1e-8, 1e-6]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'GPR 4: GaussianProcess + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': str(grid_search.best_params_),
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# GAUSSIAN PROCESS REGRESSOR MODEL 5: GPR + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_gpr_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('gpr', GaussianProcessRegressor(
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'gpr__kernel': [
            RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
            Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1.0)
        ],
        'gpr__alpha': [1e-10, 1e-8]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'GPR 5: GaussianProcess + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': str(grid_search.best_params_),
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# GAUSSIAN PROCESS REGRESSOR MODEL 6: GPR + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_gpr_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('gpr', GaussianProcessRegressor(
            n_restarts_optimizer=5,
            random_state=42
        ))
    ])
    
    param_grid = {
        'gpr__kernel': [
            RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0),
            Matern(length_scale=1.0, nu=1.5) + WhiteKernel(noise_level=1.0),
            RBF(length_scale=0.5) + WhiteKernel(noise_level=0.5),
            Matern(length_scale=0.5, nu=2.5) + WhiteKernel(noise_level=0.5)
        ],
        'gpr__alpha': [1e-10, 1e-8, 1e-6]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'GPR 6: GaussianProcess + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': str(grid_search.best_params_),
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# SGD REGRESSOR MODELS
# ============================================================

# SGD REGRESSOR MODEL 1: Simple SGD (just 'x')
# -------------------------------------------------------------
def run_sgd_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    """   
    -SGDRegressor with default parameters
    
    -Squared error = (actual - predicted)². It heavily punishes large errors (outliers have huge influence). It assumes the data has normally distributed noise.
    
    -Penalty: L2 regularization (Ridge) adds the squared sum of coefficients to the loss.  'l1' (Lasso – forces some coefficients to exactly zero, good for feature selection), 'elasticnet' (a mix of both)
    
    -Alpha: What it is: The multiplier on the penalty term, 0.0001 = very weak regularization.
    
    -'invscaling' = learning rate starts at eta0 and gradually decreases:
    
    - eta0 is the starting step for learning rate, 0.1 (aggressive), 0.001 (ultra-cautious).
    
    """
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # SGD REQUIRES scaling!
        ('sgd', SGDRegressor(
            loss='squared_error',
            penalty='l2',
            alpha=0.0001,
            learning_rate='invscaling',
            eta0=0.01,
            max_iter=1000,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'SGD 1: Simple SGD (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# SGD REGRESSOR MODEL 2: SGD + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_sgd_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('sgd', SGDRegressor(
            loss='squared_error',
            penalty='l2',
            alpha=0.0001,
            learning_rate='invscaling',
            eta0=0.01,
            max_iter=1000,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'SGD 2: SGD + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# SGD REGRESSOR MODEL 3: SGD + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_sgd_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('sgd', SGDRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    # Hyperparameters for SGDRegressor
    # Squared_error: The screaming scale – the further you are, the louder it yells.
    # Huber: The calm scale
    # Eosilon insensitive: Ignores errors smaller than epsilon (default 0.1). Only penalizes errors above that. 
    # penalty: l2 is eveyone is with us, l1 is your either with us or against us, and elasticnet is the weakest are not with us
    # alpha: 0.0001 – very weak, model almost unregularized
    # learning_rates:
    # Constant: Walking at the exact same stride length from start to finish – fine if you know the distance, but you'll likely overshoot the target.
    # Optimal: A GPS that calculates the perfect step distance automatically – but often gets it wrong.
    # invscaling: Sprinting then tiptoeing – fast to cover ground, slow to not overshoot the finish line.
    # Adaptive:  keeps the same stride until he realizes he's stuck, then cuts his stride in half to squeeze through.
    param_grid = {
        'sgd__loss': ['squared_error', 'huber', 'epsilon_insensitive'],
        'sgd__penalty': ['l2', 'l1', 'elasticnet'],
        'sgd__alpha': [0.0001, 0.001, 0.01, 0.1],
        'sgd__learning_rate': ['constant', 'optimal', 'invscaling', 'adaptive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'SGD 3: SGD + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# SGD REGRESSOR MODEL 4: SGD + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_sgd_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('sgd', SGDRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    param_grid = {
        'sgd__loss': ['squared_error', 'huber', 'epsilon_insensitive'],
        'sgd__penalty': ['l2', 'l1', 'elasticnet'],
        'sgd__alpha': [0.0001, 0.001, 0.01, 0.1],
        'sgd__learning_rate': ['constant', 'optimal', 'invscaling', 'adaptive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'SGD 4: SGD + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# SGD REGRESSOR MODEL 5: SGD + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_sgd_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('sgd', SGDRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'sgd__loss': ['squared_error', 'huber'],
        'sgd__penalty': ['l2', 'l1'],
        'sgd__alpha': [0.0001, 0.001, 0.01],
        'sgd__learning_rate': ['constant', 'invscaling']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'SGD 5: SGD + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# SGD REGRESSOR MODEL 6: SGD + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_sgd_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('sgd', SGDRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    param_grid = {
        'sgd__loss': ['squared_error', 'huber', 'epsilon_insensitive'],
        'sgd__penalty': ['l2', 'l1', 'elasticnet'],
        'sgd__alpha': [0.0001, 0.001, 0.01, 0.1],
        'sgd__learning_rate': ['constant', 'optimal', 'invscaling', 'adaptive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'SGD 6: SGD + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# KERNEL RIDGE REGRESSOR MODELS
# ============================================================
# KERNEL RIDGE REGRESSOR

# KERNEL RIDGE MODEL 1: Simple KernelRidge (just 'x')
def run_kr_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # rbf: Radar ping – the closer two points are, the more they "see" each other. Similarity drops smoothly with distance.
    # alpha: It penalizes the squared norm of the coefficients in the kernel space.
    # gamma: The radius of the spotlight shining from each training point. 0.01 – a huge floodlight that covers the whole room. 10.0 – a tiny laser pointer that only affects its immediate neighbor.
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('kr', KernelRidge(kernel='rbf', alpha=1.0, gamma=None))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'KR 1: Simple KernelRidge (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# KERNEL RIDGE MODEL 2: KernelRidge + OneHotEncoder (x, label, color)
def run_kr_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('kr', KernelRidge(kernel='rbf', alpha=1.0, gamma=None))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'KR 2: KernelRidge + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# KERNEL RIDGE MODEL 3: KernelRidge + GridSearchCV (just 'x')
def run_kr_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('kr', KernelRidge())
    ])
    
    # poly: A magnifying glass that looks at the product of features. It sees interactions like x¹*y¹, x²*y², etc., depending on the degree.
    # sigmoid: A dimmer switch – smoothly fades from -1 to +1 based on the dot product. Acts like a shallow neural net.
    param_grid = {
        'kr__kernel': ['rbf', 'poly', 'sigmoid'],
        'kr__alpha': [0.01, 0.1, 1.0, 10.0],
        'kr__gamma': [None, 0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'KR 3: KernelRidge + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# KERNEL RIDGE MODEL 4: KernelRidge + GridSearchCV + OneHotEncoder (x, label, color)
def run_kr_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('kr', KernelRidge())
    ])
    
    param_grid = {
        'kr__kernel': ['rbf', 'poly', 'sigmoid'],
        'kr__alpha': [0.01, 0.1, 1.0, 10.0],
        'kr__gamma': [None, 0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'KR 4: KernelRidge + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# KERNEL RIDGE MODEL 5: KernelRidge + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_kr_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('kr', KernelRidge())
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'kr__kernel': ['rbf', 'poly'],
        'kr__alpha': [0.01, 0.1, 1.0],
        'kr__gamma': [None, 0.01, 0.1, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'KR 5: KernelRidge + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# KERNEL RIDGE MODEL 6: KernelRidge + All Features + GridSearchCV (x, label, color, batch)
def run_kr_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('kr', KernelRidge())
    ])
    
    param_grid = {
        'kr__kernel': ['rbf', 'poly', 'sigmoid'],
        'kr__alpha': [0.01, 0.1, 1.0, 10.0],
        'kr__gamma': [None, 0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'KR 6: KernelRidge + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# BAYESIAN RIDGE REGRESSOR MODELS
# ============================================================
# BAYESIAN RIDGE REGRESSOR

# BAYESIAN RIDGE MODEL 1: Simple BayesianRidge (just 'x')
def run_br_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    # alpha_1 (shape) and alpha_2 (rate) define a Gamma prior.
    # lambda, Hyper-prior shape(_1) or rate(_2) for coefficient precision
    # 1e-6 means "I have almost no prior belief – let the data tell me how fuzzy the ruler is".
    # Grid alternatives: 1e-5, 1e-4, 1e-3 – increasingly stronger prior beliefs that the noise precision is larger (i.e., noise is smaller).
    # fit_intercept: Whether your ruler has a zero offset. True means "my ruler can start at any baseline". False means "my ruler must start exactly at zero".
    # max_iter: You are allowed to adjust your beliefs for 300 iterations max. If you haven't made up your mind by then, you're forced to stop.
    # tol: 1e-3 is a moderate precision – it stops when the model is "good enough". Lower values (1e-6) would wait for more precise convergence. 1e-6 (more precise, slower), 1e-2 (faster, less precise).
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('br', BayesianRidge(
            alpha_1=1e-6, alpha_2=1e-6,
            lambda_1=1e-6, lambda_2=1e-6,
            fit_intercept=True,
            max_iter=300,
            tol=1e-3
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'BR 1: Simple BayesianRidge (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# BAYESIAN RIDGE MODEL 2: BayesianRidge + OneHotEncoder (x, label, color)
def run_br_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('br', BayesianRidge(
            alpha_1=1e-6, alpha_2=1e-6,
            lambda_1=1e-6, lambda_2=1e-6,
            fit_intercept=True,
            max_iter=300,
            tol=1e-3
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'BR 2: BayesianRidge + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# BAYESIAN RIDGE MODEL 3: BayesianRidge + GridSearchCV (just 'x')
def run_br_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('br', BayesianRidge(max_iter=300, tol=1e-3))
    ])
    
    param_grid = {
        'br__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'BR 3: BayesianRidge + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# BAYESIAN RIDGE MODEL 4: BayesianRidge + GridSearchCV + OneHotEncoder (x, label, color)
def run_br_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('br', BayesianRidge(max_iter=300, tol=1e-3))
    ])
    
    param_grid = {
        'br__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'BR 4: BayesianRidge + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# BAYESIAN RIDGE MODEL 5: BayesianRidge + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_br_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('br', BayesianRidge(max_iter=300, tol=1e-3))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'br__alpha_1': [1e-6, 1e-5, 1e-4],
        'br__lambda_1': [1e-6, 1e-5, 1e-4]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'BR 5: BayesianRidge + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# BAYESIAN RIDGE MODEL 6: BayesianRidge + All Features + GridSearchCV (x, label, color, batch)
def run_br_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('br', BayesianRidge(max_iter=300, tol=1e-3))
    ])
    
    param_grid = {
        'br__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'br__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'BR 6: BayesianRidge + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# THEIL-SEN REGRESSOR MODELS
# ============================================================
# THEIL-SEN REGRESSOR
# --------------------

# THEIL-SEN MODEL 1: Simple TheilSen (just 'x')
def run_ts_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # subsamples: The number of random data points chosen to fit a linear model in each iteration. Theil-Sen works by fitting many lines to random subsets and taking the median of their slopes. 10, 20, 50 – these force the model to use more points per subset, making each slope estimate more stable but slower to compute

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ts', TheilSenRegressor(
            n_subsamples=None,   # auto = n_features * (n_features+1) // 2
            max_iter=300,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'TS 1: Simple TheilSen (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# THEIL-SEN MODEL 2: TheilSen + OneHotEncoder (x, label, color)
def run_ts_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ts', TheilSenRegressor(
            n_subsamples=None,
            max_iter=300,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'TS 2: TheilSen + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# THEIL-SEN MODEL 3: TheilSen + GridSearchCV (just 'x')
def run_ts_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ts', TheilSenRegressor(random_state=42))
    ])
    
    # Hyperparameters: n_subsamples (number of subsets), max_iter, tol
    param_grid = {
        'ts__n_subsamples': [None, 10, 20, 50],
        'ts__max_iter': [300, 500, 1000],
        'ts__tol': [1e-4, 1e-3, 1e-2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'TS 3: TheilSen + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# THEIL-SEN MODEL 4: TheilSen + GridSearchCV + OneHotEncoder (x, label, color)
def run_ts_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ts', TheilSenRegressor(random_state=42))
    ])
    
    param_grid = {
        'ts__n_subsamples': [None, 10, 20, 50],
        'ts__max_iter': [300, 500, 1000],
        'ts__tol': [1e-4, 1e-3, 1e-2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'TS 4: TheilSen + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# THEIL-SEN MODEL 5: TheilSen + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_ts_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ts', TheilSenRegressor(random_state=42))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'ts__n_subsamples': [None, 20],
        'ts__max_iter': [300, 500],
        'ts__tol': [1e-4, 1e-3]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'TS 5: TheilSen + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# THEIL-SEN MODEL 6: TheilSen + All Features + GridSearchCV (x, label, color, batch)
def run_ts_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ts', TheilSenRegressor(random_state=42))
    ])
    
    param_grid = {
        'ts__n_subsamples': [None, 10, 20, 50],
        'ts__max_iter': [300, 500, 1000],
        'ts__tol': [1e-4, 1e-3, 1e-2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'TS 6: TheilSen + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# RANSAC REGRESSOR MODELS
# ============================================================
# RANSAC REGRESSOR 

# RANSAC MODEL 1: Simple RANSAC (just 'x')
def run_ransac_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # samples: The minimum number of data points to randomly select in each iteration to fit the base estimator. Can be an integer (absolute count) or a float (fraction of total). 0.5 means "use 50% of the data in each random subset". Larger values (e.g., 0.9) mean each trial uses most of the data, leading to slower but more representative subsets. Smaller values (e.g., 0.3) mean faster trials but a higher chance of picking purely bad points.

    # residual_threshold: The maximum absolute residual (error) a point can have to be considered an inlier. 5.0 means any point whose predicted y differs from actual y by more than 5.0 is an outlier. Small values (1.0) – very strict; only the best-fitting points are kept, may discard good data. Large values (10.0) – lenient; more points are kept, might let outliers sneak in.
    
    # max_trials:  The maximum number of random subset selections the algorithm will try before stopping

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ransac', RANSACRegressor(
            estimator=LinearRegression(),
            min_samples=0.5,
            residual_threshold=5.0,
            max_trials=100,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'RANSAC 1: Simple RANSAC (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# RANSAC MODEL 2: RANSAC + OneHotEncoder (x, label, color)
def run_ransac_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ransac', RANSACRegressor(
            estimator=LinearRegression(),
            min_samples=0.5,
            residual_threshold=5.0,
            max_trials=100,
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'RANSAC 2: RANSAC + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# RANSAC MODEL 3: RANSAC + GridSearchCV (just 'x')
def run_ransac_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ransac', RANSACRegressor(
            estimator=LinearRegression(),
            random_state=42
        ))
    ])
    
    param_grid = {
        'ransac__min_samples': [0.5, 0.7, 0.9],
        'ransac__residual_threshold': [1.0, 3.0, 5.0, 10.0],
        'ransac__max_trials': [100, 200, 500]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'RANSAC 3: RANSAC + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# RANSAC MODEL 4: RANSAC + GridSearchCV + OneHotEncoder (x, label, color)
def run_ransac_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ransac', RANSACRegressor(
            estimator=LinearRegression(),
            random_state=42
        ))
    ])
    
    param_grid = {
        'ransac__min_samples': [0.5, 0.7, 0.9],
        'ransac__residual_threshold': [1.0, 3.0, 5.0, 10.0],
        'ransac__max_trials': [100, 200, 500]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'RANSAC 4: RANSAC + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# RANSAC MODEL 5: RANSAC + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_ransac_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ransac', RANSACRegressor(
            estimator=LinearRegression(),
            random_state=42
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'ransac__min_samples': [0.5, 0.7],
        'ransac__residual_threshold': [1.0, 3.0, 5.0],
        'ransac__max_trials': [100, 200]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'RANSAC 5: RANSAC + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# RANSAC MODEL 6: RANSAC + All Features + GridSearchCV (x, label, color, batch)
def run_ransac_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ransac', RANSACRegressor(
            estimator=LinearRegression(),
            random_state=42
        ))
    ])
    
    param_grid = {
        'ransac__min_samples': [0.5, 0.7, 0.9],
        'ransac__residual_threshold': [1.0, 3.0, 5.0, 10.0],
        'ransac__max_trials': [100, 200, 500]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'RANSAC 6: RANSAC + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# ORTHOGONAL MATCHING PURSUIT REGRESSOR MODELS
# ============================================================
# ORTHOGONAL MATCHING PURSUIT REGRESSOR
# --------------------------------------

# OMP MODEL 1: Simple OMP (just 'x')
def run_omp_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # n_nonzero_coefs: The target number of non-zero weights in the final linear model. You are allowed to pick only the most important ingredients for your recipe. None = "I'll just use however many ingredients seem reasonable (around 10% of my pantry)". 1 = "I'm only using the absolute #1 most important spice". 5 = "I'll use the top 5 spices". Grid alternatives: 1, 2, 3, 4, 5, None – tests sparsity levels from super sparse (1 feature) to letting the algorithm decide (None).
    
    # tol: Your perfectionism level. 1e-5 = "I won't stop until I'm 99.999% perfect". 1e-2 = "I'm fine with being 99% accurate – let's stop early". 1e-5 – very strict; waits until residual is tiny, may select more features. 1e-2 – loose; stops when residual is "good enough", may select fewer features.
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('omp', OrthogonalMatchingPursuit(
            n_nonzero_coefs=None,   # None means use 'auto' behavior
            tol=1e-4,
            fit_intercept=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'OMP 1: Simple OMP (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# OMP MODEL 2: OMP + OneHotEncoder (x, label, color)
def run_omp_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('omp', OrthogonalMatchingPursuit(
            n_nonzero_coefs=None,
            tol=1e-4,
            fit_intercept=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'OMP 2: OMP + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# OMP MODEL 3: OMP + GridSearchCV (just 'x')
def run_omp_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('omp', OrthogonalMatchingPursuit(
            fit_intercept=True
        ))
    ])
    
    # Hyperparameters: n_nonzero_coefs (number of non-zero coefficients to keep)
    # tol: stopping criterion (residual norm)
    # When n_nonzero_coefs is None, OMP uses 'auto' (min(n_features//2, 1) but that's not tunable via grid)
    # We'll set it to specific numbers
    param_grid = {
        'omp__n_nonzero_coefs': [1, 2, 3, 4, 5, None],
        'omp__tol': [1e-5, 1e-4, 1e-3, 1e-2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'OMP 3: OMP + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# OMP MODEL 4: OMP + GridSearchCV + OneHotEncoder (x, label, color)
def run_omp_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('omp', OrthogonalMatchingPursuit(
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'omp__n_nonzero_coefs': [1, 2, 3, 4, 5, None],
        'omp__tol': [1e-5, 1e-4, 1e-3, 1e-2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'OMP 4: OMP + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# OMP MODEL 5: OMP + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_omp_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('omp', OrthogonalMatchingPursuit(
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'omp__n_nonzero_coefs': [1, 2, 3, 4, None],
        'omp__tol': [1e-5, 1e-4, 1e-3]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'OMP 5: OMP + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# OMP MODEL 6: OMP + All Features + GridSearchCV (x, label, color, batch)
def run_omp_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('omp', OrthogonalMatchingPursuit(
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'omp__n_nonzero_coefs': [1, 2, 3, 4, 5, None],
        'omp__tol': [1e-5, 1e-4, 1e-3, 1e-2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'OMP 6: OMP + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# ARD REGRESSION MODELS
# ============================================================
# ARD REGRESSION (Automatic Relevance Determination)

# ARD MODEL 1: Simple ARD (just 'x')
def run_ard_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    # Compute score: You are baking a cake and checking the oven temperature every 30 seconds (True) vs only checking at the very end (False).
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ard', ARDRegression(
            max_iter=300,           # corrected from n_iter
            tol=1e-3,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
            compute_score=False,
            threshold_lambda=1e4,
            fit_intercept=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'ARD 1: Simple ARD (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# ARD MODEL 2: ARD + OneHotEncoder (x, label, color)
def run_ard_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ard', ARDRegression(
            max_iter=300,
            tol=1e-3,
            alpha_1=1e-6,
            alpha_2=1e-6,
            lambda_1=1e-6,
            lambda_2=1e-6,
            compute_score=False,
            threshold_lambda=1e4,
            fit_intercept=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'ARD 2: ARD + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# ARD MODEL 3: ARD + GridSearchCV (just 'x')
def run_ard_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('ard', ARDRegression(
            max_iter=300,
            tol=1e-3,
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'ard__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__threshold_lambda': [1e4, 1e5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'ARD 3: ARD + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# ARD MODEL 4: ARD + GridSearchCV + OneHotEncoder (x, label, color)
def run_ard_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ard', ARDRegression(
            max_iter=300,
            tol=1e-3,
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'ard__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__threshold_lambda': [1e4, 1e5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'ARD 4: ARD + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ARD MODEL 5: ARD + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_ard_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ard', ARDRegression(
            max_iter=300,
            tol=1e-3,
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'ard__alpha_1': [1e-6, 1e-5, 1e-4],
        'ard__lambda_1': [1e-6, 1e-5, 1e-4],
        'ard__threshold_lambda': [1e4, 1e5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'ARD 5: ARD + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# ARD MODEL 6: ARD + All Features + GridSearchCV (x, label, color, batch)
def run_ard_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('ard', ARDRegression(
            max_iter=300,
            tol=1e-3,
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'ard__alpha_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__alpha_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__lambda_1': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__lambda_2': [1e-6, 1e-5, 1e-4, 1e-3],
        'ard__threshold_lambda': [1e4, 1e5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'ARD 6: ARD + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# QUANTILE REGRESSOR MODELS
# ============================================================
# QUANTILE REGRESSOR
# ------------------

# QUANTILE MODEL 1: Simple QuantileRegressor (just 'x') - median (quantile=0.5)
def run_qr_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # quantile: The specific quantile of the conditional distribution that the model predicts. 0.5 – predicts the median. 0.25 – predicts the 25th percentile (lower quartile). 0.75 – predicts the 75th percentile (upper quartile).

    # solver: The GPS navigation system you use to find the best route. 'highs' is the latest, fastest GPS with real-time traffic data. Alternatives (scikit-learn supports): 'interior-point' – older solver, slower on large data. 'revised simplex' – slower but can be more numerically stable for very small problems.

    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('qr', QuantileRegressor(
            quantile=0.5,
            alpha=1.0,
            solver='highs',   # 'highs' is fast and robust (requires scipy>=1.6)
            fit_intercept=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'QR 1: Simple QuantileRegressor (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# QUANTILE MODEL 2: QuantileRegressor + OneHotEncoder (x, label, color)
def run_qr_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('qr', QuantileRegressor(
            quantile=0.5,
            alpha=1.0,
            solver='highs',
            fit_intercept=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'QR 2: QuantileRegressor + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# QUANTILE MODEL 3: QuantileRegressor + GridSearchCV (just 'x')
def run_qr_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('qr', QuantileRegressor(
            solver='highs',
            fit_intercept=True
        ))
    ])
    
    # Hyperparameters: quantile (which quantile to predict), alpha (regularization)
    param_grid = {
        'qr__quantile': [0.25, 0.5, 0.75],   # lower, median, upper quantiles
        'qr__alpha': [0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'QR 3: QuantileRegressor + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# QUANTILE MODEL 4: QuantileRegressor + GridSearchCV + OneHotEncoder (x, label, color)
def run_qr_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('qr', QuantileRegressor(
            solver='highs',
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'qr__quantile': [0.25, 0.5, 0.75],
        'qr__alpha': [0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'QR 4: QuantileRegressor + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# QUANTILE MODEL 5: QuantileRegressor + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_qr_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('qr', QuantileRegressor(
            solver='highs',
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'qr__quantile': [0.25, 0.5, 0.75],
        'qr__alpha': [0.01, 0.1, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'QR 5: QuantileRegressor + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# QUANTILE MODEL 6: QuantileRegressor + All Features + GridSearchCV (x, label, color, batch)
def run_qr_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('qr', QuantileRegressor(
            solver='highs',
            fit_intercept=True
        ))
    ])
    
    param_grid = {
        'qr__quantile': [0.25, 0.5, 0.75],
        'qr__alpha': [0.01, 0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'QR 6: QuantileRegressor + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# PASSIVE AGGRESSIVE REGRESSOR MODELS
# ============================================================
# PASSIVE AGGRESSIVE REGRESSOR
# ----------------------------

# MODEL 1: Simple PassiveAggressive (just 'x')
def run_par_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('par', PassiveAggressiveRegressor(
            C=1.0,
            epsilon=0.1,
            fit_intercept=True,
            max_iter=1000,
            tol=1e-3,
            loss='epsilon_insensitive',
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'PAR 1: Simple PassiveAggressive (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# MODEL 2: PassiveAggressive + OneHotEncoder (x, label, color)
def run_par_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # C: The aggressiveness of a security guard. C=1.0 – the guard is moderately strict. C=0.01 – the guard is super chill, lets almost anyone pass (strong shrinkage). C=10.0 – the guard tackles you immediately (no shrinkage, very flexible).
    
    # epsilon:  Your tolerance for minor mistakes. 0.1 means "I won't get angry if you're off by less than 0.1 units". 0.01 means "I'm very picky – even a 0.01 error annoys me". 1.0 means "I'm super chill – don't bother me unless you're off by a full 1.0".
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('par', PassiveAggressiveRegressor(
            C=1.0,
            epsilon=0.1,
            fit_intercept=True,
            max_iter=1000,
            tol=1e-3,
            loss='epsilon_insensitive',
            random_state=42
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'PAR 2: PassiveAggressive + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# MODEL 3: PassiveAggressive + GridSearchCV (just 'x')
def run_par_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('par', PassiveAggressiveRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    # Hyperparameters: C (regularization), epsilon (insensitivity), loss
    # par_loss:'epsilon_insensitive' – loss = max(0, |error| - epsilon). Errors inside epsilon are ignored entirely. 'squared_epsilon_insensitive' – loss = max(0, |error| - epsilon)^2. Errors outside epsilon are squared, so large errors are punished much more heavily.
    param_grid = {
        'par__C': [0.01, 0.1, 1.0, 10.0],
        'par__epsilon': [0.01, 0.1, 0.5, 1.0],
        'par__loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'PAR 3: PassiveAggressive + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# MODEL 4: PassiveAggressive + GridSearchCV + OneHotEncoder (x, label, color)
def run_par_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('par', PassiveAggressiveRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    param_grid = {
        'par__C': [0.01, 0.1, 1.0, 10.0],
        'par__epsilon': [0.01, 0.1, 0.5, 1.0],
        'par__loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'PAR 4: PassiveAggressive + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# MODEL 5: PassiveAggressive + PolynomialFeatures + GridSearchCV (x, x², x³)
def run_par_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('par', PassiveAggressiveRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'par__C': [0.01, 0.1, 1.0],
        'par__epsilon': [0.01, 0.1, 0.5],
        'par__loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'PAR 5: PassiveAggressive + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# MODEL 6: PassiveAggressive + All Features + GridSearchCV (x, label, color, batch)
def run_par_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('par', PassiveAggressiveRegressor(
            max_iter=1000,
            tol=1e-3,
            random_state=42
        ))
    ])
    
    param_grid = {
        'par__C': [0.01, 0.1, 1.0, 10.0],
        'par__epsilon': [0.01, 0.1, 0.5, 1.0],
        'par__loss': ['epsilon_insensitive', 'squared_epsilon_insensitive']
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'PAR 6: PassiveAggressive + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# VOTING REGRESSOR MODELS
# ============================================================
# VOTING REGRESSOR MODEL 1: Simple Voting (just 'x')
# -------------------------------------------------------------
def run_voting_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Define base estimators (a mix of different model types)
    # Note: Each estimator must be a pipeline with its own preprocessing
    # For simple case, we use scaled data for all
    
    # Base estimator 1: Ridge
    ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    # Base estimator 2: Decision Tree (captures non-linearity)
    dt_pipe = Pipeline([
        ('scaler', StandardScaler()),  # Not needed for trees but keeps consistent
        ('dt', DecisionTreeRegressor(max_depth=5, random_state=42))
    ])
    
    # Base estimator 3: KNN (captures local patterns)
    knn_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=5))
    ])
    
    # VotingRegressor combines them by averaging
    pipeline = VotingRegressor([
        ('ridge', ridge_pipe),
        ('dt', dt_pipe),
        ('knn', knn_pipe)
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Vote 1: Simple Voting (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# VOTING REGRESSOR MODEL 2: Voting + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_voting_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Preprocessor for categorical features
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Base estimator 1: Ridge (linear)
    ridge_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    # Base estimator 2: Random Forest (ensemble tree)
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, n_estimators=100, random_state=42))
    ])
    
    # Base estimator 3: Decision Tree (single tree)
    dt_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(max_depth=5, random_state=42))
    ])
    
    # VotingRegressor combines them
    pipeline = VotingRegressor([
        ('ridge', ridge_pipe),
        ('rf', rf_pipe),
        ('dt', dt_pipe)
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    # Extract feature names (from the first estimator's preprocessor)
    cat_features = pipeline.named_estimators_['ridge'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Vote 2: Voting + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# VOTING REGRESSOR MODEL 3: Voting + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_voting_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Base estimators for Voting
    ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    knn_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor())
    ])
    
    # VotingRegressor with base estimators
    pipeline = VotingRegressor([
        ('ridge', ridge_pipe),
        ('dt', dt_pipe),
        ('knn', knn_pipe)
    ])
    
    # Hyperparameters to tune:
    # - weights: How much each estimator contributes (higher = more weight)
    # - We can also tune individual estimator parameters using nested syntax
    param_grid = {
        'weights': [
            [1, 1, 1],    # Equal weights
            [2, 1, 1],    # Ridge gets double weight
            [1, 2, 1],    # DT gets double weight
            [1, 1, 2]     
# ============================================================
# KNN MODELS
# ============================================================
# KNN gets double weight
        ],
        # Optionally tune DT depth
        'dt__dt__max_depth': [3, 5, 7],
        # Optionally tune KNN neighbors
        'knn__knn__n_neighbors': [3, 5, 7]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Vote 3: Voting + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# VOTING REGRESSOR MODEL 4: Voting + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_voting_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Base estimators with preprocessing
    ridge_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    pipeline = VotingRegressor([
        ('ridge', ridge_pipe),
        ('rf', rf_pipe),
        ('dt', dt_pipe)
    ])
    
    param_grid = {
        'weights': [
            [1, 1, 1],
            [2, 1, 1],
            [1, 2, 1],
            [1, 1, 2]
        ],
        'rf__rf__n_estimators': [50, 100],
        'dt__dt__max_depth': [3, 5, 7]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_estimators_['ridge'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Vote 4: Voting + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# VOTING REGRESSOR MODEL 5: Voting + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_voting_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Poly preprocessing pipeline
    poly_preprocessor = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler())
    ])
    
    ridge_pipe = Pipeline([
        ('preprocessor', poly_preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', poly_preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    knn_pipe = Pipeline([
        ('preprocessor', poly_preprocessor),
        ('knn', KNeighborsRegressor())
    ])
    
    pipeline = VotingRegressor([
        ('ridge', ridge_pipe),
        ('dt', dt_pipe),
        ('knn', knn_pipe)
    ])
    
    param_grid = {
        'weights': [
            [1, 1, 1],
            [2, 1, 1],
            [1, 2, 1],
            [1, 1, 2]
        ],
        'ridge__ridge__alpha': [0.1, 1.0],
        'dt__dt__max_depth': [3, 5],
        'knn__knn__n_neighbors': [3, 5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Vote 5: Voting + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# VOTING REGRESSOR MODEL 6: Voting + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_voting_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Base estimators with shared preprocessor
    ridge_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    pipeline = VotingRegressor([
        ('ridge', ridge_pipe),
        ('rf', rf_pipe),
        ('dt', dt_pipe)
    ])
    
    param_grid = {
        'weights': [
            [1, 1, 1],
            [2, 1, 1],
            [1, 2, 1],
            [1, 1, 2]
        ],
        'rf__rf__n_estimators': [50, 100, 200],
        'dt__dt__max_depth': [3, 5, 7],
        'ridge__ridge__alpha': [0.1, 1.0, 10.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_estimators_['ridge'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Vote 6: Voting + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# STACKING REGRESSOR MODELS
# ============================================================
# STACKING REGRESSOR MODEL 1: Simple Stacking (just 'x')
# -------------------------------------------------------------
def run_stacking_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Base estimators (level 0)
    # Note: Each estimator must be a pipeline with its own preprocessing
    ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('dt', DecisionTreeRegressor(max_depth=5, random_state=42))
    ])
    
    knn_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor(n_neighbors=5))
    ])
    
    # Meta-estimator (level 1) - learns how to combine base predictions
    # Note: The meta estimator receives predictions (a NumPy array), not the original features.
    # So we only need scaling and a regressor, no ColumnTransformer.
    meta_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    # StackingRegressor with default parameters
    pipeline = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('dt', dt_pipe),
            ('knn', knn_pipe)
        ],
        final_estimator=meta_pipe,
        cv=5  # Use 5-fold cross-validation for stacking
    )
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'Stack 1: Simple Stacking (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# STACKING REGRESSOR MODEL 2: Stacking + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_stacking_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Base estimators (level 0)
    ridge_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, n_estimators=100, random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(max_depth=5, random_state=42))
    ])
    
    # Meta-estimator (level 1) - receives predictions (array), not original features.
    # So we do NOT use the ColumnTransformer here; just scale and Ridge.
    meta_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0, random_state=42))
    ])
    
    # StackingRegressor
    pipeline = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('rf', rf_pipe),
            ('dt', dt_pipe)
        ],
        final_estimator=meta_pipe,
        cv=5
    )
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_estimators_['ridge'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Stack 2: Stacking + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# STACKING REGRESSOR MODEL 3: Stacking + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_stacking_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Base estimators (level 0)
    ridge_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    knn_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('knn', KNeighborsRegressor())
    ])
    
    # Meta-estimator (level 1) - can be any regressor
    meta_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    # StackingRegressor with default parameters
    pipeline = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('dt', dt_pipe),
            ('knn', knn_pipe)
        ],
        final_estimator=meta_pipe,
        cv=5
    )
    
    
    # passthrough: final estimator can either only listen to the advisors' final numbers (False) OR he can also look at the original case file himself (True) while weighing their advice. Sometimes seeing the raw case helps the boss overrule a bad advisor. Alternative: This is usually a binary choice. True can improve performance but risks overfitting if the meta-model is too complex.

    # ridge__alpha: How open-minded the boss is. 0.1 means the boss can completely ignore an advisor and give 100% trust to another (risky). 10.0 means the boss is stubbornly conservative and insists on averaging everyone's opinion equally (safe).

    param_grid = {
        'final_estimator__ridge__alpha': [0.1, 1.0, 10.0],
        'dt__dt__max_depth': [3, 5, 7],
        'knn__knn__n_neighbors': [3, 5, 7],
        'passthrough': [False]  # Whether to pass original features to meta-model
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Stack 3: Stacking + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# STACKING REGRESSOR MODEL 4: Stacking + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_stacking_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Base estimators (level 0)
    ridge_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    # Meta-estimator (level 1) - receives predictions (array), not original features.
    # So we do NOT use the ColumnTransformer here; just scale and Ridge.
    meta_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    pipeline = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('rf', rf_pipe),
            ('dt', dt_pipe)
        ],
        final_estimator=meta_pipe,
        cv=5
    )
    
    param_grid = {
        'final_estimator__ridge__alpha': [0.1, 1.0, 10.0],
        'rf__rf__n_estimators': [50, 100],
        'dt__dt__max_depth': [3, 5, 7],
        'passthrough': [False]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_estimators_['ridge'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'Stack 4: Stacking + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# STACKING REGRESSOR MODEL 5: Stacking + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_stacking_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # Poly preprocessing pipeline for base estimators
    poly_preprocessor = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler())
    ])
    
    ridge_pipe = Pipeline([
        ('preprocessor', poly_preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', poly_preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    knn_pipe = Pipeline([
        ('preprocessor', poly_preprocessor),
        ('knn', KNeighborsRegressor())
    ])
    
    # Meta-estimator (level 1) - receives predictions (array), not polynomial features.
    # So we do NOT use the poly_preprocessor here; just scale and Ridge.
    meta_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    pipeline = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('dt', dt_pipe),
            ('knn', knn_pipe)
        ],
        final_estimator=meta_pipe,
        cv=5
    )
    
    # Correct param_grid: to tune the degree inside the poly preprocessor of each base estimator,
    # we need to prefix with the base estimator name and then the step names.
    # Structure: 'ridge__preprocessor__poly__degree' for the ridge estimator,
    # 'dt__preprocessor__poly__degree' for dt, and 'knn__preprocessor__poly__degree' for knn.
    # Also we can tune the meta estimator's alpha and other parameters.
    param_grid = {
        'ridge__preprocessor__poly__degree': [2, 3],
        'dt__preprocessor__poly__degree': [2, 3],
        'knn__preprocessor__poly__degree': [2, 3],
        'final_estimator__ridge__alpha': [0.1, 1.0],
        'dt__dt__max_depth': [3, 5],
        'knn__knn__n_neighbors': [3, 5],
        'passthrough': [False]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'Stack 5: Stacking + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# STACKING REGRESSOR MODEL 6: Stacking + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_stacking_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    # Base estimators with shared preprocessor
    ridge_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(random_state=42))
    ])
    
    rf_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('rf', RandomForestRegressor(verbose=1, n_jobs=-1, random_state=42))
    ])
    
    dt_pipe = Pipeline([
        ('preprocessor', preprocessor),
        ('dt', DecisionTreeRegressor(random_state=42))
    ])
    
    # Meta-estimator (level 1) - receives predictions (array), not original features.
    # So we do NOT use the ColumnTransformer here; just scale and Ridge.
    meta_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('ridge', Ridge(random_state=42))
    ])
    
    pipeline = StackingRegressor(
        estimators=[
            ('ridge', ridge_pipe),
            ('rf', rf_pipe),
            ('dt', dt_pipe)
        ],
        final_estimator=meta_pipe,
        cv=5
    )
    
    param_grid = {
        'final_estimator__ridge__alpha': [0.1, 1.0, 10.0],
        'rf__rf__n_estimators': [50, 100, 200],
        'dt__dt__max_depth': [3, 5, 7],
        'passthrough': [False]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_estimators_['ridge'].named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'Stack 6: Stacking + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# RADIUS NEIGHBORS REGRESSOR MODELS
# ============================================================
# RADIUS NEIGHBORS REGRESSOR MODEL 1: Simple RadiusNN (just 'x')
# -------------------------------------------------------------
def run_radiusnn_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # algorithm: 'auto' tells scikit-learn to pick the most appropriate algorithm (BallTree, KDTree, or brute-force) based on the data size and dimensionality. It optimizes for speed automatically.
    
    # leaf_size: The number of points stored in each leaf node of the tree-based algorithms (BallTree/KDTree). It only affects speed/memory, not the final prediction accuracy.
    
    # p & metric: p=1 = Manhattan distance (sum of absolute differences). p=2 = Euclidean distance (straight-line distance). metric='minkowski' lets p determine the specific metric.




    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rnn', RadiusNeighborsRegressor(
            radius=2.0,
            weights='uniform',
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski'
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'RNN 1: Simple RadiusNeighbors (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# RADIUS NEIGHBORS REGRESSOR MODEL 2: RadiusNN + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_radiusnn_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rnn', RadiusNeighborsRegressor(
            radius=1.0,
            weights='uniform',
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski'
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'RNN 2: RadiusNeighbors + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# RADIUS NEIGHBORS REGRESSOR MODEL 3: RadiusNN + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_radiusnn_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('rnn', RadiusNeighborsRegressor(
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski'
        ))
    ])
    
    # Hyperparameters for RadiusNeighborsRegressor
    # radius: The size of your radar circle. 0.5 means "only look at houses within 0.5 miles". 2.0 means "look at houses within 2 miles".
    
    # weights: uniform: One person, one vote – every house in the circle has an equal say in the average price. distance: The closer, the louder – houses right next door have 10x the vote of houses on the edge of the circle.
    
    # p is explained already
    param_grid = {
        'rnn__radius': [0.5, 1.0, 1.5, 2.0, 5.0],
        'rnn__weights': ['uniform', 'distance'],
        'rnn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'RNN 3: RadiusNeighbors + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# RADIUS NEIGHBORS REGRESSOR MODEL 4: RadiusNN + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_radiusnn_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rnn', RadiusNeighborsRegressor(
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski'
        ))
    ])
    
    param_grid = {
        'rnn__radius': [0.5, 1.0, 1.5, 2.0, 5.0],
        'rnn__weights': ['uniform', 'distance'],
        'rnn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'RNN 4: RadiusNeighbors + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# RADIUS NEIGHBORS REGRESSOR MODEL 5: RadiusNN + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_radiusnn_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('rnn', RadiusNeighborsRegressor(
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski'
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'rnn__radius': [0.5, 1.0, 1.5, 5.0],
        'rnn__weights': ['uniform', 'distance'],
        'rnn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'RNN 5: RadiusNeighbors + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# RADIUS NEIGHBORS REGRESSOR MODEL 6: RadiusNN + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_radiusnn_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('rnn', RadiusNeighborsRegressor(
            algorithm='auto',
            leaf_size=30,
            p=2,
            metric='minkowski'
        ))
    ])
    
    param_grid = {
        'rnn__radius': [0.5, 1.0, 1.5, 2.0, 5.0],
        'rnn__weights': ['uniform', 'distance'],
        'rnn__p': [1, 2]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'RNN 6: RadiusNeighbors + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# ============================================================
# PLS REGRESSION MODELS
# ============================================================
# PLS REGRESSION MODEL 1: Simple PLS (just 'x')
# -------------------------------------------------------------
def run_pls_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # components:  1 means "reduce the data to 1 hidden factor that best explain both the input AND the output." More components capture more variance but risk overfitting.
    
    # scale: False means "do not scale internally". we set this to False because we already applied StandardScaler in the pipeline before PLS. Setting it to True would rescale the already-scaled data (bad practice).
    
    # iter: You are given 500 tries to guess the combination to a safe. If you haven't cracked it by then, you give up.
    
    # tol: Your patience for precision. 1e-6 means "I won't stop until the safe dial is aligned within 1/1,000,000th of a degree".
    
    # copy: True ensures the original data passed to the model remains unchanged. False is faster but modifies the arrays in place.
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # PLS REQUIRES scaling!
        ('pls', PLSRegression(
            n_components=1,
            scale=False,  # We already scale
            max_iter=500,
            tol=1e-6,
            copy=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'PLS 1: Simple PLS (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# PLS REGRESSION MODEL 2: PLS + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_pls_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('pls', PLSRegression(
            n_components=2,
            scale=False,
            max_iter=500,
            tol=1e-6,
            copy=True
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'PLS 2: PLS + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# PLS REGRESSION MODEL 3: PLS + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_pls_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pls', PLSRegression(scale=False))
    ])
    
    # Hyperparameters: n_components (number of latent factors)
    # max_iter, tol for convergence
    param_grid = {
        'pls__n_components': [1, 2, 3, 4],
        'pls__max_iter': [500, 1000],
        'pls__tol': [1e-6, 1e-5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'PLS 3: PLS + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# PLS REGRESSION MODEL 4: PLS + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_pls_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('pls', PLSRegression(scale=False))
    ])
    
    param_grid = {
        'pls__n_components': [1, 2],
        'pls__max_iter': [500, 1000],
        'pls__tol': [1e-6, 1e-5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'PLS 4: PLS + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# PLS REGRESSION MODEL 5: PLS + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_pls_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('pls', PLSRegression(scale=False))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'pls__n_components': [1, 2],
        'pls__max_iter': [500, 1000]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'PLS 5: PLS + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# PLS REGRESSION MODEL 6: PLS + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_pls_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('pls', PLSRegression(scale=False))
    ])
    
    param_grid = {
        'pls__n_components': [1, 2],
        'pls__max_iter': [500, 1000],
        'pls__tol': [1e-6, 1e-5]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'PLS 6: PLS + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }

# ============================================================
# XGBOOST RANDOM FOREST MODELS
# ============================================================
# XGBOOST RANDOM FOREST MODEL 1: Simple XGBRF (just 'x')
# -------------------------------------------------------------
def run_xgbrf_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    # XGBRFRegressor is a random forest using XGBoost's algorithm
    # verbosity is basically console logging
    pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Not required for trees, kept for consistency
        ('xgbrf', XGBRFRegressor(
            n_estimators=100,
            learning_rate=0.3,
            max_depth=6,
            random_state=42,
            verbosity=0,
            n_jobs=-1
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    return {
        'name': 'XGBRF 1: Simple XGBRF (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# XGBOOST RANDOM FOREST MODEL 2: XGBRF + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_xgbrf_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgbrf', XGBRFRegressor(
            n_estimators=100,
            learning_rate=0.3,
            max_depth=6,
            random_state=42,
            verbosity=0,
            n_jobs=-1
        ))
    ])
    
    pipeline.fit(X_train, y_train)
    score = pipeline.score(X_test, y_test)
    y_pred = pipeline.predict(X_test)
    
    cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'XGBRF 2: XGBRF + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'features': features
    }


# -------------------------------------------------------------
# XGBOOST RANDOM FOREST MODEL 3: XGBRF + GridSearchCV (just 'x')
# -------------------------------------------------------------
def run_xgbrf_gridsearch_simple(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('xgbrf', XGBRFRegressor(
            random_state=42,
            verbosity=0,
            n_jobs=-1
        ))
    ])
    
   
    # n_estimators: 100 trees. More trees generally improve accuracy up to a point, then plateau or overfit.
    
    # max_depth: How long the chain of reasoning can be. 6 levels means "you can ask 'why' up to 6 times before you stop". Too deep, and you overthink everything and see patterns where there are none.
    
    # learning_rate: The volume knob on each expert's advice(the trees). 0.3 means "turn down the volume of each new expert to 30% volume". If you turn it down too much (0.1), you need many experts to hear anything useful.
    
    # subsample:  Each expert (tree) is only allowed to look at 80% of the case files (0.8) vs all the files (1.0). Withholding files forces them to generalize better.
    
    # colsample_bynode: Each expert is only allowed to look at 80% of the available clues when making a decision at each step. This forces them to not rely too heavily on any single clue and builds diverse perspectives.
    
    param_grid = {
        'xgbrf__n_estimators': [50, 100, 200],
        'xgbrf__max_depth': [4, 6, 8],
        'xgbrf__learning_rate': [0.1, 0.3, 0.5],
        'xgbrf__subsample': [0.8, 1.0],
        'xgbrf__colsample_bynode': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'XGBRF 3: XGBRF + GridSearchCV (x)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled']
    }


# -------------------------------------------------------------
# XGBOOST RANDOM FOREST MODEL 4: XGBRF + GridSearchCV + OneHotEncoder (x, label, color)
# -------------------------------------------------------------
def run_xgbrf_gridsearch_with_categories(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgbrf', XGBRFRegressor(
            random_state=42,
            verbosity=0,
            n_jobs=-1
        ))
    ])
    
    param_grid = {
        'xgbrf__n_estimators': [50, 100, 200],
        'xgbrf__max_depth': [4, 6, 8],
        'xgbrf__learning_rate': [0.1, 0.3, 0.5],
        'xgbrf__subsample': [0.8, 1.0],
        'xgbrf__colsample_bynode': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = ['Sample_size_scaled'] + list(cat_features)
    
    return {
        'name': 'XGBRF 4: XGBRF + GridSearchCV + OneHotEncoder (x, label, color)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }


# -------------------------------------------------------------
# XGBOOST RANDOM FOREST MODEL 5: XGBRF + PolynomialFeatures + GridSearchCV (x, x², x³)
# -------------------------------------------------------------
def run_xgbrf_polynomial_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    pipeline = Pipeline([
        ('poly', PolynomialFeatures(degree=3, include_bias=False)),
        ('scaler', StandardScaler()),
        ('xgbrf', XGBRFRegressor(
            random_state=42,
            verbosity=0,
            n_jobs=-1
        ))
    ])
    
    param_grid = {
        'poly__degree': [2, 3],
        'xgbrf__n_estimators': [50, 100, 200],
        'xgbrf__max_depth': [4, 6, 8],
        'xgbrf__learning_rate': [0.1, 0.3],
        'xgbrf__subsample': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    return {
        'name': 'XGBRF 5: XGBRF + PolynomialFeatures + GridSearchCV (x, x², x³)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': ['Sample_size_scaled', 'x²_scaled', 'x³_scaled']
    }


# -------------------------------------------------------------
# XGBOOST RANDOM FOREST MODEL 6: XGBRF + All Features + GridSearchCV (x, label, color, batch)
# -------------------------------------------------------------
def run_xgbrf_all_features_gridsearch(filepath):
    df = pd.read_csv(filepath)
    X = df[numeric_cols + categorical_cols]
    y = df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=22
    )
    
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ])
    
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('xgbrf', XGBRFRegressor(
            random_state=42,
            verbosity=0,
            n_jobs=-1
        ))
    ])
    
    param_grid = {
        'xgbrf__n_estimators': [50, 100, 200],
        'xgbrf__max_depth': [4, 6, 8],
        'xgbrf__learning_rate': [0.1, 0.3, 0.5],
        'xgbrf__subsample': [0.8, 1.0],
        'xgbrf__colsample_bynode': [0.8, 1.0]
    }
    
    grid_search = GridSearchCV(
        pipeline, param_grid, cv=5, scoring='r2', n_jobs=-1
    )
    grid_search.fit(X_train, y_train)
    
    best_pipeline = grid_search.best_estimator_
    score = best_pipeline.score(X_test, y_test)
    y_pred = best_pipeline.predict(X_test)
    
    cat_features = best_pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    features = list(numeric_cols) + list(cat_features)
    
    return {
        'name': 'XGBRF 6: XGBRF + All Features + GridSearchCV (x, label, color, batch)',
        'score': score,
        'y_pred': y_pred,
        'y_test': y_test,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'features': features
    }

# Test Model Functionaity
'''
def test_model_func(func, filepath):
    try:
        result = func(filepath)
        print(f"{func.__name__} passed")
    except Exception as e:
        print(f"❌ {func.__name__} failed: {e}")
        
        '''


# Helper to build results list conditionally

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
        if needs_add and not numeric_cols:  # after removing numeric_cols, we treat additional as all numeric
            print(f"Skipping {func.__name__} because numeric_cols is empty")
            continue
        try:
            result = run_with_cache(func, file_path, use_cache=use_cache)
        except Exception as e:
            logging.error(f"Model {func.__name__} failed: {e}")
            result = {
                'name': f"{func.__name__} (failed)",
                'score': float('nan'),
                'y_pred': [],
                'y_test': [],
                'features': []
            }
        results.append(result)
    return results
if __name__ == "__main__":
    results = build_results(FILE_PATH, USE_CACHE)
    save_simple_results(results)
    save_verbose_results(results)