"""
preprocess_dp.py
Automated data preprocessing for ML.py (diamond price prediction)
Performs:
1. Ordinal encoding (cut, color, clarity)
2. Outlier detection & handling
3. Feature engineering (volume, ratios)
4. Numeric scaling (optional)
5. Multicollinearity check (VIF)
Outputs a cleaned CSV and a configuration suggestion for ML.py
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats

# ============================= CONFIGURATION =============================
FILE_PATH = 'dp.csv'                # input file
TARGET_COL = 'price'                # target column name
OUTPUT_FILE = 'dp_cleaned.csv'      # output cleaned file
SCALE_NUMERICS = True               # set False if you prefer not to scale
REMOVE_OUTLIERS = True              # if False, outliers are clipped
VIF_THRESHOLD = 10                  # drop variables with VIF > this
# ========================================================================

# 1. Load data
df = pd.read_csv(FILE_PATH)
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

# ------------------------------------------------------------------------
# 2. Ordinal encoding for cut, color, clarity
# ------------------------------------------------------------------------
# Define mappings (order: worst → best)
cut_mapping = {
    'Fair': 1,
    'Good': 2,
    'Very Good': 3,
    'Premium': 4,
    'Ideal': 5
}
# Color: D is best, J is worst
color_mapping = {
    'D': 7,
    'E': 6,
    'F': 5,
    'G': 4,
    'H': 3,
    'I': 2,
    'J': 1
}
# Clarity: I1 worst, IF best
clarity_mapping = {
    'I1': 1,
    'SI2': 2,
    'SI1': 3,
    'VS2': 4,
    'VS1': 5,
    'VVS2': 6,
    'VVS1': 7,
    'IF': 8
}

df['cut_ord'] = df['cut'].map(cut_mapping)
df['color_ord'] = df['color'].map(color_mapping)
df['clarity_ord'] = df['clarity'].map(clarity_mapping)

# Drop original categorical columns (we now have ordinal versions)
df.drop(columns=['cut', 'color', 'clarity'], inplace=True)

# ------------------------------------------------------------------------
# 3. Outlier handling
# ------------------------------------------------------------------------
# Define reasonable ranges (based on typical diamond data)
outlier_rules = {
    'depth': (50, 70),          # most diamonds 55-65
    'table': (50, 70),          # typical 55-65
    'x': (3, 12),               # size in mm
    'y': (3, 12),
    'z': (2, 10)
}

if REMOVE_OUTLIERS:
    # Remove rows where any numeric feature is outside the range
    mask = pd.Series(True, index=df.index)
    for col, (low, high) in outlier_rules.items():
        if col in df.columns:
            mask &= (df[col] >= low) & (df[col] <= high)
    # Also remove rows with x,y,z <= 0 (like the zero in row 2208)
    mask &= (df['x'] > 0) & (df['y'] > 0) & (df['z'] > 0)
    df = df[mask]
    print(f"After outlier removal: {df.shape[0]} rows")
else:
    # Clip values to the ranges
    for col, (low, high) in outlier_rules.items():
        if col in df.columns:
            df[col] = df[col].clip(low, high)
    # Fix zeros: replace with median of that column
    for col in ['x','y','z']:
        median = df[df[col] > 0][col].median()
        df[col] = df[col].replace(0, median)
    print("Outliers clipped")

# ------------------------------------------------------------------------
# 4. Feature engineering
# ------------------------------------------------------------------------
# Volume (x*y*z) – often a strong predictor
df['volume'] = df['x'] * df['y'] * df['z']

# Length-to-width ratio (x/y) – indicates elongation
df['length_width_ratio'] = df['x'] / df['y']

# Depth ratio (depth / mean dimension) – alternative depth measure
df['depth_ratio'] = df['depth'] / ((df['x'] + df['y'] + df['z']) / 3)

# Optional: drop original x,y,z if highly correlated with carat/volume
# We'll check multicollinearity later and decide.

print(f"Added engineered features: volume, length_width_ratio, depth_ratio")

# ------------------------------------------------------------------------
# 5. Check multicollinearity (VIF) and optionally drop correlated features
# ------------------------------------------------------------------------
# Select numeric columns (excluding target and ordinal ones we just added)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if TARGET_COL in numeric_cols:
    numeric_cols.remove(TARGET_COL)

# Drop constant columns (if any)
numeric_df = df[numeric_cols]
numeric_df = numeric_df.loc[:, (numeric_df.std() > 1e-8)]

# Calculate VIF for remaining numeric features
vif_data = pd.DataFrame()
vif_data['feature'] = numeric_df.columns
vif_data['VIF'] = [variance_inflation_factor(numeric_df.values, i)
                   for i in range(numeric_df.shape[1])]

print("\nVIF before dropping any feature:")
print(vif_data.sort_values('VIF', ascending=False).to_string(index=False))

# Drop features with VIF above threshold (excluding engineered ones we want to keep)
features_to_drop = []
for feature, vif in zip(vif_data['feature'], vif_data['VIF']):
    if vif > VIF_THRESHOLD and feature in ['x','y','z']:  # keep carat, volume, etc.
        features_to_drop.append(feature)

if features_to_drop:
    df.drop(columns=features_to_drop, inplace=True)
    print(f"Dropped highly multicollinear features: {features_to_drop}")
else:
    print("No features exceeded VIF threshold (or none were eligible to drop)")

# Recompute VIF after dropping
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols.remove(TARGET_COL)
numeric_df = df[numeric_cols]
numeric_df = numeric_df.loc[:, (numeric_df.std() > 1e-8)]
vif_data = pd.DataFrame()
vif_data['feature'] = numeric_df.columns
vif_data['VIF'] = [variance_inflation_factor(numeric_df.values, i)
                   for i in range(numeric_df.shape[1])]
print("\nVIF after dropping selected features:")
print(vif_data.sort_values('VIF', ascending=False).to_string(index=False))

# ------------------------------------------------------------------------
# 6. Scale numeric features (if requested)
# ------------------------------------------------------------------------
if SCALE_NUMERICS:
    # Identify numeric columns that are not target and not ordinal encodings
    # We'll scale all numeric columns except the ordinal ones and target
    ordinal_cols = ['cut_ord', 'color_ord', 'clarity_ord']
    numeric_to_scale = [col for col in numeric_cols if col not in ordinal_cols + [TARGET_COL]]
    if numeric_to_scale:
        scaler = StandardScaler()
        df[numeric_to_scale] = scaler.fit_transform(df[numeric_to_scale])
        print(f"Scaled numeric features: {numeric_to_scale}")
    else:
        print("No numeric features to scale (besides ordinal/target)")

# ------------------------------------------------------------------------
# 7. Save cleaned data
# ------------------------------------------------------------------------
df.to_csv(OUTPUT_FILE, index=False)
print(f"\nCleaned dataset saved to '{OUTPUT_FILE}' with {df.shape[0]} rows, {df.shape[1]} columns.")

# ------------------------------------------------------------------------
# 8. Output recommended configuration for ML.py
# ------------------------------------------------------------------------
print("\n" + "="*60)
print("RECOMMENDED CONFIGURATION FOR ML.py")
print("="*60)

# Determine which columns to use in ML.py
# We have dropped x,y,z? If they were dropped, we shouldn't include them.
# But they might still be present if VIF not triggered.
# Provide safe lists:
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols.remove(TARGET_COL)
# Exclude ordinal encodings from numeric_cols? In ML.py, they might be used as numeric.
# Actually, ordinal encodings can be treated as numeric. But we also have 'volume', etc.
# We'll propose using all numeric columns (including ordinal) as numeric features.
# But ML.py uses categorical_cols and numeric_cols separately. Since we've encoded categories, we can treat them as numeric.
# So we set numeric_cols = all numeric features except target and categorical (we no longer have original categories).
cat_cols = []  # no categorical columns left because we ordinal-encoded them.
# If the original code expects categorical_cols to be non-empty, we can suggest using no categorical columns.

print("\n# ----- Paste this into ML.py -----")
print(f"TARGET_COL = '{TARGET_COL}'")
print(f"numeric_cols = {num_cols}")
print(f"categorical_cols = {cat_cols}  # (all categories ordinal-encoded, so treat as numeric)")
print("# Also, you may want to set USE_CACHE=False if you rerun with new columns.")

print("\n# If you prefer to keep x,y,z even after VIF check, set VIF_THRESHOLD higher or remove the drop logic.")
print("="*60)

print("\nDone.")
