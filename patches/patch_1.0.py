import re

with open('ML_adapted.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Fix numeric transformer: remove extra brackets around SIMPLE_NUMERIC
content = re.sub(
    r"\(\s*'num'\s*,\s*StandardScaler\(\)\s*,\s*\[SIMPLE_NUMERIC\]\s*\)",
    "('num', StandardScaler(), SIMPLE_NUMERIC)",
    content
)

# Fix numeric transformer for all-features: remove extra brackets around SIMPLE_NUMERIC + ADDITIONAL_NUMERIC
content = re.sub(
    r"\(\s*'num'\s*,\s*StandardScaler\(\)\s*,\s*\[SIMPLE_NUMERIC\s*\+\s*ADDITIONAL_NUMERIC\]\s*\)",
    "('num', StandardScaler(), SIMPLE_NUMERIC + ADDITIONAL_NUMERIC)",
    content
)

# Fix categorical transformer: remove extra brackets around CATEGORICAL_COLS
content = re.sub(
    r"\(\s*'cat'\s*,\s*OneHotEncoder\([^)]*\)\s*,\s*\[CATEGORICAL_COLS\]\s*\)",
    "('cat', OneHotEncoder(handle_unknown='ignore'), CATEGORICAL_COLS)",
    content
)

# Also fix any leftover X = df[[SIMPLE_NUMERIC[0], CATEGORICAL_COLS]] (should be df[SIMPLE_NUMERIC + CATEGORICAL_COLS])
content = re.sub(
    r"df\[\[SIMPLE_NUMERIC\[0\], CATEGORICAL_COLS\]\]",
    "df[SIMPLE_NUMERIC + CATEGORICAL_COLS]",
    content
)
content = re.sub(
    r"df\[\[SIMPLE_NUMERIC\[0\], CATEGORICAL_COLS, ADDITIONAL_NUMERIC\[0\]\]\]",
    "df[SIMPLE_NUMERIC + CATEGORICAL_COLS + ADDITIONAL_NUMERIC]",
    content
)

# Write the corrected file
with open('ML_adapted_fixed.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("Fixed ColumnTransformer definitions. Check 'ML_adapted_fixed.py' and rename to ML.py")