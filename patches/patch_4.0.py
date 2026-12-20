import re
import os

# Try UTF-8 first; if that fails, fall back to cp1252 (common on Windows)
encodings = ['utf-8', 'cp1252']
content = None
for enc in encodings:
    try:
        with open('ML.py', 'r', encoding=enc) as f:
            content = f.read()
        break
    except UnicodeDecodeError:
        continue

if content is None:
    raise RuntimeError("Could not read ML.py with utf-8 or cp1252. Please specify the correct encoding.")

# Fix 1: ColumnTransformer numeric column list
content = re.sub(
    r'\[numeric_cols\[0\],\s*ADDITIONAL_NUMERIC\[0\]\]',
    'numeric_cols',
    content
)

# Fix 2: Features list for all-features models
content = re.sub(
    r"features\s*=\s*\[\s*['\"]Sample_size_scaled['\"],\s*['\"]batch_scaled['\"]\s*\]\s*\+\s*list\(cat_features\)",
    "features = list(numeric_cols) + list(cat_features)",
    content
)

# Extra safety: remove any remaining references to ADDITIONAL_NUMERIC
content = content.replace('ADDITIONAL_NUMERIC', 'numeric_cols')

# Write back using utf-8 (or the encoding you read with)
with open('ML.py', 'w', encoding='utf-8') as f:
    f.write(content)

print("ML.py successfully fixed. Encoding used:", enc)