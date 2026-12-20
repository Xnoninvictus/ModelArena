"""
clean_data.py

Reads a raw data file, treats '?' (and common variants) as missing values,
drops any row containing a missing value, and writes the result to
df_cleaned.csv.
"""

import pandas as pd


# ------------------------------------------------------------------
# Configuration -- edit these paths directly
# ------------------------------------------------------------------
INPUT_PATH = "df.csv"          # <-- put your input file path here
OUTPUT_PATH = "df_cleaned.csv"
# ------------------------------------------------------------------


def clean(input_path: str, output_path: str) -> pd.DataFrame:
    # 1. Read the file. sep=None + engine="python" sniffs the delimiter
    #    (works for CSV, TSV, etc.). Change this if your file is fixed-format.
    try:
        df = pd.read_csv(input_path, sep=None, engine="python")
    except Exception:
        # fallback to comma-separated
        df = pd.read_csv(input_path)

    # 2. Normalize whitespace in string/object columns so "? " or " ?"
    #    also become "?".
    obj_cols = df.select_dtypes(include=["object"]).columns
    df[obj_cols] = df[obj_cols].apply(lambda s: s.str.strip())

    # 3. Treat '?' as a missing value (NA).
    df = df.replace("?", pd.NA)
    df.columns = df.columns.str.strip()

    # 4. Drop every row that contains at least one missing value.
    before = len(df)
    df_cleaned = df.dropna(how="any").reset_index(drop=True)
    after = len(df_cleaned)
             # <-- add this line
    print(f"Dropped {before - after} rows with missing values "
          f"({before} -> {after}).")

    # 5. Write the result.
    df_cleaned.to_csv(output_path, index=False)
    print(f"Saved cleaned data to: {output_path}")

    return df_cleaned


if __name__ == "__main__":
    clean(INPUT_PATH, OUTPUT_PATH)