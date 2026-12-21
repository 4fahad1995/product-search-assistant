from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent   # this file is in the repo root
RAW_PATH = BASE_DIR / "data" / "raw" / "amazon.csv"
OUT_PATH = BASE_DIR / "data" / "clean" / "amazon_clean.csv"

print("Looking for:", RAW_PATH)
if not RAW_PATH.exists():
    raise SystemExit("Missing data/raw/amazon.csv. Download the dataset first (see the README).")

df = pd.read_csv(RAW_PATH, low_memory=False)
print("rows in:", len(df))

# 1. Convert price, discount, rating count and rating to numbers
numeric_cols = ["discounted_price", "actual_price", "discount_percentage", "rating_count"]
for col in numeric_cols:
    df[col] = df[col].str.replace(r"[^\d.]", "", regex=True).astype(float)

df["rating"] = df["rating"].str.replace(r"[^\d.]", "", regex=True)
df["rating"] = pd.to_numeric(df["rating"], errors="coerce")   # the '|' value becomes missing

# 2. One row per product_id: keep the first row, drop the other copies
print("extra rows with a repeated product_id:", df["product_id"].duplicated().sum())
clean = df.drop_duplicates(subset="product_id", keep="first").reset_index(drop=True)
clean = clean.drop(columns=["img_link", "user_id", "user_name", "review_id"])

# 3. Category: main category is the first level of the path, sub category is the last
parts = clean["category"].str.split("|")
clean["main_category"] = parts.str[0]
clean["sub_category"] = parts.str[-1]

# 4. Checks
assert len(clean) == 1351
assert clean["product_id"].is_unique
assert clean["rating"].isna().sum() == 1
assert clean["rating_count"].isna().sum() == 2
assert clean.shape == (1351, 14)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
clean.to_csv(OUT_PATH, index=False)
print("Saved:", OUT_PATH, clean.shape)