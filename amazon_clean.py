from pathlib import Path
import pandas as pd

BASE_DIR = Path.cwd().parent.parent   # data\clean -> data -> repo root
RAW_PATH = BASE_DIR / "data" / "raw" / "amazon.csv"

print("Looking for:", RAW_PATH)
print("Exists:", RAW_PATH.exists())

df = pd.read_csv(RAW_PATH, low_memory=False)

numeric_cols = ["discounted_price", "actual_price", "discount_percentage", "rating_count"]

for i in numeric_cols:
    df[i] = df[i].str.replace(r"[^\d.]", "", regex=True).astype(float)

df["rating"] = df["rating"].str.replace(r"[^\d.]", "", regex=True)

df["rating"] = pd.to_numeric(df["rating"], errors="coerce")

# 1. Check for completely identical rows
exact_dups = df[df.duplicated()]

# 2. Check for duplicate product listings (by product_id)
# keep=False shows ALL occurrences, not just the subsequent ones
dup_products = df[df.duplicated(subset=['product_id'], keep=False)].sort_values('product_id')

# 3. Check for product variants sharing the exact same reviews
dup_reviews = df[df.duplicated(subset=['review_id', 'review_content'], keep=False)]

print(f"Exact row duplicates: {len(exact_dups)}")
print(f"Rows with repeated product_id: {len(dup_products)}")
print(f"Rows sharing identical reviews: {len(dup_reviews)}")

print("rows:", len(df))
print("unique product_ids:", df["product_id"].nunique())
print("extra rows:", df["product_id"].duplicated().sum())

clean = df.drop_duplicates(subset="product_id", keep="first").reset_index(drop=True)
clean = clean.drop(columns=["img_link", "user_id", "user_name", "review_id"])

print("rows after:", len(clean))
assert len(clean) == 1351
assert clean["product_id"].is_unique
assert clean["rating"].isna().sum() == 1
assert clean["rating_count"].isna().sum() == 2

parts = clean["category"].str.split("|")
clean["main_category"] = parts.str[0]
clean["sub_category"] = parts.str[-1]

OUT_PATH = BASE_DIR / "data" / "clean" / "amazon_clean.csv"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
clean.to_csv(OUT_PATH, index=False)

assert clean.shape == (1351, 14)

print("Saved:", OUT_PATH)
print(clean.shape)