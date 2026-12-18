from pathlib import Path
import duckdb

# Pick the line that matches where you save this file:

BASE_DIR = Path(__file__).resolve().parent   # build_db.py is in the repo root

CSV_PATH = BASE_DIR / "data" / "clean" / "amazon_clean.csv"
DB_PATH = BASE_DIR / "data" / "products.duckdb"

print("Reading:", CSV_PATH)
print("Exists:", CSV_PATH.exists())

con = duckdb.connect(str(DB_PATH))

con.execute(f"""
    CREATE OR REPLACE TABLE products AS
    SELECT * FROM read_csv_auto('{CSV_PATH.as_posix()}')
""")

# Checks
n = con.execute("SELECT COUNT(*) FROM products").fetchone()[0]
print("rows:", n)
assert n == 1351

n_ids = con.execute("SELECT COUNT(DISTINCT product_id) FROM products").fetchone()[0]
assert n_ids == 1351

rating_nulls = con.execute("SELECT COUNT(*) FROM products WHERE rating IS NULL").fetchone()[0]
count_nulls = con.execute("SELECT COUNT(*) FROM products WHERE rating_count IS NULL").fetchone()[0]
print("rating nulls:", rating_nulls, "| rating_count nulls:", count_nulls)
assert rating_nulls == 1
assert count_nulls == 2

print(con.execute("DESCRIBE products").fetchdf())

con.close()