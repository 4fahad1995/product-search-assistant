from pathlib import Path
import duckdb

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

# Data dictionary: the SQL agent reads this so it knows the data's conventions
DICTIONARY = {
    "product_id": "Amazon product id, unique. One row per product, not per review.",
    "product_name": "Full listing title with brand, colour and size. The same model can appear as several products (colour, RAM or storage variants).",
    "category": "Full category path with levels separated by '|', for example Computers&Accessories|Accessories&Peripherals|Cables&Accessories|Cables|USBCables.",
    "discounted_price": "Price a buyer pays, in Indian rupees, from a dataset snapshot. Not today's price.",
    "actual_price": "List price before the discount, in Indian rupees, from the same snapshot.",
    "discount_percentage": "Discount as a whole number: 64.0 means 64 percent, not 0.64.",
    "rating": "Average customer rating from 1 to 5. NULL means missing (1 product), not zero.",
    "rating_count": "Number of customer ratings. NULL means missing (2 products), not zero.",
    "about_product": "Bullet points from the listing, separated by '|'. Long text.",
    "review_title": "Titles of several customer reviews joined by commas. Long text.",
    "review_content": "Several customer reviews joined by commas, all in one row per product. Variants of the same model can share identical review text. Long text.",
    "product_link": "URL of the product listing.",
    "main_category": "First level of category. Values: Electronics, Home&Kitchen, Computers&Accessories, OfficeProducts, MusicalInstruments, HomeImprovement, Toys&Games, Car&Motorbike, Health&PersonalCare.",
    "sub_category": "Last level of category, for example USBCables. 207 distinct values, 72 of them appear once.",
}

columns = [r[0] for r in con.execute("DESCRIBE products").fetchall()]
missing = [c for c in columns if c not in DICTIONARY]
assert not missing, f"no description for: {missing}"

con.execute("DROP TABLE IF EXISTS column_descriptions")
con.execute("CREATE TABLE column_descriptions (column_name VARCHAR, description VARCHAR)")
con.executemany("INSERT INTO column_descriptions VALUES (?, ?)", list(DICTIONARY.items()))
print("column_descriptions:", con.execute("SELECT COUNT(*) FROM column_descriptions").fetchone()[0], "rows")

con.close()