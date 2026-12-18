from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "products.duckdb"

MAX_CHARS = 500   # target chunk size
OVERLAP = 50      # characters repeated between review chunks


def chunk_about(text):
    """about_product is bullets separated by '|'.
    Pack whole bullets into a chunk until adding one more would pass MAX_CHARS.
    A single bullet longer than MAX_CHARS stays as one chunk."""
    bullets = [b.strip() for b in text.split("|") if b.strip()]
    chunks = []
    current = ""
    for bullet in bullets:
        if current and len(current) + 3 + len(bullet) > MAX_CHARS:
            chunks.append(current)
            current = bullet
        else:
            current = f"{current} | {bullet}" if current else bullet
    if current:
        chunks.append(current)
    return chunks


def chunk_reviews(text):
    """review_content is reviews joined by commas, so we do NOT split on commas.
    Cut by length, back up to the last space so no word is cut,
    and repeat OVERLAP characters at the start of the next chunk."""
    text = text.strip()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + MAX_CHARS, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + OVERLAP:
                end = space
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = end - OVERLAP
        next_space = text.find(" ", start, end)
        if next_space != -1:
            start = next_space + 1   # begin on a whole word
    return chunks


con = duckdb.connect(str(DB_PATH))
products = con.execute(
    "SELECT product_id, about_product, review_content FROM products"
).fetchall()

rows = []
chunk_id = 0
for product_id, about, review in products:
    for source, pieces in (
        ("about", chunk_about(about or "")),
        ("review", chunk_reviews(review or "")),
    ):
        for index, piece in enumerate(pieces):
            rows.append((chunk_id, product_id, source, index, piece))
            chunk_id += 1

# Checks
assert len(rows) > 0
assert all(r[4].strip() for r in rows), "empty chunk found"
assert all(len(r[4]) <= MAX_CHARS for r in rows if r[2] == "review")

con.execute("""
    CREATE OR REPLACE TABLE chunks (
        chunk_id INTEGER,
        product_id VARCHAR,
        source VARCHAR,
        chunk_index INTEGER,
        text VARCHAR
    )
""")
con.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", rows)

# Report
print("total chunks:", len(rows))
print(con.execute("""
    SELECT source, COUNT(*) AS n,
           ROUND(AVG(LENGTH(text))) AS avg_len,
           MAX(LENGTH(text)) AS max_len
    FROM chunks GROUP BY source
""").fetchdf())
print("products with chunks:",
      con.execute("SELECT COUNT(DISTINCT product_id) FROM chunks").fetchone()[0])
print("about chunks over 500 chars:",
      con.execute("SELECT COUNT(*) FROM chunks WHERE source='about' AND LENGTH(text) > 500").fetchone()[0])
print("texts that appear more than once:",
      con.execute("SELECT COUNT(*) FROM (SELECT text FROM chunks GROUP BY text HAVING COUNT(*) > 1)").fetchone()[0])

print("\nSample for the first product:")
print(con.execute("""
    SELECT source, chunk_index, LENGTH(text) AS len, SUBSTR(text, 1, 120) AS start_of_text
    FROM chunks
    WHERE product_id = (SELECT product_id FROM products LIMIT 1)
    ORDER BY source, chunk_index
""").fetchdf())

con.close()