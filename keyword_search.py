from pathlib import Path
import re
import duckdb
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "products.duckdb"


def tokenize(text):
    """Lowercase and keep letters and digits only, so '6GB,' becomes '6gb'."""
    return re.findall(r"[a-z0-9]+", text.lower())


# Load every chunk with its product name
con = duckdb.connect(str(DB_PATH), read_only=True)
chunks = con.execute("""
    SELECT c.chunk_id, c.product_id, p.product_name, c.source, c.text
    FROM chunks c JOIN products p USING (product_id)
    ORDER BY c.chunk_id
""").fetchall()
con.close()

# Build the BM25 index once
bm25 = BM25Okapi([tokenize(row[2] + " " + row[4]) for row in chunks])


def search(query, k=5, dedup_text=True):
    """Return the top k chunks for the query.
    Chunks with identical text are collapsed, so one review text
    that is shared by 8 phone variants takes only one slot."""
    scores = bm25.get_scores(tokenize(query))
    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)

    results = []
    seen_texts = set()
    for i in order:
        if scores[i] <= 0:
            break                      # no query word matched
        chunk_id, product_id, name, source, text = chunks[i]
        if dedup_text:
            if text in seen_texts:
                continue
            seen_texts.add(text)
        results.append({
            "chunk_id": chunk_id,
            "product_id": product_id,
            "product_name": name,
            "source": source,
            "score": float(scores[i]),
            "text": text,
        })
        if len(results) == k:
            break
    return results

def search_products(query, k=5):
    """Rank products, not chunks: keep the best chunk per product,
    then return the top k distinct products."""
    hits = search(query, k=200, dedup_text=False)  # hits come back in score order
    best = {}
    for h in hits:
        if h["product_id"] not in best:
            best[h["product_id"]] = h   # first seen = best chunk
    return list(best.values())[:k]

if __name__ == "__main__":
    for q in [
        "Samsung Galaxy M13 camera quality",
        "braided USB cable durable",
        "HP 32GB memory card",
    ]:
        print("\nQUERY:", q)
        for r in search_products(q):
            print(f"  {r['score']:.2f} | {r['product_id']} | {r['source']} | "
                  f"{r['product_name'][:45]} | {r['text'][:70]}")