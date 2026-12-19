from pathlib import Path
import numpy as np
import duckdb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "products.duckdb"
EMB_PATH = BASE_DIR / "data" / "chunk_embeddings.npz"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load chunks with product names, in the same order as the embeddings
con = duckdb.connect(str(DB_PATH), read_only=True)
chunks = con.execute("""
    SELECT c.chunk_id, c.product_id, p.product_name, c.source, c.text
    FROM chunks c JOIN products p USING (product_id)
    ORDER BY c.chunk_id
""").fetchall()
con.close()

data = np.load(EMB_PATH)
embeddings = data["embeddings"]
# Safety check: row i of the vectors must be chunk i of the table
assert [c[0] for c in chunks] == data["chunk_ids"].tolist(), "chunk order mismatch"

model = SentenceTransformer(MODEL_NAME)


def search_products(query, k=5):
    """Rank products by their best-matching chunk (cosine similarity)."""
    q = model.encode(query, normalize_embeddings=True)
    scores = embeddings @ q                    # dot product = cosine similarity
    order = np.argsort(-scores)                # best first

    results = []
    seen = set()
    for i in order:
        chunk_id, product_id, name, source, text = chunks[i]
        if product_id in seen:
            continue                           # keep only the best chunk per product
        seen.add(product_id)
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


if __name__ == "__main__":
    for q in [
        "TV where a buyer said the installation technician arrived drunk",
        "smartwatch where a user complained it kept restarting whenever a call came in",
        "HP 32GB memory card",
    ]:
        print("\nQUERY:", q)
        for r in search_products(q):
            print(f"  {r['score']:.3f} | {r['product_id']} | {r['source']} | "
                  f"{r['product_name'][:45]} | {r['text'][:70]}")