from pathlib import Path
import re
import time
import numpy as np
import duckdb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "products.duckdb"
OUT_PATH = BASE_DIR / "data" / "chunk_embeddings.npz"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def clean_for_embedding(text):
    """Remove image links and extra spaces. The chunks table itself is not changed."""
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


con = duckdb.connect(str(DB_PATH), read_only=True)
rows = con.execute("""
    SELECT c.chunk_id, p.product_name, c.text
    FROM chunks c JOIN products p USING (product_id)
    ORDER BY c.chunk_id
""").fetchall()
con.close()

chunk_ids = np.array([r[0] for r in rows])
# Same idea as the BM25 index: product name + chunk text
texts = [clean_for_embedding(f"{name}. {text}") for _, name, text in rows]
assert len(texts) == 7607 or len(texts) > 0

print("model:", MODEL_NAME)
print("chunks to embed:", len(texts))

model = SentenceTransformer(MODEL_NAME)
print("max tokens per text:", model.max_seq_length)

start = time.time()
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,   # unit length, so dot product = cosine similarity
)
print(f"done in {time.time() - start:.0f}s")

assert embeddings.shape[0] == len(chunk_ids)
assert not np.isnan(embeddings).any()

np.savez(OUT_PATH, chunk_ids=chunk_ids, embeddings=embeddings.astype("float32"))
print("saved:", OUT_PATH)
print("embeddings shape:", embeddings.shape)