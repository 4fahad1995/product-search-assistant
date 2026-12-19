import re
from sentence_transformers import CrossEncoder
from hybrid_search import search_products as hybrid_products

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATES = 20    # how many hybrid results the reranker gets to reorder

reranker = CrossEncoder(RERANK_MODEL)


def clean(text):
    """Remove image links and extra spaces, same as for the embeddings."""
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def search_products(query, k=5):
    """Get the top CANDIDATES products from hybrid search, then reorder them.
    The cross-encoder reads the question and each candidate's text together
    and gives a relevance score for that pair."""
    candidates = hybrid_products(query, k=CANDIDATES)
    if not candidates:
        return []

    pairs = [(query, clean(f"{c['product_name']}. {c['text']}")) for c in candidates]
    scores = reranker.predict(pairs)

    results = []
    for c, s in zip(candidates, scores):
        r = dict(c)
        r["score"] = float(s)
        results.append(r)
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:k]


if __name__ == "__main__":
    for q in [
        "Which Samsung 5G smartphone has a 6000mAh battery and comes in Mystique Green?",
        "which 65W USB C to C cables are 2 meters long?",
        "smartwatch where a user complained it kept restarting whenever a call came in",
    ]:
        print("\nQUERY:", q)
        for r in search_products(q):
            print(f"  {r['score']:.2f} | {r['product_id']} | {r['source']} | "
                  f"{r['product_name'][:45]} | {r['text'][:70]}")