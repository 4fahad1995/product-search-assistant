from keyword_search import search_products as keyword_products
from vector_search import search_products as vector_products

RRF_K = 60    # standard constant for reciprocal rank fusion
DEPTH = 50    # how many products to take from each method before combining


def search_products(query, k=5):
    """Combine keyword and vector rankings with reciprocal rank fusion.
    Each method gives a ranked list of products. A product earns
    1 / (RRF_K + rank) from each list it appears in, and the totals decide the order."""
    keyword_hits = keyword_products(query, k=DEPTH)
    vector_hits = vector_products(query, k=DEPTH)

    fused = {}
    for hits in (keyword_hits, vector_hits):
        for rank, hit in enumerate(hits, start=1):
            pid = hit["product_id"]
            if pid not in fused:
                fused[pid] = {"score": 0.0, "best_rank": rank, "hit": hit}
            fused[pid]["score"] += 1 / (RRF_K + rank)
            if rank < fused[pid]["best_rank"]:
                # show the chunk from the method that ranked this product higher
                fused[pid]["best_rank"] = rank
                fused[pid]["hit"] = hit

    ranked = sorted(fused.values(), key=lambda item: item["score"], reverse=True)
    results = []
    for item in ranked[:k]:
        result = dict(item["hit"])
        result["score"] = item["score"]
        results.append(result)
    return results


if __name__ == "__main__":
    for q in [
        "TV where a buyer said the installation technician arrived drunk",
        "smartwatch where a user complained it kept restarting whenever a call came in",
        "which 65W USB C to C cables are 2 meters long?",
    ]:
        print("\nQUERY:", q)
        for r in search_products(q):
            print(f"  {r['score']:.4f} | {r['product_id']} | {r['source']} | "
                  f"{r['product_name'][:45]} | {r['text'][:70]}")