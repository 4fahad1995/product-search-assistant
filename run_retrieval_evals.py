import json
from pathlib import Path
import sys

METHOD = sys.argv[1] if len(sys.argv) > 1 else "keyword"
if METHOD == "keyword":
    from keyword_search import search_products
elif METHOD == "vector":
    from vector_search import search_products
elif METHOD == "hybrid":
    from hybrid_search import search_products
elif METHOD == "rerank":
    from rerank_search import search_products
else:
    raise SystemExit(f"unknown method: {METHOD}")

BASE_DIR = Path(__file__).resolve().parent
QUESTIONS_FILE = sys.argv[2] if len(sys.argv) > 2 else "retrieval_questions.json"
QUESTIONS_PATH = BASE_DIR / "evals" / QUESTIONS_FILE
TOP_K = 10   # how deep we look for the correct product (used for MRR)

questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
ids = [q["id"] for q in questions]
assert len(ids) == len(set(ids)), "duplicate question ids"
print("METHOD:", METHOD)

answerable = [q for q in questions if q["correct_product_ids"]]
unanswerable = [q for q in questions if not q["correct_product_ids"]]

rows = []
for q in answerable:
    results = search_products(q["question"], k=TOP_K)
    rank = None
    for position, r in enumerate(results, start=1):
        if r["product_id"] in q["correct_product_ids"]:
            rank = position          # first correct product wins
            break
    rows.append({"id": q["id"], "type": q["type"], "question": q["question"], "rank": rank})


def hit_at_5(rs):
    if not rs:
        return 0.0
    return sum(1 for r in rs if r["rank"] is not None and r["rank"] <= 5) / len(rs)


def mrr(rs):
    if not rs:
        return 0.0
    return sum(1 / r["rank"] for r in rs if r["rank"]) / len(rs)


print("PER QUESTION")
for r in rows:
    shown = r["rank"] if r["rank"] else f"miss (not in top {TOP_K})"
    print(f"  {r['id']} | {r['type']:<11} | rank: {shown} | {r['question'][:60]}")

print("\nOVERALL  n =", len(rows))
print(f"  hit@5: {hit_at_5(rows):.2f}   MRR: {mrr(rows):.2f}")

print("\nBY TYPE")
for t in sorted({r["type"] for r in rows}):
    subset = [r for r in rows if r["type"] == t]
    print(f"  {t:<11} n={len(subset):<3} hit@5: {hit_at_5(subset):.2f}   MRR: {mrr(subset):.2f}")

print("\nUNANSWERABLE (not scored)")
for q in unanswerable:
    print(" ", q["id"], q["question"])
    for r in search_products(q["question"], k=3):
        print(f"     {r['score']:.2f} | {r['product_id']} | {r['product_name'][:50]}")