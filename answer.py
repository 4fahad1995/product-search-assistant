from pathlib import Path
import importlib
import os
import re
import time
import duckdb
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA
import numpy as np
import vector_search as vs    # reuse its loaded chunks, embeddings and model
import keyword_search as ks   # reuse its keyword index

EXCERPTS_PER_PRODUCT = 2
MAX_EXCERPT = 500

# both modules load chunks ordered by chunk_id, so row i means the same chunk in each
assert [c[0] for c in ks.chunks] == [c[0] for c in vs.chunks], "chunk order mismatch"

# positions of each product's chunks, so we can pick the best ones for a question
CHUNKS_BY_PRODUCT = {}
for i, c in enumerate(vs.chunks):
    CHUNKS_BY_PRODUCT.setdefault(c[1], []).append(i)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "products.duckdb"
load_dotenv(BASE_DIR / ".env")

LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
TOP_K = 5

RETRYABLE = ("429", "502", "503", "504")   # temporary API errors

SYSTEM_PROMPT = """You answer shopping questions using ONLY the products listed below.
Rules:
- Use only facts that appear in the product details and excerpts. Do not use outside knowledge.
- After each claim, cite the product id in square brackets, like [B07DJLFMPS].
- If none of the products answers the question, say so plainly and do not guess.
- Prices are in Indian rupees and come from a dataset snapshot, not today's prices.
- Keep the answer under 120 words.
- You only see a few products. Say "among the products shown", never "in the dataset" or "in the catalog".
"""


def clean(text):
    text = re.sub(r"https?://\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_search(method):
    """method is keyword, vector, hybrid or rerank."""
    return importlib.import_module(f"{method}_search").search_products


def get_facts(product_ids):
    """Price and rating straight from the products table."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    marks = ",".join("?" for _ in product_ids)
    rows = con.execute(
        f"SELECT product_id, discounted_price, actual_price, rating, rating_count "
        f"FROM products WHERE product_id IN ({marks})", list(product_ids)).fetchall()
    con.close()
    return {r[0]: r[1:] for r in rows}

def ranks(scores):
    """Rank 1 = highest score."""
    order = np.argsort(-scores)
    r = np.empty(len(scores), dtype=int)
    r[order] = np.arange(1, len(scores) + 1)
    return r


def pick_excerpts(question_vec, kw_scores, product_id, n=EXCERPTS_PER_PRODUCT):
    """The n chunks of this product that rank best by meaning and by keywords combined
    (the same rank fusion as hybrid search, applied inside one product)."""
    positions = CHUNKS_BY_PRODUCT.get(product_id, [])
    if not positions:
        return []
    vec_scores = vs.embeddings[positions] @ question_vec
    key_scores = np.asarray(kw_scores)[positions]
    fused = 1 / (60 + ranks(vec_scores)) + 1 / (60 + ranks(key_scores))
    best = np.argsort(-fused)[:n]
    return [(vs.chunks[positions[j]][3], vs.chunks[positions[j]][4]) for j in best]

def build_context(results, facts, question_vec, kw_scores):
    blocks = []
    for r in results:
        price, actual, rating, count = facts.get(r["product_id"], (None,) * 4)
        price_text = f"price {price:.0f}" if price is not None else "price not listed"
        rating_text = f"rating {rating}" if rating is not None else "rating not listed"
        count_text = f" ({count:.0f} ratings)" if count is not None else ""
        excerpts = "\n".join(
            f"Excerpt ({source}): {clean(text)[:MAX_EXCERPT]}"
            for source, text in pick_excerpts(question_vec, kw_scores, r["product_id"])
        )
        blocks.append(
            f"[{r['product_id']}] {r['product_name']}\n"
            f"{price_text}, {rating_text}{count_text}\n"
            f"{excerpts}"
        )
    return "\n\n".join(blocks)


def call_llm(llm, messages, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            return llm.invoke(messages)
        except Exception as e:
            # errors can arrive wrapped in an ExceptionGroup, so check repr(e)
            if attempt < attempts and any(code in repr(e) for code in RETRYABLE):
                time.sleep(5 * attempt)
                continue
            raise


def find_citations(text):
    """Return every product id written inside square brackets."""
    found = []
    for group in re.findall(r"\[([^\]]+)\]", text):
        for part in re.split(r"[,\s]+", group):
            if re.fullmatch(r"[A-Z0-9]{10}", part) and part not in found:
                found.append(part)
    return found


def answer_question(question, method="hybrid", k=TOP_K, results=None):
    if results is None:
        results = get_search(method)(question, k=k)
    facts = get_facts([r["product_id"] for r in results])
    question_vec = vs.model.encode(question, normalize_embeddings=True)
    kw_scores = ks.bm25.get_scores(ks.tokenize(question))
    context = build_context(results, facts, question_vec, kw_scores)

    llm = ChatNVIDIA(model=LLM_MODEL, temperature=0, max_completion_tokens=4096)
    messages = [
        ("system", SYSTEM_PROMPT),
        ("human", f"Products:\n\n{context}\n\nQuestion: {question}"),
    ]
    response = call_llm(llm, messages)
    answer = (response.content or "").strip()
    if not answer and response.response_metadata.get("finish_reason") == "length":
        # the model used its whole output budget thinking: try once more with a bigger one
        llm_long = ChatNVIDIA(model=LLM_MODEL, temperature=0, max_completion_tokens=8192)
        response = call_llm(llm_long, messages)
        answer = (response.content or "").strip()
    if not answer:
        reason = response.response_metadata.get("finish_reason")
        raise RuntimeError(
            f"Empty answer from {LLM_MODEL} (finish_reason={reason}). Try a larger max_tokens."
        )

    retrieved = [r["product_id"] for r in results]
    cited = find_citations(answer)
    return {
        "question": question,
        "method": method,
        "model": LLM_MODEL,
        "tokens": response.response_metadata.get("token_usage"),
        "answer": answer,
        "retrieved_ids": retrieved,
        "cited_ids": cited,
        "invalid_ids": [c for c in cited if c not in retrieved],   # cited but never shown to the model
        "sources": results,
    }


if __name__ == "__main__":
    print("model in use:", LLM_MODEL)
    for q in [
        "Which HP memory card is 32GB?",
        "wireless USB adapter that buyers say works out of the box on Ubuntu Linux",
        "which 50-inch 4K TV has 60W speakers and a 3-year warranty?",
        "a compact countertop microwave oven with auto-cook menus and a defrost setting",
    ]:
        start = time.time()
        r = answer_question(q)
        print("\nQ:", q)
        print("A:", r["answer"])
        print("retrieved:", r["retrieved_ids"])
        print("cited:", r["cited_ids"], "| not in retrieved:", r["invalid_ids"])
        print(f"time: {time.time() - start:.1f}s | tokens: {r['tokens']}")