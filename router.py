import re
import time

import duckdb

import hybrid_search as hs
from answer import answer_question
from safety import UnsafeSQL, validate_sql
from sql_agent import MAX_ATTEMPTS, MODEL, ask as sql_ask, call_llm, clean_sql, run_sql, schema_text

TOP_K = 5
DEFAULT_DEPTH = 50     # how deep hybrid search looks normally
FILTER_DEPTH = 400     # deeper when a table filter is applied, so passing products are not cut off

ROUTE_PROMPT = """You route shopping questions about a product catalog to the right tool.

Tools:
- sql: the answer comes from counting, averaging, sorting or filtering the table columns (price, discount percentage, rating, number of ratings, category). The answer is a number or a ranked list.
- search: the question is about what products are like, answered from product descriptions and customer reviews. A number inside the question that is a product spec (for example 5000mAh, 65W or 1.5 ton) is still a search question.
- both: the question describes a kind of product and also sets a limit on price, rating or discount, so a table filter and a text search are both needed.

Reply with exactly one word: sql, search or both.

Examples:
how many products are in the Toys&Games category -> sql
which product has the most ratings -> sql
a mixer grinder that buyers say is very noisy -> search
a 1.5 ton split AC with a copper condenser -> search
a Bluetooth speaker under 2000 rupees -> both
a well rated trimmer for men under 800 rupees -> both"""

FILTER_PROMPT = f"""You write DuckDB SQL for a table named products.
Return the product_id of every product that satisfies the number and category conditions of the question: price (discounted_price), discount_percentage, rating, rating_count, main_category or sub_category.
Ignore the description of what kind of product it is (for example frother, phone or cable). Text search handles that part.
If the question has no such condition, return SELECT product_id FROM products.
Do not add LIMIT. Return only the product_id column, as one SQL SELECT query, with no explanation and no markdown.

Columns:
{schema_text()}"""


def classify(question):
    raw = call_llm([("system", ROUTE_PROMPT), ("human", question)])
    match = re.search(r"\b(sql|search|both)\b", raw.lower())
    return (match.group(1) if match else "search"), raw


def get_filter_ids(question):
    """Ask the model for a filter query and run it. Returns (sql, ids, errors)."""
    messages = [("system", FILTER_PROMPT), ("human", question)]
    errors = []
    for _ in range(MAX_ATTEMPTS):
        raw = call_llm(messages)
        sql = clean_sql(raw)
        try:
            sql = validate_sql(sql)
            columns, rows = run_sql(sql)
            if [c.lower() for c in columns] != ["product_id"]:
                raise ValueError("the query must return only the product_id column")
        except (UnsafeSQL, duckdb.Error, ValueError) as e:
            errors.append(str(e))
            messages += [
                ("assistant", raw),
                ("human", f"That query failed: {e}\nReturn a corrected query: one SELECT statement, no explanation."),
            ]
            continue
        return sql, [r[0] for r in rows], errors
    return None, None, errors


def search_within(question, allowed=None, k=TOP_K):
    """Hybrid search. If allowed is a set of product ids, only those products can be returned."""
    hs.DEPTH = FILTER_DEPTH if allowed is not None else DEFAULT_DEPTH
    hits = hs.search_products(question, k=FILTER_DEPTH if allowed is not None else k)
    if allowed is not None:
        hits = [h for h in hits if h["product_id"] in allowed]
    return hits[:k]


def route_question(question, generate_answer=True):
    started = time.time()
    route, route_raw = classify(question)
    out = {"question": question, "route": route, "route_raw": route_raw, "model": MODEL,
           "sql": None, "rows": [], "retrieved_ids": [], "filter_size": None,
           "answer": None, "errors": []}

    if route == "sql":
        r = sql_ask(question, summarize=generate_answer)
        out.update(sql=r["sql"], rows=r["rows"], answer=r["answer"], errors=r["errors"])
    else:
        allowed = None
        if route == "both":
            sql, ids, errors = get_filter_ids(question)
            out["sql"], out["errors"] = sql, errors
            if ids is not None:
                allowed = set(ids)
                out["filter_size"] = len(allowed)
            # if the filter query failed, we fall back to an unfiltered search
        results = search_within(question, allowed)
        out["retrieved_ids"] = [r["product_id"] for r in results]
        if generate_answer:
            if results:
                out["answer"] = answer_question(question, results=results)["answer"]
            else:
                out["answer"] = "No products match both the description and the limits in the question."

    out["seconds"] = round(time.time() - started, 1)
    return out


if __name__ == "__main__":
    print("model in use:", MODEL)
    for q in [
        "how many products are in the Car&Motorbike category",
        "a mixer grinder that buyers say is very noisy",
        "a Bluetooth speaker under 1500 rupees",
    ]:
        r = route_question(q)
        print("\nQ:", q)
        print("route:", r["route"], "| filter size:", r["filter_size"], "| time:", r["seconds"], "s")
        print("SQL:", r["sql"])
        print("retrieved:", r["retrieved_ids"])
        print("A:", r["answer"])