import os
import time
from pathlib import Path

import duckdb
from dotenv import load_dotenv
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from safety import UnsafeSQL, validate_sql

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DB_PATH = str(BASE_DIR / "data" / "products.duckdb")
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
MAX_ATTEMPTS = 3
RETRYABLE = ("429", "502", "503", "504")   # temporary API errors

llm = ChatNVIDIA(model=MODEL, temperature=0, max_completion_tokens=4096)
llm_long = ChatNVIDIA(model=MODEL, temperature=0, max_completion_tokens=8192)


def call_llm(messages, attempts=3):
    for attempt in range(1, attempts + 1):
        try:
            response = llm.invoke(messages)
            text = (response.content or "").strip()
            if not text and response.response_metadata.get("finish_reason") == "length":
                # the model used its whole output budget thinking: try once more with a bigger one
                response = llm_long.invoke(messages)
                text = (response.content or "").strip()
            if not text:
                reason = response.response_metadata.get("finish_reason")
                raise RuntimeError(f"Empty answer from {MODEL} (finish_reason={reason})")
            return text
        except Exception as e:
            # errors can arrive wrapped in an ExceptionGroup, so check repr(e)
            if attempt < attempts and any(code in repr(e) for code in RETRYABLE):
                time.sleep(5 * attempt)
                continue
            raise


def schema_text() -> str:
    """Column names and types, plus the dictionary descriptions."""
    with duckdb.connect(DB_PATH, read_only=True) as con:
        cols = con.execute("DESCRIBE products").fetchall()
        desc = dict(con.execute("SELECT column_name, description FROM column_descriptions").fetchall())
    return "\n".join(f"- {c[0]} ({c[1]}): {desc.get(c[0], '')}" for c in cols)


SQL_PROMPT = f"""You write DuckDB SQL for a table named products.
Only use the products table.
Each row is one product listing, not one review. Count products with COUNT(*).
NULL in rating or rating_count means missing, not zero.
Prices are Indian rupees. discounted_price is what the buyer pays. discount_percentage is a whole number such as 64.0.
Compare text case-insensitively with ILIKE, for example product_name ILIKE '%micro usb%'.
The same model can appear as several products (colour or storage variants), so do not assume one row per model.
When the question asks for products, select product_id and product_name. Add LIMIT 20 unless the question asks for a count or another aggregate.
Do not select about_product, review_title or review_content unless the question asks for them.
Answer exactly what was asked. Do not add filters the question did not mention.

Columns:
{schema_text()}

Return only one SQL SELECT query, with no explanation and no markdown."""


def clean_sql(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("sql").strip()
    return text.rstrip(";").strip()


def run_sql(sql: str):
    with duckdb.connect(DB_PATH, read_only=True,
                        config={"enable_external_access": False}) as con:
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchall()


def ask(question: str, summarize: bool = True) -> dict:
    messages = [("system", SQL_PROMPT), ("human", question)]
    errors = []
    sql = ""

    for attempt in range(1, MAX_ATTEMPTS + 1):
        raw = call_llm(messages)
        sql = clean_sql(raw)
        try:
            sql = validate_sql(sql)
            columns, rows = run_sql(sql)
        except (UnsafeSQL, duckdb.Error) as e:
            errors.append(str(e))
            messages += [
                ("assistant", raw),
                ("human", f"That query failed: {e}\n"
                          "Return a corrected query: one SELECT statement, no explanation."),
            ]
            continue

        answer = None
        if summarize:
            answer = call_llm([
                ("system", "Answer the question in one or two sentences using only the query result. "
                           "Prices are Indian rupees from a dataset snapshot. "
                           "Only mention product ids that appear in the result. "
                           "Do not comment on columns or ids that are missing from the result."),
                ("human", f"Question: {question}\nSQL: {sql}\nColumns: {columns}\nRows: {rows[:20]}"),
            ])
        return {"question": question, "model": MODEL, "sql": sql, "columns": columns,
                "rows": rows, "answer": answer, "attempts": attempt, "errors": errors}

    return {"question": question, "model": MODEL, "sql": sql, "columns": [], "rows": [],
            "answer": "I could not produce a working query.",
            "attempts": MAX_ATTEMPTS, "errors": errors}


if __name__ == "__main__":
    print("model in use:", MODEL)
    for q in [
        "What is the cheapest micro USB cable?",
        "How many products are in each main category?",
        "How many products have no rating count?",
        "How many products have a discount of at least 70 percent?",
        "What is the average discounted price in the Home&Kitchen main category?",
    ]:
        start = time.time()
        r = ask(q)
        print("\nQ:", q)
        print("SQL:", r["sql"])
        print("Attempts:", r["attempts"], "| Errors:", r["errors"])
        print("Answer:", r["answer"])
        print(f"time: {time.time() - start:.1f}s")