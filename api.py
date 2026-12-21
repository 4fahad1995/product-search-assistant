import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from router import MODEL, route_question, search_within

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = str(BASE_DIR / "data" / "products.duckdb")
LOG_PATH = BASE_DIR / "logs" / "requests.jsonl"
LOG_PATH.parent.mkdir(exist_ok=True)

app = FastAPI(title="Product search assistant")
lock = threading.Lock()   # the search code keeps a shared setting, so handle one request at a time


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


def product_details(ids):
    if not ids:
        return []
    marks = ",".join("?" for _ in ids)
    with duckdb.connect(DB_PATH, read_only=True) as con:
        rows = con.execute(
            f"SELECT product_id, product_name, discounted_price, rating FROM products WHERE product_id IN ({marks})",
            list(ids)).fetchall()
    by_id = {r[0]: r for r in rows}
    return [{"product_id": i, "product_name": by_id[i][1], "price": by_id[i][2], "rating": by_id[i][3]}
            for i in ids if i in by_id]


def write_log(entry):
    entry["time"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


@app.post("/ask")
def ask(request: AskRequest):
    question = request.question.strip()
    started = time.time()
    degraded, error = False, None
    try:
        with lock:
            result = route_question(question, generate_answer=True)
    except Exception as e:
        # most likely the answer model is unavailable: fall back to search results with no written answer
        degraded = True
        error = repr(e)[:300]
        try:
            with lock:
                hits = search_within(question)
        except Exception as e2:
            write_log({"question": question, "route": None, "degraded": True,
                       "error": repr(e2)[:300], "seconds": round(time.time() - started, 1)})
            raise HTTPException(status_code=500, detail="Search failed.")
        result = {"route": "fallback_search", "sql": None, "rows": [], "answer": None,
                  "retrieved_ids": [h["product_id"] for h in hits]}

    seconds = round(time.time() - started, 1)
    write_log({"question": question, "route": result["route"], "degraded": degraded,
               "error": error, "seconds": seconds})

    return {
        "question": question,
        "route": result["route"],
        "answer": result["answer"],
        "degraded": degraded,
        "message": ("The answer could not be generated (the model failed or ran out of its output limit), so these are only the closest text matches. "
                    "Limits in the question, such as a price or rating, were NOT applied, "
                    "and counts or prices cannot be answered in this mode.") if degraded else None,
        "sql": result["sql"],
        "rows": result["rows"][:20],
        "products": [dict(p, mentioned_in_answer=bool(result["answer"] and p["product_id"] in result["answer"]))
                     for p in product_details(result["retrieved_ids"])],
        "seconds": seconds,
        "model": MODEL,
    }