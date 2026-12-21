import json
from pathlib import Path

from router import route_question

BASE_DIR = Path(__file__).resolve().parent
questions = json.loads((BASE_DIR / "evals" / "router_questions.json").read_text(encoding="utf-8"))

rows = []
for q in questions:
    try:
        r = route_question(q["question"], generate_answer=False)
    except Exception as e:      # keep going if one call fails
        print(f"{q['id']} ERROR: {repr(e)[:120]}")
        rows.append({"id": q["id"], "expected": q["route"], "got": "error", "route_ok": False,
                     "result_ok": False, "seconds": 0, "question": q["question"], "raw": ""})
        continue

    if q["route"] == "sql":
        got_value = None
        if r["route"] == "sql" and r["rows"] and r["rows"][0]:
            got_value = r["rows"][0][0]
        try:
            result_ok = got_value is not None and abs(float(got_value) - float(q["expected_answer"])) < 1e-6
        except (TypeError, ValueError):
            result_ok = False
    else:
        top5 = r["retrieved_ids"][:5]
        result_ok = any(pid in q["correct_product_ids"] for pid in top5)

    rows.append({"id": q["id"], "expected": q["route"], "got": r["route"],
                 "route_ok": r["route"] == q["route"], "result_ok": result_ok,
                 "seconds": r["seconds"], "question": q["question"], "raw": r["route_raw"]})
    print(f"{q['id']} | expected {q['route']:<6} | got {r['route']:<6} | route {'OK ' if rows[-1]['route_ok'] else 'WRONG'} "
          f"| result {'OK ' if result_ok else 'MISS'} | {r['seconds']}s")

n = len(rows)
print("\nROUTING: correct", sum(r["route_ok"] for r in rows), "of", n)
print("RESULTS: correct", sum(r["result_ok"] for r in rows), "of", n,
      "(sql: number matches; search and both: a correct product in the top 5)")

print("\nBY EXPECTED ROUTE")
for route in ("sql", "search", "both"):
    subset = [r for r in rows if r["expected"] == route]
    if subset:
        print(f"  {route:<6} n={len(subset)} | routed right: {sum(r['route_ok'] for r in subset)}"
              f" | result right: {sum(r['result_ok'] for r in subset)}")

wrong = [r for r in rows if not r["route_ok"]]
if wrong:
    print("\nWRONG ROUTE")
    for r in wrong:
        print(f"  {r['id']} expected {r['expected']}, got {r['got']} | {r['question'][:60]} | model said: {r['raw'][:40]!r}")

print("\nseconds per question: min", min(r["seconds"] for r in rows), "max", max(r["seconds"] for r in rows))