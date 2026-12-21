# Product search assistant

A question-answering tool over about 1,350 Amazon India electronics and home products. You type a question. The system decides whether it needs a table query (counts, prices, rankings), a text search over descriptions and reviews, or both. It then answers and shows the product ids it used, so you can check them.

I built it to do two things: compare four search methods on questions I wrote and verified myself, and see which results still hold on questions I had not tuned anything for. The results, including the parts that did not work, are below.

## How a question is handled

1. **Router** (`router.py`): one model call reads the question and picks `sql`, `search` or `both`.
2. **sql**: the model writes one SELECT query for the `products` table. A validator (`safety.py`) accepts only a single read-only SELECT, and the query runs on a read-only DuckDB connection.
3. **search**: hybrid search (keyword plus vector) finds the top 5 products, and the model writes a short answer that cites product ids.
4. **both**: the model first writes a query that returns the ids of products passing the number conditions (price, rating, discount, category). Hybrid search then ranks only those products, and the model writes the answer.
5. **API** (`api.py`): a FastAPI endpoint wraps all of this. If the model call fails, it returns the closest text matches with a message instead of an error.

## Data

- **Source:** Hugging Face dataset "Amazon India" `amazon.csv`,https://huggingface.co/datasets/syedjaferk/amazon_sales_dataset, downloaded on 2026-12-08.
- **License:** Not found on the Hugging Face page, with no terms stated. Because of that, the raw CSV, the cleaned CSV, the database and the embeddings are **not** in this repo. You download the data yourself and rebuild everything with the scripts below.
- **Snapshot:** the `qid` values in `product_link` appear to be Unix timestamps. They decode to 5 January 2023 (UTC), so prices, ratings and review counts are from about that date, nearly four years before I downloaded the file. This is my reading of the links, not something the dataset documents.
- **Cleaning:** 1,465 rows in, 1,351 rows and 14 columns out. Details and every decision are in [`docs/cleaning_log.md`](docs/cleaning_log.md).

## Setup

You need Python 3, internet access for the first run (it downloads two small models from Hugging Face), and an NVIDIA API key.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in:

```
NVIDIA_API_KEY=your key here
LLM_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
```

The model is a setting because models on the free NVIDIA endpoint change. When I started, my first choice (`nvidia/nemotron-3-ultra-550b-a55b`) was degraded, and of the 103 chat models my key listed, only one answered: the one above. If it stops working, pick another model your key can call.

## Build the data (run in this order)

Download the dataset and save it as `data/raw/amazon.csv`. Then:

```powershell
python clean_products.py
python build_db.py
python build_chunks.py
python build_embeddings.py
```

| Step | What it does | Expected output |
|---|---|---|
| `clean_products.py` | Cleans `data/raw/amazon.csv` into `data/clean/amazon_clean.csv` | `(1351, 14)` |
| `build_db.py` | Creates `data/products.duckdb` with the `products` table and a `column_descriptions` data dictionary | 1,351 rows, 14 descriptions |
| `build_chunks.py` | Cuts product text into chunks and adds the `chunks` table | 7,607 chunks |
| `build_embeddings.py` | Embeds every chunk into `data/chunk_embeddings.npz` | shape `(7607, 384)`, about 80 seconds on my CPU |

Each script has asserts, so a wrong count stops with an error.

## Run it

```powershell
python answer.py          # a few sample questions through search and answer
python sql_agent.py       # a few sample questions through the SQL agent
python router.py          # a few sample questions through the whole router
python -m uvicorn api:app --port 8000
```

With the API running, open `http://127.0.0.1:8000/docs`, choose `POST /ask`, and send `{"question": "a Bluetooth speaker under 1500 rupees"}`. The response has the route, the answer, the SQL (for table questions), the products used with price and rating, and the time taken. `GET /health` answers immediately without calling the model. Each request is logged to `logs/requests.jsonl` (question, route, seconds, error).

Answers take roughly 20 to 60 seconds, almost all of it the model thinking. Searching itself takes milliseconds. The API handles one request at a time.

## How I chunked and searched

- **Chunks:** `about_product` is split on its `|` bullets and whole bullets are packed into chunks of about 500 characters. `review_content` (several reviews joined by commas) is cut by length at word boundaries, about 500 characters with a 50-character overlap. That gives 7,607 chunks (2,881 from descriptions, 4,726 from reviews).
- **Product name in every chunk:** the name is added to each chunk's text in all indexes. This fixed review chunks that never mention the model ("this phone" instead of "Galaxy M13"), but it can also let words in a name pull a score, so it is a trade-off.
- **Ranking is by product:** each method takes the best chunk per product and returns the top products.
- **Shared reviews:** some products are listed as several variants (colour, storage, 4G or 5G) that share the same review text. 572 chunk texts appear more than once, involving about 20% of chunks. Ranking by product stops one review text from filling the whole top 5, and for review questions any variant of the same model counts as correct.

The four methods:

| Method | File | How it works |
|---|---|---|
| Keyword | `keyword_search.py` | BM25 (`rank-bm25`) over tokenised chunks |
| Vector | `vector_search.py` | `all-MiniLM-L6-v2` embeddings, cosine similarity |
| Hybrid | `hybrid_search.py` | keyword and vector rankings combined with reciprocal rank fusion (constant 60) |
| Hybrid + reranker | `rerank_search.py` | the top 20 hybrid products reordered by the cross-encoder `ms-marco-MiniLM-L-6-v2` |

## Retrieval results

**Test sets.** I wrote the questions and chose the correct product ids myself, and checked each answer list against the data with scripts.

- **Dev set:** 28 scored questions in `evals/retrieval_questions.json` (11 spec, 11 descriptive, 6 review), plus one question with no correct answer that is shown but not scored. I wrote them before running any search method on them. Some reuse wording from the listings, which favours keyword search.
- **Held-out set:** 9 scored questions in `evals/heldout_questions.json` (3 spec, 4 review, 2 descriptive), plus one with no correct answer. These were deliberately worded differently from the listings, mostly from the Home&Kitchen category. I committed the file before running any method, and I changed no setting after seeing results.
- **Price and "cheapest" style questions** are not scored here. They are table queries and belong to the router.

**Metrics.** hit@5 is the share of questions where a correct product is in the top 5. MRR is the average of 1 divided by the rank of the first correct product, looking 10 deep (0 if missing).

| Method | Dev hit@5 | Dev MRR | Held-out hit@5 | Held-out MRR |
|---|---|---|---|---|
| Keyword | 0.82 | 0.76 | 0.67 | 0.57 |
| Vector | 0.75 | 0.63 | 0.89 | 0.46 |
| Hybrid | 0.82 | 0.70 | 0.89 | 0.72 |
| Hybrid + reranker | 0.96 | 0.85 | 0.67 | 0.63 |

Per-question results are in `evals/results_*.txt` (dev) and `evals/heldout_*.txt` (held-out).

**Speed** (average per query, warm, one CPU laptop, 28 dev questions): keyword 15 ms, vector 8 ms, hybrid 34 ms, reranker 213 ms.

**What I found**

- The reranker was clearly best on the dev set and fell back to the level of keyword search on the held-out set. Hybrid was the most consistent across both. I would not name a winner from this.
- Keyword search is strong on exact details (sizes, wattages, colours) and misses when the question uses different words from the text, for example "drunk" against "drunken" and "restarting" against "restart".
- Vector search finds loosely worded questions that keyword search misses, but is weaker on exact specs.
- On three held-out misses I looked at, the reranker only saw one chunk per product. For the room heater question it was the description, not the review with the complaint. For the "earbud lost its bass" question I suspect the word "bass" in product names pulled the score, but I did not confirm that.
- Number-heavy questions can lose the product type. For a "3-in-1 cable rated 60W or 3A" question, all five results mentioned 60W or 3A, but by their visible names they did not look like 3-in-1 cables.
- For questions with no correct answer, every search method still returned confident-looking products.

## SQL agent

`sql_agent.py` is adapted from my earlier project ([ecommerce-ai-analyst](https://github.com/4fahad1995/ecommerce-ai-analyst)). The model gets the table's column types plus descriptions from the `column_descriptions` table, which spell out the data's conventions: prices are rupees from a snapshot, `discount_percentage` is stored as 64.0 and not 0.64, and missing ratings are NULL, not zero. My finding in that project was that undocumented conventions produce confident wrong answers without any error, so the dictionary is the main part.

I checked five questions against direct queries, and all matched: the cheapest micro USB cable (B0B3MQXNFB at 57.89), counts per main category, 2 missing rating counts, 211 products with a discount of at least 70 percent, and the Home&Kitchen average price (2330.62). This is a smoke test, not a measured accuracy.

## Router results

12 questions in `evals/router_questions.json` (4 table, 4 search, 4 both), written before the router was built, with answers checked against the database.

- **Routing:** 12 of 12 went to the intended tool.
- **Results:** 11 of 12 correct (table questions: the number matches; search and both: a correct product in the top 5). The miss was the "3-in-1 cable rated 60W or 3A" question, which is a search miss and not a routing one.
- **Honest limits:** 12 questions is a small set, and most are clearly one type. It does not show how the router copes with vague or mixed wording.
- One question was changed before the run: "rating above 4.0 under 1000 rupees" had no matching product, so it became "under 700 rupees".

## Answer step

The answer step sends the question, the top 5 products (price and rating read from the table) and two excerpts per product to the model. The excerpts are the chunks of that product that rank best by meaning and by keywords combined. The prompt tells the model to use only what it was shown, cite product ids in square brackets, and say so when nothing matches.

- **For the two questions with no right answer** (a 50-inch TV with 60W speakers and a 3-year warranty, and a microwave oven), the model said nothing matched in every run I did.
- **One answer was wrong against the data.** For "wireless USB adapter that works out of the box on Ubuntu", it recommended a Bluetooth adapter and said no WiFi adapter was confirmed. The database has a review for three TP-Link WiFi dongles saying they worked out of the box on Ubuntu 22, but the model was shown other reviews of those products. I tried a better excerpt choice and the answer stayed wrong.
- **What the citation check covers:** it only confirms that every cited id was among the five products shown to the model. It does not check that each claim is true.
- **I have not measured answer quality.** I read a handful of answers by hand and checked three quoted reviews against the data.

## Limits

- Small test sets (28 and 9 questions). One question moves hit@5 by 3.6 points on the dev set and 11 points on the held-out set, so small differences are noise.
- One dataset, one embedding model, one reranker, one chunk size, one answer model.
- Most questions were run once. The answer model is a reasoning model and its output varies from run to run.
- The answer model sees only 5 products with 2 excerpts each, so "no match" means no match among those five.
- Table questions that filter by product name (for example "cheapest micro USB cable") are only as good as the filter. A name pattern can also match accessories.
- Reliability: of 9 logged API requests, 8 worked (21 to 59 seconds) and 1 fell back to plain search results at 72 seconds, because the model used its whole output budget on reasoning and returned an empty answer. I added a retry with a larger budget but have not seen it tested on a real failure. In fallback mode, limits in the question (such as a price) are not applied, and the response says so.
- Several products carry review text from only one capture of the listing, and shared reviews across variants mean review-based answers can be attributed to a sibling product.
- The free model endpoint is a dependency I do not control.

## Not done yet

- A Docker setup. [PLACEHOLDER: replace this line once a Dockerfile has been built and run.]
- A public deployment. The app is heavy (PyTorch and two small models), answers take about a minute, and the dataset license is unclear, so I have not published a hosted version.
- A test set for answer quality and a larger set for the SQL agent.
- Reading several chunks per product in the reranker, which is the first thing I would try next.

## Repo layout

```
clean_products.py        cleaning, raw CSV to clean CSV
build_db.py              products table and data dictionary
build_chunks.py          chunks table
build_embeddings.py      chunk embeddings
keyword_search.py  vector_search.py  hybrid_search.py  rerank_search.py
answer.py                search results to a cited answer
sql_agent.py  safety.py  table questions and the read-only SQL check
router.py                picks sql, search or both
api.py                   FastAPI endpoint
run_retrieval_evals.py   score a search method on a question file
run_router_evals.py      score the router
evals/                   questions, per-question results
docs/cleaning_log.md     every cleaning decision
data/                    local only, not in the repo
logs/                    local only, not in the repo
```

Run a search evaluation with `python run_retrieval_evals.py <keyword|vector|hybrid|rerank> [heldout_questions.json]`, and the router evaluation with `python run_router_evals.py`.

## How this was built

I wrote the code with AI assistance (Claude). I wrote the evaluation questions and chose their correct answers myself, checked the answer lists against the data with scripts, and can explain each step. The results above are what the scripts printed, including the ones I did not expect.