# Product Search Assistant

## Retrieval results

I compared four ways of finding the right product for a question, on two sets of questions I wrote and verified myself.

**Methods** (all rank products, using the best-matching chunk per product):
- **Keyword:** BM25 over chunks, with the product name added to each chunk.
- **Vector:** `all-MiniLM-L6-v2` embeddings, cosine similarity.
- **Hybrid:** keyword and vector rankings combined with reciprocal rank fusion (constant 60).
- **Hybrid + reranker:** the top 20 hybrid products reordered by `cross-encoder/ms-marco-MiniLM-L-6-v2`.

**Metrics:** hit@5 (the correct product is in the top 5) and MRR (1 divided by the rank of the first correct product, looking 10 deep).

**Question sets**
- Dev set: 28 scored questions plus 1 with no correct answer (spec, review and descriptive types). Written before I ran any method. A price-sort question was moved to `router_questions.json` because it is a SQL job, not a text search.
- Held-out set: 9 scored questions plus 1 with no correct answer, mostly from Home&Kitchen, deliberately reworded away from the listing text. Answer lists were checked against the data before any method was run. [add any ids you added or removed and why]

| Method | Dev hit@5 | Dev MRR | Held-out hit@5 | Held-out MRR |
|---|---|---|---|---|
| Keyword | 0.82 | 0.76 | 0.67 | 0.57 |
| Vector | 0.75 | 0.63 | 0.89 | 0.46 |
| Hybrid | 0.82 | 0.70 | 0.89 | 0.72 |
| Hybrid + reranker | 0.96 | 0.85 | 0.67 | 0.63 |

**Speed** (average per query, warm, one CPU laptop, 28 dev questions): keyword 15 ms, vector 8 ms, hybrid 34 ms, reranker 213 ms.

**What I found**
- The reranker was best on the dev set but did not hold up on the held-out set. Hybrid was the most consistent across both.
- Keyword search is strong on exact details (sizes, wattages, colours) and weak when the question uses different words from the text (for example "drunk" vs "drunken", "restarting" vs "restart").
- Vector search finds loosely worded questions that keyword search misses, but is weaker on exact specs.
- On three held-out misses, the reranker only saw one chunk per product, and in the cases I inspected it was not the chunk with the answer. Reading several chunks per product is future work.
- Price and filter questions ("cheapest", "under 8000 rupees") are not a text search problem. They go to the SQL side.
- For questions with no correct answer, every method still returns confident-looking products.

**Limits**
- Small sets (28 and 9 questions), one run each. One question moves hit@5 by 3.6 points on the dev set and 11 points on the held-out set, so small gaps are noise.
- One dataset, one embedding model, one reranker, one chunk size.
- Many dev questions reuse wording from the listings, which favours keyword search.
- Product variants (colour, RAM) share review text, so for review questions any variant counts as correct.
- I did not tune any setting on these questions.
- The code was written with AI assistance. I wrote and verified the questions and answer ids myself, and I can explain each step.