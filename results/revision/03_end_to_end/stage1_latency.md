# Full-pipeline latency

Mean milliseconds per query with up to 200 evidence candidates. Total latency sums candidate construction, retrieval, evidence aggregation and reranking.

| Retrieval | Reranker | Cand. construct | Retrieval | Evidence agg. | Reranking | Total |
|---|---|---:|---:|---:|---:|---:|
| DER (BM25) | MECH-Ranker-8B | — | 3335.8 | — | 2586.2 | 5922.0 |
| RER (BM25) | MECH-Ranker-8B | — | 814.2 | 1.5 | 2586.2 | 3401.9 |
| DER (Qwen3-Embedding-8B) | MECH-Ranker-8B | 36.0 | 24.7 | — | 2586.2 | 2646.9 |
| RER (Qwen3-Embedding-8B) | MECH-Ranker-8B | 34.0 | 10.0 | 3.9 | 2586.2 | 2634.1 |
| RER (Qwen3-Embedding-8B) | MECH-Ranker-4B | 34.0 | 10.0 | 3.9 | 2012.3 | 2060.2 |
| RER (Qwen3-Embedding-8B) | MECH-Ranker-0.6B | 34.0 | 10.0 | 3.9 | 752.3 | 800.2 |

Notes:
- BM25: mean ms/q over 2000 queries from `step8_bm25_retrieval/summary.json`.
- Qwen stage-1: torch FlatIP on GPU, 100 queries (seed=42); RER 1×GPU, DER 2×GPU shard.
- Cand. construct = query embedding API; Evidence agg. = RER fill only.
- Reranking = wall_sec/2000×1000 (0.6B 1504.6s, 4B 4024.6s, 8B 5172.3s).
