# Semantic misrank (Strict Same-PSPP)

Figure: [`../../images/02_reranking_semantic_misrank_pairwise_accuracy_bars.pdf`](../../images/02_reranking_semantic_misrank_pairwise_accuracy_bars.pdf).

Full table: `data/analysis/02_reranking_semantic_misrank/semantic_misrank_correction.csv`.

Left: pairwise accuracy on all same-type pairs (`score(pos) > score(neg)`; Embedding uses `retrieved_score`).
Right: Strict-pool **nDCG@20 / R-Precision** on queries that contain at least one embedding-misranked pair (`emb(neg) >= emb(pos)`). Δ CI = paired bootstrap over those queries.

| 模型规模 | 全部同类型对：Embedding 准确率 | Stage 1 | Stage 2 | 错排查询：nDCG@20 S1 | S2 | Δ nDCG（95% CI） | R-Precision S1 | S2 | Δ R-P（95% CI） |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| 0.6B | 85.51 | 89.26 | 89.46 | 73.54 | 74.36 | +0.82 [+0.50, +1.12] * | 57.30 | 58.18 | +0.88 [+0.45, +1.29] * |
| 4B | 85.51 | 92.59 | 92.75 | 79.21 | 79.93 | +0.72 [+0.47, +0.95] * | 62.84 | 64.00 | +1.16 [+0.77, +1.50] * |
| 8B | 85.51 | 93.05 | 93.18 | 80.34 | 81.05 | +0.71 [+0.46, +0.97] * | 64.37 | 64.87 | +0.50 [+0.06, +0.95] * |

Queries (all / misrank): 0.6B 1996/1463, 4B 1996/1463, 8B 1996/1463. Pairs (all / misrank-defining): 0.6B 3249816/725155, 4B 3249816/725155, 8B 3249816/725155.
