# Pairwise accuracy with PSPP type held constant

Each pair contains a supporting and a non-supporting item whose source relations both share the query’s PSPP type. A pair is correct when the positive item scores strictly higher. Accuracy is computed within each query, then averaged over 1,996 eligible queries (3,249,816 pairs). The embedding baseline reads the stored candidate retrieval score (`retrieved_score`).

| Reranker size | Retrieval-score baseline | Stage 1 | Stage 2 |
|:---|---:|---:|---:|
| 0.6B | 85.51 | 89.26 | 89.46 |
| 4B | 85.51 | 92.59 | 92.75 |
| 8B | 85.51 | 93.05 | 93.18 |

![Accuracy on same-type positive and negative evidence pairs](../../images/02_reranking_semantic_misrank_pairwise_accuracy_bars.png)

[Figure (PDF)](../../images/02_reranking_semantic_misrank_pairwise_accuracy_bars.pdf)

## Queries with at least one baseline ordering error

On 1,463 queries a negative item equaled or exceeded a positive item’s retrieval score (725,155 such pairs). The following metrics evaluate the **entire strict pool** for these queries. Differences are Stage 2 minus Stage 1, with paired 95% bootstrap intervals in percentage points.

| Size | nDCG@20, Stage 1 / 2 | Difference [95% CI] | R-Precision, Stage 1 / 2 | Difference [95% CI] |
|:---|---:|---:|---:|---:|
| 0.6B | 73.54 / 74.36 | +0.82 [+0.50, +1.12] | 57.30 / 58.18 | +0.88 [+0.45, +1.29] |
| 4B | 79.21 / 79.93 | +0.72 [+0.47, +0.95] | 62.84 / 64.00 | +1.16 [+0.77, +1.50] |
| 8B | 80.34 / 81.05 | +0.71 [+0.46, +0.97] | 64.37 / 64.87 | +0.50 [+0.06, +0.95] |
