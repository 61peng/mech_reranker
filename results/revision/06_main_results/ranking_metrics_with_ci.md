# Ranking results on the hard test set

All systems rank the same 200 candidates for each of 2,000 test queries. The table reports query-averaged percentages. PFT and LFT denote pointwise and listwise full fine-tuning.

| Model | Size | Recall@20 | MRR | MAP | R-Precision | nDCG@20 |
|:---|---:|---:|---:|---:|---:|---:|
| BM25 | — | 45.51 | 85.71 | 43.06 | 39.96 | 53.19 |
| TF-IDF | — | 46.44 | 86.49 | 44.12 | 40.82 | 54.20 |
| QLM-Dirichlet | — | 44.25 | 82.49 | 40.41 | 38.05 | 50.68 |
| SPLADE-v3 | 0.1B | 43.82 | 79.63 | 40.78 | 37.81 | 50.43 |
| MatSciBERT | 0.1B | 44.01 | 80.08 | 40.79 | 37.67 | 50.26 |
| SPECTER2 | 0.1B | 46.02 | 85.58 | 44.04 | 40.40 | 53.82 |
| ColBERTv2 | 0.1B | 40.42 | 76.01 | 37.69 | 35.15 | 46.87 |
| E5-large-v2 | 0.3B | 41.52 | 75.76 | 37.68 | 35.41 | 47.20 |
| BGE-large-en-v1.5 | 0.3B | 35.39 | 67.67 | 31.73 | 29.86 | 40.49 |
| GTE-large-en-v1.5 | 0.4B | 35.08 | 61.56 | 30.43 | 28.80 | 38.12 |
| monoT5 | 0.2B | 44.91 | 84.73 | 42.92 | 39.49 | 52.41 |
| RankT5 | 0.2B | 45.06 | 85.31 | 43.06 | 39.69 | 52.73 |
| Jina Reranker v3 | 0.6B | 49.87 | 86.35 | 45.72 | 43.13 | 56.81 |
| ZeRank-2 | 4B | 55.10 | 92.05 | 53.96 | 48.89 | 64.01 |
| Contextual AI Reranker v2 | 6B | 57.99 | 94.50 | 57.74 | 52.52 | 67.62 |
| Matryoshka Re-Ranker | 7B | 52.22 | 86.25 | 49.36 | 45.45 | 59.60 |
| RankLLaMA-v1-7B | 7B | 38.39 | 60.34 | 31.57 | 30.58 | 40.10 |
| BGE-Reranker-v2.5-Gemma2 | 9B | 51.02 | 89.94 | 49.41 | 45.48 | 59.66 |
| ERank | 14B | 56.13 | 90.42 | 52.57 | 49.19 | 64.32 |
| Qwen3-Reranker | 8B | 57.98 | 94.28 | 57.59 | 52.42 | 67.24 |
| Qwen3-Reranker + PFT | 8B | 65.68 | 94.94 | 65.82 | 59.39 | 74.56 |
| Qwen3-Reranker + LFT | 8B | 65.24 | 95.13 | 65.56 | 58.99 | 74.26 |
| Mech-Ranker | 0.6B | 61.69 | 95.64 | 62.75 | 56.97 | 71.85 |
| Mech-Ranker | 4B | 67.38 | 97.27 | 69.57 | 62.55 | 77.63 |
| Mech-Ranker | 8B | 68.65 | 97.38 | 70.76 | 63.35 | 78.67 |

Intervals use the 2.5th and 97.5th percentiles of 1,000 query-level bootstrap samples (seed 0). [All metrics, bootstrap standard deviations and intervals (CSV)](ranking_metrics_with_ci.csv) · [Paired differences between training stages (CSV)](paired_differences_with_ci.csv)

<details>
<summary>95% confidence intervals for R-Precision and nDCG@20</summary>

| Model | Size | R-Precision | nDCG@20 |
|:---|---:|---:|---:|
| BM25 | — | [39.18, 40.79] | [52.33, 54.10] |
| TF-IDF | — | [40.04, 41.64] | [53.36, 55.09] |
| QLM-Dirichlet | — | [37.30, 38.84] | [49.79, 51.61] |
| SPLADE-v3 | 0.1B | [36.92, 38.71] | [49.49, 51.34] |
| MatSciBERT | 0.1B | [36.77, 38.55] | [49.25, 51.28] |
| SPECTER2 | 0.1B | [39.48, 41.27] | [52.86, 54.75] |
| ColBERTv2 | 0.1B | [34.28, 36.01] | [45.91, 47.86] |
| E5-large-v2 | 0.3B | [34.56, 36.25] | [46.25, 48.12] |
| BGE-large-en-v1.5 | 0.3B | [29.11, 30.61] | [39.61, 41.36] |
| GTE-large-en-v1.5 | 0.4B | [27.97, 29.63] | [37.12, 39.10] |
| monoT5 | 0.2B | [38.59, 40.39] | [51.46, 53.35] |
| RankT5 | 0.2B | [38.85, 40.56] | [51.82, 53.64] |
| Jina Reranker v3 | 0.6B | [42.39, 43.97] | [56.03, 57.69] |
| ZeRank-2 | 4B | [47.99, 49.75] | [63.16, 64.84] |
| Contextual AI Reranker v2 | 6B | [51.65, 53.40] | [66.84, 68.43] |
| Matryoshka Re-Ranker | 7B | [44.60, 46.35] | [58.69, 60.49] |
| RankLLaMA-v1-7B | 7B | [29.81, 31.35] | [39.19, 40.98] |
| BGE-Reranker-v2.5-Gemma2 | 9B | [44.57, 46.34] | [58.79, 60.51] |
| ERank | 14B | [48.30, 50.13] | [63.49, 65.14] |
| Qwen3-Reranker | 8B | [51.61, 53.24] | [66.43, 68.04] |
| Qwen3-Reranker + PFT | 8B | [58.51, 60.29] | [73.78, 75.33] |
| Qwen3-Reranker + LFT | 8B | [58.18, 59.86] | [73.52, 75.09] |
| Mech-Ranker | 0.6B | [56.20, 57.82] | [71.13, 72.61] |
| Mech-Ranker | 4B | [61.77, 63.36] | [76.97, 78.33] |
| Mech-Ranker | 8B | [62.59, 64.16] | [78.04, 79.30] |

</details>
