# Easy vs hard rerank (baseline models on both splits)

Figure: [`../../images/01_benchmark_easy_hard_rerank.pdf`](../../images/01_benchmark_easy_hard_rerank.pdf).

Full table: `data/analysis/01_benchmark_easy_hard_rerank/easy_hard_rerank.csv`.

| Model | Easy R-Prec | Hard R-Prec | Easy nDCG@20 | Hard nDCG@20 |
|---|---:|---:|---:|---:|
| Jina Reranker v3 | 68.64 | 43.13 | 83.18 | 56.81 |
| BGE-Reranker-v2.5-Gemma2 | 87.56 | 45.48 | 95.90 | 59.66 |
| ZeRank-2 | 86.86 | 48.89 | 95.25 | 64.01 |
| Contextual AI Reranker v2 | 89.79 | 52.52 | 96.10 | 67.62 |
| Qwen3-Reranker-0.6B | 86.77 | 47.32 | 94.90 | 62.30 |
| Qwen3-Reranker-4B | 92.53 | 52.33 | 97.87 | 67.48 |
| Qwen3-Reranker-8B | 92.57 | 52.42 | 97.98 | 67.24 |

Mean across plotted models — R-Precision: easy 86.39, hard 48.87; nDCG@20: easy 94.45, hard 63.59.
