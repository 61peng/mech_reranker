# Retrieval difficulty on easy and hard negatives

Seven pretrained rerankers are evaluated without task-specific adaptation. Scores are percentages. The easy setting uses randomly sampled negatives. The hard setting uses expert-reviewed negatives retrieved through similar causal relations.

| Model | Easy R-Prec | Hard R-Prec | Easy nDCG@20 | Hard nDCG@20 |
|---|---:|---:|---:|---:|
| Jina Reranker v3 | 68.64 | 43.13 | 83.18 | 56.81 |
| BGE-Reranker-v2.5-Gemma2 | 87.56 | 45.48 | 95.90 | 59.66 |
| ZeRank-2 | 86.86 | 48.89 | 95.25 | 64.01 |
| Contextual AI Reranker v2 | 89.79 | 52.52 | 96.10 | 67.62 |
| Qwen3-Reranker-0.6B | 86.77 | 47.32 | 94.90 | 62.30 |
| Qwen3-Reranker-4B | 92.53 | 52.33 | 97.87 | 67.48 |
| Qwen3-Reranker-8B | 92.57 | 52.42 | 97.98 | 67.24 |

Mean R-Precision is 86.39 on the easy setting and 48.87 on the hard setting. Mean nDCG@20 is 94.45 and 63.59, respectively.

![R-Precision and nDCG@20 on both test settings](../../images/01_benchmark_easy_hard_rerank.png)

[Figure (PDF)](../../images/01_benchmark_easy_hard_rerank.pdf)
