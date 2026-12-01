# Reranking time and effectiveness

The timings below belong to the reranker comparison on fixed pools. For component timings measured in the full retrieval pipeline, see the [end-to-end latency table](stage1_latency.md).

| Group | Model | Size | Time (s/query) | nDCG@20 |
|---|---|---|---:|---:|
| baseline | Jina Reranker v3 | 0.6B | 0.2037 | 56.81 |
| baseline | RankT5-base | 0.2B | 0.6579 | 52.73 |
| baseline | monoT5-base | 0.2B | 0.6944 | 52.41 |
| baseline | Qwen3-Reranker-0.6B | 0.6B | 1.0600 | 62.30 |
| baseline | Contextual AI v2 | 6B | 1.1600 | 67.62 |
| baseline | ZeRank-2 | 4B | 1.2900 | 64.01 |
| baseline | RankLLaMA-v1-7B | 7B | 1.3200 | 40.10 |
| baseline | BGE-Reranker-v2.5 | 9B | 1.5300 | 59.66 |
| baseline | Qwen3-Reranker-4B | 4B | 1.7100 | 67.48 |
| baseline | Qwen3-Reranker-8B | 8B | 2.3000 | 67.24 |
| baseline | Matryoshka | 7B | 27.6600 | 59.60 |
| baseline | ERank | 14B | 42.9000 | 64.32 |
| ours | Mech-Ranker (Ours) 0.6B | 0.6B | 0.7523 | 71.85 |
| ours | Mech-Ranker (Ours) 4B | 4B | 2.0123 | 77.63 |
| ours | Mech-Ranker (Ours) 8B | 8B | 2.7059 | 78.67 |

![Reranker runtime versus nDCG@20](../../images/03_end_to_end_reranker_time_ndcg.png)

[Figure (PDF)](../../images/03_end_to_end_reranker_time_ndcg.pdf)
