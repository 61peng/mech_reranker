# End-to-end ranking over the evidence corpus

The reference set includes all annotated positives for each target relation across the evaluated retrieval routes. With the same 8B reranker and up to 200 evidence items, retrieval through related causal relations (RER) improves candidate recall and final ranking relative to direct evidence retrieval (DER).

| Retrieval route | Retriever | Candidate recall@200 | End-to-end R-Precision | End-to-end nDCG@20 |
|:---|:---|---:|---:|---:|
| DER | BM25 | 38.62 | 30.29 | 41.61 |
| RER | BM25 | 70.45 | 47.01 | 62.00 |
| DER | Qwen3-Embedding-8B | 56.88 | 35.15 | 46.61 |
| RER | Qwen3-Embedding-8B | 98.86 | 62.88 | 78.28 |

## Results by reranker size

The original prediction-level export below includes coverage over the scored query records. Candidate recall@200 above is calculated directly on the ordered retrieval output by the [candidate-recall evaluation](../../../pipeline/eval/eval/eval_03_end_to_end_stage1_candidate_recall.py). All columns report percentages.

| Model | Prediction-pool coverage | R@20 | MRR | MAP | R-Prec. | nDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B | 98.98 | 61.02 | 95.64 | 62.11 | 56.60 | 71.49 |
| 4B | 98.98 | 66.66 | 97.27 | 68.85 | 62.12 | 77.25 |
| 8B | 98.98 | 67.91 | 97.38 | 70.01 | 62.88 | 78.28 |

[Recall at four budgets](stage1_recall.md) · [Target-exclusion control](exclude_self.md) · [Component latencies](stage1_latency.md)
