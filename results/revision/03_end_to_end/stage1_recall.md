# Stage-1 candidate recall (DER / RER)

Macro-averaged Recall@K (%). Gold = union of `label=True` evidences.

Full table: `data/analysis/03_end_to_end_stage1_recall/stage1_recall.csv`.

| Family | Model | R@50 | R@100 | R@150 | R@200 |
|---|---|---:|---:|---:|---:|
| DER | BM25 | 30.43 | 34.54 | 37.00 | 38.62 |
| DER | Qwen3-Embedding-8B | 42.32 | 49.86 | 54.08 | 56.88 |
| RER | BM25 | 61.94 | 66.25 | 68.57 | 70.45 |
| RER | Qwen3-Embedding-8B | 69.20 | 81.69 | 90.74 | 98.86 |

