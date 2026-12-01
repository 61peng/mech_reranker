# Mechanism support among benchmark positives by rank

On the 40 double-rated queries, benchmark-positive items retain their original top-20 ranks. An item’s score is the mean of its two expert ratings. A mean of 2 requires **both experts** to award the strongest rating. Each window is evaluated over the positive items it contains.

## Share of positive items rated 2 by both experts

| System | Positive items | 1–5 | 6–10 | 11–15 | 16–20 |
|:---|---:|---:|---:|---:|---:|
| Mech-Ranker | 639 | 38.42% | 32.94% | 24.50% | 23.44% |
| Contextual AI Reranker | 495 | 29.34% | 27.27% | 23.21% | 33.33% |
| BM25 | 341 | 30.00% | 32.94% | 25.00% | 25.86% |

## Mean mechanism support (0–2)

| System | Positive items | 1–5 | 6–10 | 11–15 | 16–20 |
|:---|---:|---:|---:|---:|---:|
| Mech-Ranker | 639 | 1.2737 | 1.1853 | 1.0166 | 1.0703 |
| Contextual AI Reranker | 495 | 1.0689 | 1.0871 | 1.1295 | 1.1667 |
| BM25 | 341 | 1.0923 | 1.2176 | 1.0294 | 1.1983 |

![Mechanism support among positives in four windows of five ranks](../../images/05_expert_evaluation_pos_mech_by_rank_window.png)

[Figure (PDF)](../../images/05_expert_evaluation_pos_mech_by_rank_window.pdf)
