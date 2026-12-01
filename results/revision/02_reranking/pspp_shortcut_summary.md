# Original PSPP fusion on revised benchmark labels

The revised labels give 33,884 positives among 400,000 candidates (200 per query). The query type predictor matched the recorded type on 1,379 of 2,000 queries. Results use the 0.6B reranker and report percentage scores ± query-bootstrap standard deviation (1,000 samples, seed 0).

| Scoring rule | Hit@1 | MRR | MAP | R-Precision | nDCG@10 | nDCG@20 | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original fusion | 91.65 ± 0.64 | 94.85 ± 0.41 | 58.77 ± 0.43 | 53.33 ± 0.41 | 71.36 ± 0.46 | 68.71 ± 0.41 | 2000 |
| Listwise reranker alone | 91.70 ± 0.64 | 94.87 ± 0.41 | 61.76 ± 0.43 | 55.89 ± 0.42 | 73.03 ± 0.45 | 70.94 ± 0.40 | 2000 |
| Type only | 75.55 ± 0.98 | 78.24 ± 0.89 | 25.68 ± 0.36 | 21.67 ± 0.39 | 36.48 ± 0.49 | 33.13 ± 0.45 | 2000 |
| Shuffled types | 89.45 ± 0.70 | 93.55 ± 0.44 | 57.86 ± 0.44 | 52.62 ± 0.43 | 70.12 ± 0.47 | 67.76 ± 0.41 | 2000 |
| Random types | 80.45 ± 0.86 | 86.89 ± 0.60 | 45.62 ± 0.44 | 41.84 ± 0.42 | 59.13 ± 0.53 | 56.49 ± 0.47 | 2000 |
| Oracle (0.9) | 93.60 ± 0.56 | 96.01 ± 0.37 | 58.77 ± 0.43 | 53.11 ± 0.42 | 71.73 ± 0.45 | 68.72 ± 0.40 | 2000 |
| Oracle (floor) | 93.55 ± 0.56 | 95.94 ± 0.37 | 52.75 ± 0.44 | 48.16 ± 0.44 | 68.33 ± 0.46 | 64.00 ± 0.43 | 2000 |

The original fusion adds 0.7 × log(type probability) to the ranking score, with a probability floor of 10⁻⁸. Shuffling permutes the source types within each query. Random assignment samples from the overall type frequencies. The oracle controls assign the recorded query type probability 0.9 or use the floor for other types. These choices penalize other types by 2.87 and 12.89 points, respectively. Evidence from another type can still support the query.

The type-only score has an average of 3.4 distinct values per query. For 1,991 queries, the highest score is tied. The 5th, 50th and 95th percentiles of the observed fusion bonus were −3.11, −0.46 and −0.03.

Scores are sorted in descending order with ties resolved by evidence ID. Shuffled and random assignments are fixed before the bootstrap. [Revised listwise reranker on same-type pools](training_comparisons.md#same-type-candidate-pools)
