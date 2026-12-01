# Original PSPP fusion on original benchmark labels

The original labels give 11,448 positives among 397,659 candidates (171–200 per query). The query type predictor matched the recorded type on 1,357 of 2,000 queries. Results use the 0.6B reranker and report percentage scores ± query-bootstrap standard deviation (1,000 samples, seed 0).

| Scoring rule | Hit@1 | MRR | MAP | R-Precision | nDCG@10 | nDCG@20 | n |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original fusion | 83.60 ± 0.81 | 89.46 ± 0.54 | 65.67 ± 0.62 | 59.71 ± 0.65 | 71.83 ± 0.58 | 75.20 ± 0.54 | 2000 |
| Listwise reranker alone | 83.35 ± 0.83 | 89.33 ± 0.55 | 62.35 ± 0.59 | 56.65 ± 0.63 | 69.11 ± 0.56 | 72.91 ± 0.52 | 2000 |
| Type only | 72.30 ± 1.00 | 73.73 ± 0.96 | 42.34 ± 0.74 | 38.73 ± 0.77 | 48.00 ± 0.77 | 48.84 ± 0.75 | 2000 |
| Shuffled types | 77.15 ± 0.93 | 85.04 ± 0.64 | 56.99 ± 0.63 | 51.53 ± 0.66 | 64.29 ± 0.60 | 67.90 ± 0.56 | 2000 |
| Random types | 60.95 ± 1.13 | 72.24 ± 0.84 | 42.41 ± 0.62 | 37.92 ± 0.63 | 49.74 ± 0.64 | 54.14 ± 0.61 | 2000 |
| Oracle (0.9) | 89.05 ± 0.69 | 93.08 ± 0.46 | 71.40 ± 0.57 | 65.23 ± 0.62 | 76.80 ± 0.52 | 79.94 ± 0.48 | 2000 |
| Oracle (floor) | 89.05 ± 0.69 | 93.09 ± 0.46 | 72.20 ± 0.57 | 65.97 ± 0.63 | 77.34 ± 0.52 | 80.51 ± 0.48 | 2000 |

The original fusion adds 0.7 × log(type probability) to the ranking score, with a probability floor of 10⁻⁸. Shuffling permutes the source types within each query. Random assignment samples from the overall type frequencies. The oracle controls assign the recorded query type probability 0.9 or use the floor for other types. These choices penalize other types by 2.87 and 12.89 points, respectively. Evidence from another type can still support the query.

The type-only score has an average of 3.7 distinct values per query. For 1,987 queries, the highest score is tied. The 5th, 50th and 95th percentiles of the observed fusion bonus were −3.48, −0.56 and −0.03.

Scores are sorted in descending order with ties resolved by evidence ID. Shuffled and random assignments are fixed before the bootstrap. [Revised listwise reranker on same-type pools](training_comparisons.md#same-type-candidate-pools)
