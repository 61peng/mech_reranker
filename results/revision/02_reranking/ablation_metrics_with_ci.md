# Effect of Stage 2 negative sampling

Each configuration continues training the size-matched Stage 1 adapter under the same listwise objective. Mech-Ranker targets equal numbers of same-link hard negatives and random negatives drawn from the remainder. *w/o Random* uses only same-link hard negatives. *w/o Link-aware* samples all negatives at random. *w/o Hard* samples same-link negatives without a score threshold. Cells report percentages ± bootstrap standard deviation [95% interval] on the full hard pool (1,000 query resamples).

| Size | Method | R-Precision | nDCG@20 |
|---|---|---:|---:|
| 0.6B | Mech-Ranker | 56.97 ± 0.43 [56.20, 57.82] | 71.85 ± 0.39 [71.13, 72.61] |
| 0.6B | w/o Random | 56.59 ± 0.43 [55.76, 57.43] | 71.61 ± 0.39 [70.87, 72.36] |
| 0.6B | w/o Link-aware | 55.87 ± 0.43 [55.07, 56.75] | 70.90 ± 0.40 [70.14, 71.71] |
| 0.6B | w/o Hard | 56.65 ± 0.43 [55.83, 57.48] | 71.56 ± 0.39 [70.84, 72.33] |
| 4B | Mech-Ranker | 62.55 ± 0.41 [61.77, 63.36] | 77.63 ± 0.35 [76.97, 78.33] |
| 4B | w/o Random | 62.32 ± 0.41 [61.53, 63.18] | 77.44 ± 0.35 [76.77, 78.16] |
| 4B | w/o Link-aware | 61.34 ± 0.41 [60.60, 62.17] | 76.91 ± 0.36 [76.26, 77.59] |
| 4B | w/o Hard | 62.33 ± 0.41 [61.57, 63.13] | 77.45 ± 0.35 [76.80, 78.13] |
| 8B | Mech-Ranker | 63.35 ± 0.41 [62.59, 64.16] | 78.67 ± 0.33 [78.04, 79.30] |
| 8B | w/o Random | 63.02 ± 0.42 [62.24, 63.84] | 78.48 ± 0.34 [77.84, 79.13] |
| 8B | w/o Link-aware | 62.76 ± 0.41 [62.02, 63.61] | 78.26 ± 0.34 [77.63, 78.91] |
| 8B | w/o Hard | 63.15 ± 0.42 [62.33, 64.02] | 78.50 ± 0.34 [77.86, 79.12] |

![R-Precision and nDCG@20 across four negative sampling strategies](../../images/02_reranking_ablation_bars.png)

[Figure (PDF)](../../images/02_reranking_ablation_bars.pdf)
