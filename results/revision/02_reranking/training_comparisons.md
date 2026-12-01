# Listwise training and PSPP controls

Stage 1 fits a low-rank adapter to rank supporting evidence above negatives. Stage 2 continues training the same adapter. It uses Stage 1 scores and the query’s processing–structure–properties–performance (PSPP) link type to mine same-link hard negatives.

## Same-type candidate pools

Each cell gives Stage 1 / Stage 2 nDCG@20 (%). The second row retains all positive evidence and restricts the negatives to the query’s type. The strict setting applies that restriction to both positives and negatives.

| Evaluation pool | 0.6B | 4B | 8B |
|:---|---:|---:|---:|
| Full hard pool | 70.94 / 71.85 | 77.01 / 77.63 | 78.16 / 78.67 |
| Same-link negatives | 77.61 / 78.61 | 82.75 / 83.66 | 83.75 / 84.69 |
| Same-link positives and negatives | 76.32 / 77.56 | 81.72 / 82.66 | 82.72 / 83.73 |

[Restricted-pool metrics and intervals (CSV)](same_pspp_bootstrap_metrics.csv) · [Paired stage differences (CSV)](../06_main_results/paired_differences_with_ci.csv) · [Alternative sampling rules](ablation_metrics_with_ci.md)

## Joint training comparison

At 0.6B, a separate comparator updates the same adapter with both a listwise loss and a pointwise binary relevance loss. The comparator receives the evidence’s source link as an input feature. The table reports cumulative training time on one H100.

| Training | Hours | MRR | R-Precision | nDCG@20 |
|:---|---:|---:|---:|---:|
| Stage 1 | 5.34 | 94.87 | 55.89 | 70.94 |
| Joint, initialized at Stage 1 | 53.02 | 93.94 | 55.21 | 70.12 |
| Joint, fresh adapter | 43.90 | **95.76** | 56.47 | 71.68 |
| Stage 1 + Stage 2 | ≈7.87 | 95.64 | **56.97** | **71.85** |

The final row includes an estimated 2.52 hours for the selected Stage 2 epoch. The fresh joint adapter achieved the highest MRR. Sequential listwise training achieved the highest R-Precision and nDCG@20 in this comparison.
