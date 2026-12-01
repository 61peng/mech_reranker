# Recalculation of the original fusion scores

The original submission used the balanced harmonic score (BHS) to compare fusion weights. The table reproduces the marked settings in the original figure. The revised method ranks by the Stage 2 reranker score directly.

| Size | Fusion weight | Recall@20 | MAP | MRR | R-Precision | nDCG@20 | Recalculated BHS |
|:---|---:|---:|---:|---:|---:|---:|---:|
| 0.6B | 0.6 | 79.01 | 65.65 | 89.81 | 59.70 | 75.26 | 0.724003 |
| 4B | 0.4 | 84.10 | 71.36 | 92.23 | 64.95 | 80.27 | 0.774004 |
| 8B | 0.4 | 85.49 | 73.46 | 93.11 | 67.10 | 81.90 | 0.791584 |

BHS is the harmonic mean of the five unrounded metric proportions. The metric columns above are percentages. The original figure used separate vertical scales and interchanged the PWA and LSA legend labels. The revision withdraws the claimed ordering and the common fusion weight.

[Revised ranking results](ranking_metrics_with_ci.md)
