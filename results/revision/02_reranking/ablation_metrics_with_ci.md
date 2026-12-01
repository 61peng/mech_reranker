# Mech-Ranker ablation (hardneg + samelink)

Hard test. Cells are **point ± bootstrap std [95% CI]** (%; \(B{=}1000\)).

Figure: [`../../images/02_reranking_ablation_bars.pdf`](../../images/02_reranking_ablation_bars.pdf).

Full table: `data/analysis/02_reranking_ablation/ablation_metrics_with_ci.csv`.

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
