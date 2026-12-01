# Ranking across material subfields

All rows evaluate the same trained models on different subsets of the standard test split. Subfield labels can overlap. For models trained with an entire subfield withheld, see the [holdout experiments](ood_leave_one_out.md).

| Subfield | n queries | 0.6B nDCG@20 | 4B nDCG@20 | 8B nDCG@20 |
|---|---:|---:|---:|---:|
| Composite Material | 861 | 71.75 | 78.19 | 78.62 |
| Polymer | 537 | 71.74 | 78.22 | 78.97 |
| Nanomaterial | 1039 | 71.72 | 77.62 | 78.71 |
| Coatings and Thin Films | 706 | 71.41 | 77.44 | 78.13 |
| Ceramic | 780 | 71.38 | 77.37 | 78.57 |
| Metals and Alloys | 788 | 71.43 | 76.76 | 77.90 |
| Biomaterial | 331 | 72.18 | 78.42 | 79.74 |

![nDCG@20 by material subfield on the standard split](../../images/04_generalization_subfield_performance.png)

[Figure (PDF)](../../images/04_generalization_subfield_performance.pdf)
