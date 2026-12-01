# Generalization to held-out journals, subfields and time periods

Each row describes a separate training split. After excluding the indicated group, the same checkpoint ranks test queries inside the group (out of distribution, OOD) and outside it (in distribution, ID). For subfield holdouts, every training query carrying the held-out label is excluded.

**Stage 2 nDCG@20 (%).** Cells report ID / OOD at the precision shown in the figure. The full training split contains 8,000 queries.

| Held-out group | Training queries retained | 0.6B | 4B | 8B |
|:---|---:|---:|---:|---:|
| Acta Materialia | 7,093 | 71.6 / 71.0 | 77.7 / 76.7 | 78.8 / 77.6 |
| Nano Letters | 7,506 | 71.5 / 73.6 | 77.5 / 78.6 | 78.6 / 79.3 |
| Advanced Energy Materials | 7,531 | 71.4 / 72.0 | 77.6 / 78.7 | 78.7 / 79.7 |
| Nanomaterials | 3,957 | 70.6 / 70.2 | 76.5 / 76.7 | 77.7 / 77.5 |
| Coatings and thin films | 5,174 | 71.5 / 70.5 | 77.1 / 76.6 | 78.5 / 77.4 |
| 2024–2025 | 7,722 | 71.6 / 72.1 | 77.7 / 75.7 | 78.9 / 77.7 |

![ID and OOD nDCG@20 for both training stages across six holdouts](../../images/04_generalization_ood_leave_one_out_id_ood_ndcg20.png)

[Vector figure](../../images/04_generalization_ood_leave_one_out_id_ood_ndcg20.pdf) · [Evaluation code](../../../pipeline/eval/eval/eval_04_generalization_ood_leave_one_out.py)
