# OOD leave-one-out generalization (ID vs OOD)

Leave-one-out train subsets by journal / material / year; evaluate ID vs OOD on
the revision test set for Stage1 and Stage2 Mech-Ranker.

Figure: [`../../images/04_generalization_ood_leave_one_out_id_ood_ndcg20.pdf`](../../images/04_generalization_ood_leave_one_out_id_ood_ndcg20.pdf).

Per-model tables: `data/analysis/04_generalization_ood_leave_one_out/eval_{0.6B,4B,8B}/summary.md`.

Split sizes: `data/analysis/04_generalization_ood_leave_one_out/distributions/`.

Training data: `data/pipeline_output/training/revision/ood_leave_one_out/`.
