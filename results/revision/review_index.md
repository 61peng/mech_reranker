# Review index

| # | Section | Status | Key artifacts |
|---|---|---|---|
| 01 | Benchmark / data stats | partial | [`leakage_summary.md`](01_benchmark/leakage_summary.md), [`leakage_revision_listwise_summary.md`](01_benchmark/leakage_revision_listwise_summary.md), [`cross_journal_split.md`](01_benchmark/cross_journal_split.md), [`dataset_stats_combined_summary.md`](01_benchmark/dataset_stats_combined_summary.md), [`easy_hard_rerank.md`](01_benchmark/easy_hard_rerank.md); figs `01_benchmark_*` in [`../images/`](../images/) |
| 02 | Reranking / ablations | partial | [`ablation_metrics_with_ci.md`](02_reranking/ablation_metrics_with_ci.md), [`pspp_shortcut_summary.md`](02_reranking/pspp_shortcut_summary.md), [`same_pspp_bootstrap_metrics.csv`](02_reranking/same_pspp_bootstrap_metrics.csv), [`semantic_misrank_correction.md`](02_reranking/semantic_misrank_correction.md); figs `02_reranking_ablation_bars`, `02_reranking_semantic_misrank_pairwise_accuracy_bars` |
| 03 | End-to-end | partial | [`candidate_pool_size_curve.md`](03_end_to_end/candidate_pool_size_curve.md), [`reranker_time_ndcg.md`](03_end_to_end/reranker_time_ndcg.md), [`stage1_recall.md`](03_end_to_end/stage1_recall.md), [`end_to_end_summary.md`](03_end_to_end/end_to_end_summary.md), [`stage1_latency.md`](03_end_to_end/stage1_latency.md), [`exclude_self.md`](03_end_to_end/exclude_self.md); figs `03_end_to_end_candidate_pool_size`, `03_end_to_end_reranker_time_ndcg` |
| 04 | Generalization | partial | [`subfield_performance.md`](04_generalization/subfield_performance.md), [`ood_leave_one_out.md`](04_generalization/ood_leave_one_out.md); figs `04_generalization_subfield_performance`, `04_generalization_ood_leave_one_out_id_ood_ndcg20` |
| 05 | Expert evaluation | ready | [`absolute_scores.md`](05_expert_evaluation/absolute_scores.md), [`pairwise_winrate.md`](05_expert_evaluation/pairwise_winrate.md), [`item_gold_validation.md`](05_expert_evaluation/item_gold_validation.md), [`pos_mech_by_rank_window.md`](05_expert_evaluation/pos_mech_by_rank_window.md); figs `05_expert_evaluation_*` (raw under `valid_check/`) |
| 06 | Main results | ready | [`ranking_metrics_with_ci.md`](06_main_results/ranking_metrics_with_ci.md), [`ranking_metrics_with_ci.csv`](06_main_results/ranking_metrics_with_ci.csv), [`paired_differences_with_ci.csv`](06_main_results/paired_differences_with_ci.csv) |

Figures: [`../images/`](../images/) (shared; naming `NN_section_slug.pdf`).

Directory contract: [`README.md`](README.md) · parent: [`../README.md`](../README.md)
