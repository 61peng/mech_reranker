# `results/images/`

All revision figures go here (not inside `results/revision/<section>/`).

## Naming (required)

```text
<NN>_<section>_<slug>.pdf
<NN>_<section>_<slug>.png
```

Plot script:

```text
pipeline/eval/plot/plot_<NN>_<section>_<slug>.py
```

## Current figures

| Stem | Script | Data |
|---|---|---|
| `01_benchmark_leakage_nn_similarity_density` | `pipeline/eval/plot/plot_01_benchmark_leakage_nn_similarity_density.py` | `data/analysis/01_benchmark_leakage/` |
| `01_benchmark_leakage_revision_listwise_query_nn_density` | `pipeline/eval/plot/plot_01_benchmark_leakage_revision_listwise_query_nn_density.py` | `data/analysis/01_benchmark_leakage_revision_listwise/` (+ draft overlay from `01_benchmark_leakage/`) |
| `01_benchmark_cross_journal_journal_split_ndcg` | `pipeline/eval/plot/plot_01_benchmark_cross_journal_journal_split_ndcg.py` | `data/analysis/01_benchmark_cross_journal/` |
| `01_benchmark_reviewer3_similarity_scatter` | `pipeline/eval/plot/plot_01_benchmark_reviewer3_similarity_scatter.py` | `data/analysis/01_benchmark_reviewer3_similarity/` |
| `01_benchmark_dataset_stats_train_test` | `pipeline/eval/plot/plot_01_benchmark_dataset_stats_train_test.py` | `data/analysis/01_benchmark_dataset_stats/` |
| `01_benchmark_easy_hard_rerank` | `pipeline/eval/plot/plot_01_benchmark_easy_hard_rerank.py` | `data/analysis/01_benchmark_easy_hard_rerank/` |
| `02_reranking_ablation_bars` | `pipeline/eval/plot/plot_02_reranking_ablation_bars.py` | `data/analysis/02_reranking_ablation/` |
| `02_reranking_semantic_misrank_pairwise_accuracy_bars` | `pipeline/eval/plot/plot_02_reranking_semantic_misrank_pairwise_accuracy_bars.py` | `data/analysis/02_reranking_semantic_misrank/` |
| `03_end_to_end_candidate_pool_size` | `pipeline/eval/plot/plot_03_end_to_end_candidate_pool_size.py` | `data/analysis/03_end_to_end_candidate_pool_size/` |
| `04_generalization_subfield_performance` | `pipeline/eval/plot/plot_04_generalization_subfield_performance.py` | `data/analysis/04_generalization_subfield_performance/` |
| `04_generalization_ood_leave_one_out_id_ood_ndcg20` | `pipeline/eval/plot/plot_04_generalization_ood_leave_one_out_id_ood_ndcg20.py` | `data/analysis/04_generalization_ood_leave_one_out/` |
| `03_end_to_end_reranker_time_ndcg` | `pipeline/eval/plot/plot_03_end_to_end_reranker_time_ndcg.py` | `data/analysis/03_end_to_end_reranker_time_ndcg/` |
| `05_expert_evaluation_absolute_score_heatmap` | `pipeline/eval/plot/plot_05_expert_evaluation_absolute_score_heatmap.py` | `valid_check/results_absolute/` |
| `05_expert_evaluation_pairwise_winrate_bars` | `pipeline/eval/plot/plot_05_expert_evaluation_pairwise_winrate_bars.py` | `valid_check/results_pairwise/` |
| `05_expert_evaluation_absolute_and_pairwise` | `pipeline/eval/plot/plot_05_expert_evaluation_absolute_and_pairwise.py` | (composites two figs above) |
| `05_expert_evaluation_item_gold_validation_mech` | `pipeline/eval/plot/plot_05_expert_evaluation_item_gold_validation_mech.py` | `valid_check/results_item/` |
| `05_expert_evaluation_pos_mech_by_rank_window` | `pipeline/eval/plot/plot_05_expert_evaluation_pos_mech_by_rank_window.py` | `valid_check/results_item/` + `meta/` |

Do not store plotting scripts or CSV/jsonl inputs here.
