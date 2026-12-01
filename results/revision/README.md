# Revision results package

Entry point for reviewers. Each numbered folder answers one paper claim with **result files only** (CSV / MD). Figures are under [`../images/`](../images/).

## Start here

- Main ranking table: [`06_main_results/ranking_metrics_with_ci.md`](06_main_results/ranking_metrics_with_ci.md)
- Same numbers (machine-readable, full CI columns): [`06_main_results/ranking_metrics_with_ci.csv`](06_main_results/ranking_metrics_with_ci.csv)
- Paired Δ CI (stage1 → hardneg): [`06_main_results/paired_differences_with_ci.csv`](06_main_results/paired_differences_with_ci.csv)

Section index: [`review_index.md`](review_index.md)

## Section contract

| Directory | Claim | Allowed contents |
|---|---|---|
| `01_benchmark/` | Dataset / leakage / stats | `leakage_summary.md` / `.json`, `leakage_revision_listwise_summary.md`, `cross_journal_split.md`, `easy_hard_rerank.md` (+ figs under `results/images/01_benchmark_*`) |
| `02_reranking/` | Ablations / mechanism controls | `ablation_metrics_with_ci.md`, `pspp_shortcut_summary.md`, `pspp_shortcut_controls.tex`, `same_pspp_bootstrap_metrics.csv`, `pspp_same_type_controls.tex`, `semantic_misrank_correction.md` (+ figs `02_reranking_ablation_bars`, `02_reranking_semantic_misrank_pairwise_accuracy_bars`) |
| `03_end_to_end/` | End-to-end retrieval | `candidate_pool_size_curve.md`, `reranker_time_ndcg.md`, `stage1_recall.md`, `end_to_end_summary.md`, `stage1_latency.md`, `exclude_self.md` (+ figs `03_end_to_end_candidate_pool_size`, `03_end_to_end_reranker_time_ndcg`) |
| `04_generalization/` | OOD / domain / temporal | `subfield_performance.md`, `ood_leave_one_out.md` (+ figs `04_generalization_subfield_performance`, `04_generalization_ood_leave_one_out_id_ood_ndcg20`) |
| `05_expert_evaluation/` | Human evaluation | `absolute_scores.md`, `pairwise_winrate.md`, `item_gold_validation.md`, `pos_mech_by_rank_window.md` (+ figs `05_expert_evaluation_*`; raw JSON under `valid_check/`) |
| `06_main_results/` | Overall Table-3 ranking | `ranking_metrics_with_ci.{csv,md}`, `paired_differences_with_ci.csv` |

### Per-section rules

- Put **results**, not docs about process.
- If a path to raw predictions is needed, put it as a column in the CSV or one short line in the MD table note—not a separate manifest file.
- Do not copy `data/pipeline_output/rerank/revision/**/*.jsonl` into these folders.
- Do not store plot scripts here; keep them under `pipeline/` or `images/*/plot_*.py` until migrated.

## Upstream (how numbers are made)

| Kind | Location |
|---|---|
| Predictions | `data/pipeline_output/rerank/revision/{baseline,ablation,ours}/` |
| Per-system bootstrap | `pipeline/eval/eval/eval_rerank_bootstrap.py` → `data/analysis/rerank_eval/` |
| Paired Δ bootstrap | `pipeline/eval/eval/eval_06_main_results_paired_bootstrap.py` → `data/analysis/06_main_results_paired_bootstrap/` |
| Export into `06_main_results/` | `pipeline/eval/eval/export_06_main_results_tables.py` |
| Analyze / plot / eval scripts | `pipeline/eval/{analyze,plot,eval}/` |

```bash
python -u pipeline/eval/eval/export_06_main_results_tables.py
```
