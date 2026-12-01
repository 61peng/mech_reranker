# Index of responses

[Associate Editor](#associate-editor) · [Reviewer 1](#reviewer-1) · [Reviewer 2](#reviewer-2) · [Reviewer 3](#reviewer-3) · [Reviewer 4](#reviewer-4)

## Associate Editor

| Comment | Question | Results or manuscript location |
|:---|:---|:---|
| 1 | Could PSPP type agreement explain the ranking gains? | [Full, same-negative and strict pools][types] · [Matched positive–negative pairs][pairs] · [Fusion controls][fusion] |
| 2 | Do experts prefer the lists to those of strong baselines? | [Blinded preferences][pref] · [Absolute list ratings][abs] · [Item ratings and agreement][item] |
| 3 | How were paper overlap and false negatives addressed? | [Revised split][split] · [Expert audit][audit] · [Easy and hard negatives][hard] |
| 4 | What does the benchmark add to the earlier corpus? | Manuscript §§2.1–2.2 and §5 cover the task and prior work. [New relevance judgments][audit] |
| 5 | How uncertain are the gains, and were the old fusion scores correct? | [Main confidence intervals][ci] · [Paired stage differences][delta] · [Original BHS recalculation][bhs] |
| 6 | How well does retrieval work over the full corpus? | [Candidate recall][recall] · [End-to-end ranking][e2e] · [Candidate budget][budget] · [Latency][time] |
| 7 | What is trained at each stage? | [Sequential and joint training][joint] · [Stage 2 sampling ablation][sampling] |
| 8 | Which scoring protocols, held-out tests and failure analyses were added? | [Jina scoring implementation][jina] · [Held-out evaluations][ood] · [Case studies][cases] |

## Reviewer 1

| Comment | Topic | Results or manuscript location |
|:---|:---|:---|
| Major 1 | Cross-split overlap | [Original split][oldsplit] · [Paper-separated split][split] |
| Major 2 | PSPP shortcuts | [Type-only, shuffled, random and oracle scores][fusion] · [Same-type candidate pools][types] |
| Major 3 | False negatives | [Similarity audit and expert adjudication][audit] |
| Major 4 | Full-corpus performance | [Candidate recall][recall] · [End-to-end ranking][e2e] · [Pool sizes 20–200][budget] |
| Major 5 | Training objectives | [Joint versus sequential training][joint] |
| Major 6 | Generalization | [Three journal, two subfield and one temporal holdout][ood] |
| Major 7 | Human evaluation | [Blinded pairwise preferences][pref] · [Weighted Cohen’s κ][item] |
| Major 8 | Recent materials systems and reranking baselines | Manuscript §5 covers related work. [Baseline results][main] |
| Minor 1 | Benchmark statistics | [Counts by journal, link type and material subfield][stats] · [Token-length distribution][length] |
| Minor 2 | Candidate retrieval implementation | Manuscript §4.1.2 gives index settings. [Search and aggregation times][time] |
| Minor 3 | Prompts and inference settings | [Ranking prompt][prompt] · [Reranker inference][infer] · [Training configurations][train] |
| Minor 4 | Separability on the hard split | [Seven pretrained rerankers under both settings][hard] |
| Minor 5 | Confidence intervals | [Main table with 95% intervals][main] · [Complete bootstrap results][ci] |
| Minor 6 | Failure case | [TiC lattice contraction and tracheal graft examples][cases] |
| Minor 7 | Position within retrieval research | Manuscript §§5.1–5.2 discuss causal, explanatory and scientific evidence retrieval. |

## Reviewer 2

| Comment | Topic | Results or manuscript location |
|:---|:---|:---|
| 1 | Earlier corpus and materials question answering | Manuscript §2.2.1 and §5.3 distinguish the earlier resource and the retrieval task. [Revised judgments][audit] |
| 2 | Contribution of mechanism-aware ranking | [Matched-pair accuracy][pairs] · [Sampling ablation][sampling] · [Joint training][joint] |
| 3 | Target exclusion, overlap and PSPP controls | [Target-excluded retrieval][exclude] · [Training overlap][split] · [Same-type pools][types] |
| 4 | Statistical uncertainty and comparative human evaluation | [Confidence intervals][ci] · [Paired stage differences][delta] · [Expert preferences][pref] |

## Reviewer 3

| Comment | Topic | Results or manuscript location |
|:---|:---|:---|
| 1 | Positioning within causal retrieval | Manuscript §§2.1 and 5.1 specify the two given endpoints and the evidence sought. |
| 2 | Validity of mechanistic relevance judgments | [Negative-label audit][audit] · [Easy/hard comparison][hard] · [Same-type pairs][pairs] · [Holdouts][ood] |
| 3 | Candidate recall and end-to-end performance | [Full-corpus recall][recall] · [Final ranking][e2e] |
| 4 | Semantic matching in relation retrieval | Manuscript §3.2 defines relation-based retrieval. [Relation versus direct evidence search][recall] |
| 5 | PSPP shortcut | [Original-label controls][oldfusion] · [Revised-label controls][fusion] · [Strict type matching][types] |
| 6 | Sequential and joint training | [Model objectives, results and training time][joint] |
| 7 | Explanatory strength within positive evidence | [Mechanism scores in four rank windows][window] · [Limits illustrated by the failure case][cases] |
| 8 | Gated residual head | Manuscript §§3.3–3.4 describe the revised reranker. [Original fusion control][fusion] · [Inference implementation][infer] |
| 9 | BHS for weight selection | [Original fusion analysis][bhs] · [Revised sampling comparison][sampling] |
| 10 | Complete pipeline latency | [Construction, retrieval, aggregation and reranking times][time] |
| 11 | Human comparison and item-level relevance | [Preferences][pref] · [Individual item scores and agreement][item] |

## Reviewer 4

| Comment | Topic | Results or manuscript location |
|:---|:---|:---|
| 1 | Jina Reranker v3 score | [Native scoring implementation][jina] · [Baseline comparison][main] |
| 2 | Direct human comparison | [Blinded judgments against three baselines][pref] |
| 3 | BHS arithmetic and fusion curves | [Recalculated values for the original figure][bhs] |
| Additional | Citation marker in the case study | Manuscript Table 7 contains the revised evidence summaries. [Examples from the table][cases] |

[types]: 02_reranking/training_comparisons.md#same-type-candidate-pools
[pairs]: 02_reranking/semantic_misrank_correction.md
[fusion]: 02_reranking/pspp_shortcut_summary.md
[oldfusion]: 02_reranking/pspp_shortcut_old_labels_summary.md
[pref]: 05_expert_evaluation/pairwise_winrate.md
[abs]: 05_expert_evaluation/absolute_scores.md
[item]: 05_expert_evaluation/item_gold_validation.md
[split]: 01_benchmark/leakage_revision_listwise_summary.md
[oldsplit]: 01_benchmark/leakage_summary.md
[audit]: 01_benchmark/label_validation.md
[hard]: 01_benchmark/easy_hard_rerank.md
[ci]: 06_main_results/ranking_metrics_with_ci.csv
[delta]: 06_main_results/paired_differences_with_ci.csv
[bhs]: 06_main_results/original_fusion.md
[recall]: 03_end_to_end/stage1_recall.md
[e2e]: 03_end_to_end/end_to_end_summary.md
[budget]: 03_end_to_end/candidate_pool_size_curve.md
[time]: 03_end_to_end/stage1_latency.md
[joint]: 02_reranking/training_comparisons.md#joint-training-comparison
[sampling]: 02_reranking/ablation_metrics_with_ci.md
[jina]: ../../pipeline/rerank/run_jina_reranker.py
[ood]: 04_generalization/ood_leave_one_out.md
[cases]: 05_expert_evaluation/case_studies.md
[main]: 06_main_results/ranking_metrics_with_ci.md
[stats]: 01_benchmark/dataset_stats_combined_summary.md
[length]: 01_benchmark/evidence_length_table.md
[prompt]: ../../utils/build_prompt.py
[infer]: ../../pipeline/rerank/run_qwen3_lora.py
[train]: ../../pipeline/README.md
[exclude]: 03_end_to_end/exclude_self.md
[window]: 05_expert_evaluation/pos_mech_by_rank_window.md
