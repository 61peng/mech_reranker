# Absolute list-level scores (0–2)

Figure: [`../../images/05_expert_evaluation_absolute_score_heatmap.pdf`](../../images/05_expert_evaluation_absolute_score_heatmap.pdf)  
(composite with pairwise: [`../../images/05_expert_evaluation_absolute_and_pairwise.pdf`](../../images/05_expert_evaluation_absolute_and_pairwise.pdf)).

Experts: `qwen3.8-27b-fp8` (expert_1), `gemma-4-31B-it` (expert_2); Top-20.  
Raw JSON: `valid_check/results_absolute/`. Full dump: `valid_check/summary_all/summary.json` → `absolute`.

| System | causal | mechanism | specificity | sufficiency | usability | n |
|---|---:|---:|---:|---:|---:|---:|
| Mech-Ranker | 1.9625 | 1.7083 | 1.8750 | 1.7042 | 1.7542 | 240 |
| BM25 | 1.8417 | 1.4167 | 1.6875 | 1.5000 | 1.5375 | 240 |
| Contextual | 1.9250 | 1.5833 | 1.8667 | 1.6708 | 1.6958 | 240 |
| Qwen3+LFT | 1.9333 | 1.6667 | 1.7958 | 1.7167 | 1.7208 | 240 |
