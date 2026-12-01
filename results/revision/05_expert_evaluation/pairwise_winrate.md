# Blind pairwise preference (Mech vs baselines)

Figure: [`../../images/05_expert_evaluation_pairwise_winrate_bars.pdf`](../../images/05_expert_evaluation_pairwise_winrate_bars.pdf)  
(composite with absolute: [`../../images/05_expert_evaluation_absolute_and_pairwise.pdf`](../../images/05_expert_evaluation_absolute_and_pairwise.pdf)).

Top-20 lists; preferences pooled across two domain experts.  
Raw JSON: `valid_check/results_pairwise/`. Full dump: `valid_check/summary_all/summary.json` → `pairwise`.

| Baseline | n | Mech wins | Baseline wins | Ties | Mech win rate | Win rate excl. tie |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 240 | 227 | 13 | 0 | 0.9458 | 0.9458 |
| Contextual | 240 | 184 | 45 | 11 | 0.7667 | 0.8035 |
| Qwen3+LFT | 240 | 142 | 76 | 22 | 0.5917 | 0.6514 |
