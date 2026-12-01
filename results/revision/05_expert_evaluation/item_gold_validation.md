# Item-level scores vs gold (overlap queries)

Figure: [`../../images/05_expert_evaluation_item_gold_validation_mech.pdf`](../../images/05_expert_evaluation_item_gold_validation_mech.pdf).

Overlap only: 40 queries × 4 systems × Top-20 = 3200 evidences; y = mean of expert_1 / expert_2.  
Companion stats: `valid_check/summary_all/item_gold_validation_mech_stats.json`.  
Raw JSON: `valid_check/results_item/`. Full dump: `valid_check/summary_all/summary.json` → `item`.

| System | n | n gold+ | mean rel | mean mech | rel\|gold+ | rel\|gold− | mech\|gold+ | mech\|gold− |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MECH-Ranker | 800 | 639 | 1.3606 | 1.0181 | 1.4867 | 0.8602 | 1.1487 | 0.5000 |
| Qwen3-Reranker+LFT | 800 | 601 | 1.2781 | 0.9769 | 1.4884 | 0.6432 | 1.1656 | 0.4070 |
| Contextual AI Reranker | 800 | 495 | 1.1681 | 0.7869 | 1.4929 | 0.6410 | 1.1040 | 0.2721 |
| BM25 | 800 | 341 | 0.9156 | 0.5844 | 1.5337 | 0.4564 | 1.1290 | 0.1797 |

## Consistency (item level only)

Expert–expert (Mech overlap items): n=800, exact=0.705, QW-κ=0.635.

Expert vs gold (binary κ; full item pool, n_scores=4800/system):

| System | binary κ vs gold | QW-κ vs gold | P | R |
|---|---:|---:|---:|---:|
| Mech-Ranker | 0.3716 | 0.5143 | 0.8714 | 0.5054 |
| BM25 | 0.5680 | 0.6630 | 0.8512 | 0.5760 |
| Contextual | 0.4631 | 0.5887 | 0.8316 | 0.5511 |
| Qwen3+LFT | 0.4226 | 0.5605 | 0.8864 | 0.5235 |

Mech vs gold by expert: expert_1 κ=0.3918 (n=2400); expert_2 κ=0.3513 (n=2400).
