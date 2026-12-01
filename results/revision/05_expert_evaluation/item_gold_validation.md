# Item-level judgments and expert agreement

Forty queries were independently assessed by two experts. Each system contributed 800 ranked items (20 per query). Experts scored relevance and mechanism support on separate 0–2 scales with benchmark labels hidden. Each item contributes the mean of its two ratings. The last four columns condition that mean on the benchmark label (+ or −).

| System | n | Benchmark positives | Mean relevance | Mean support | Relevance (+) | Relevance (−) | Support (+) | Support (−) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mech-Ranker | 800 | 639 | 1.3606 | 1.0181 | 1.4867 | 0.8602 | 1.1487 | 0.5000 |
| Qwen3-Reranker + LFT | 800 | 601 | 1.2781 | 0.9769 | 1.4884 | 0.6432 | 1.1656 | 0.4070 |
| Contextual AI Reranker | 800 | 495 | 1.1681 | 0.7869 | 1.4929 | 0.6410 | 1.1040 | 0.2721 |
| BM25 | 800 | 341 | 0.9156 | 0.5844 | 1.5337 | 0.4564 | 1.1290 | 0.1797 |

## Inter-expert agreement

| Mech-Ranker item rating | Paired items | Exact agreement | Quadratic-weighted Cohen’s κ |
|:---|---:|---:|---:|
| Relevance | 800 | 70.5% | 0.635 |
| Mechanism support | 800 | 65.5% | 0.709 |

![Mean item ratings by rank and benchmark label](../../images/05_expert_evaluation_item_gold_validation_mech.png)

[Figure (PDF)](../../images/05_expert_evaluation_item_gold_validation_mech.pdf)

<details>
<summary>Agreement with binary benchmark labels across all 4,800 judgments per system</summary>

| System | binary κ vs gold | QW-κ vs gold | P | R |
|---|---:|---:|---:|---:|
| Mech-Ranker | 0.3716 | 0.5143 | 0.8714 | 0.5054 |
| BM25 | 0.5680 | 0.6630 | 0.8512 | 0.5760 |
| Contextual | 0.4631 | 0.5887 | 0.8316 | 0.5511 |
| Qwen3+LFT | 0.4226 | 0.5605 | 0.8864 | 0.5235 |

For Mech-Ranker, binary κ against benchmark labels was 0.3918 for Expert 1 and 0.3513 for Expert 2 (2,400 judgments per expert role).

</details>
