# Gold+ mechanism_support by rank window

Figure: [`../../images/05_expert_evaluation_pos_mech_by_rank_window.pdf`](../../images/05_expert_evaluation_pos_mech_by_rank_window.pdf).

Only gold-positive items on overlap queries (n_queries=40); windows of size 5.  
Bars = mean `mechanism_support`; curve = P(score=2). Systems: Mech / Contextual / BM25 (no LFT).  
Companion: `valid_check/summary_all/pos_mech_by_rank_window_stats.json`.  
Assignments: `valid_check/meta/expert_assignments.csv`.

| System | n gold+ | mean 1–5 | mean 6–10 | mean 11–15 | mean 16–20 | P(=2) 1–5 | P(=2) 6–10 | P(=2) 11–15 | P(=2) 16–20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MECH-Ranker | 639 | 1.2737 | 1.1853 | 1.0166 | 1.0703 | 0.3842 | 0.3294 | 0.2450 | 0.2344 |
| Contextual AI Reranker | 495 | 1.0689 | 1.0871 | 1.1295 | 1.1667 | 0.2934 | 0.2727 | 0.2321 | 0.3333 |
| BM25 | 341 | 1.0923 | 1.2176 | 1.0294 | 1.1983 | 0.3000 | 0.3294 | 0.2500 | 0.2586 |
