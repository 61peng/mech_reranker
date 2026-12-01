# `pipeline/eval/eval/`

Eval scripts → **metrics / CI tables**.

Typical outputs:

- `data/analysis/rerank_eval/rerank_bootstrap_metrics.csv` — per-system bootstrap (`eval_rerank_bootstrap.py`)
- `data/analysis/rerank_eval/bootstrap/`
- `data/analysis/06_main_results_paired_bootstrap/` — paired Δ CI (`eval_06_main_results_paired_bootstrap.py`)
- curated reviewer tables via `export_06_main_results_tables.py` → `results/revision/06_main_results/`
- PSPP controls: `eval_02_reranking_pspp_shortcut.py` / `eval_02_reranking_same_pspp.py` → `data/analysis/02_reranking_{pspp_shortcut,same_pspp}/`

Shared (unnumbered) helpers: `eval_rerank.py`, `eval_rerank_bootstrap.py`.
