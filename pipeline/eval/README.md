# `pipeline/eval/`

Revision / ranking evaluation code is organized into **three script classes**:

| Dir | Role | Writes |
|---|---|---|
| [`eval/`](eval/) | Metric evaluation (bootstrap, ranking tables, sweeps) | `data/analysis/rerank_eval/`, `results/revision/**` |
| [`analyze/`](analyze/) | Analysis that mainly produces tables / intermediate data | `data/analysis/<NN>_<section>_<slug>/` |
| [`plot/`](plot/) | Figures only | `results/images/<NN>_<section>_<slug>.{pdf,png}` |

Shared bootstrap dumps stay under `data/analysis/rerank_eval/`.

## Naming

```text
eval/eval_*.py
eval/export_*.py
analyze/analyze_<NN>_<section>_<slug>.py
plot/plot_<NN>_<section>_<slug>.py
```

Figure stem must match plot script stem after `plot_`.

## Run examples

```bash
python -u pipeline/eval/eval/eval_rerank_bootstrap.py --input_path ... --type baseline
python -u pipeline/eval/analyze/analyze_01_benchmark_leakage.py
python -u pipeline/eval/plot/plot_01_benchmark_leakage_nn_similarity_density.py
python -u pipeline/eval/analyze/analyze_01_benchmark_easy_hard_rerank.py
python -u pipeline/eval/plot/plot_01_benchmark_easy_hard_rerank.py
python -u pipeline/eval/eval/eval_03_end_to_end_stage1_candidate_recall.py
python -u pipeline/eval/analyze/analyze_03_end_to_end_candidate_pool_size.py
python -u pipeline/eval/plot/plot_03_end_to_end_candidate_pool_size.py
python -u pipeline/eval/analyze/analyze_03_end_to_end_reranker_time_ndcg.py
.venv/bin/python -u pipeline/eval/plot/plot_03_end_to_end_reranker_time_ndcg.py
python -u pipeline/eval/eval/eval_02_reranking_pspp_shortcut.py
python -u pipeline/eval/eval/eval_02_reranking_same_pspp.py --pred data/analysis/02_reranking_pspp_shortcut/test_Qwen3-Reranker-0.6B_query_link_gate_2300.jsonl
python -u pipeline/eval/eval/eval_06_main_results_paired_bootstrap.py
python -u pipeline/eval/eval/export_06_main_results_tables.py
```



