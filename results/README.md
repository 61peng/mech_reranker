# `results/` — reviewer-facing artifacts

This tree is the **read-only presentation layer** for paper revision.
It holds small tables, short markdown summaries, and figures.
It does **not** hold prediction dumps, checkpoints, or eval source code.

## Layout

```text
results/
├── README.md                 # this file (directory contract)
├── images/                   # all figures for the revision package
└── revision/                 # per-claim sections shown to reviewers
    ├── README.md
    ├── review_index.md
    ├── 01_benchmark/
    ├── 02_reranking/
    ├── 03_end_to_end/
    ├── 04_generalization/
    ├── 05_expert_evaluation/
    └── 06_main_results/
```

## What belongs where

| Path | Put here | Do not put here |
|---|---|---|
| `results/revision/<NN>_*/` | Result tables (`.csv`) and result notes (`.md`) that answer one review claim | Raw `*.jsonl` predictions, bootstrap `.npz`, training logs, eval scripts |
| `results/images/` | Figures (`.pdf` / `.png`) referenced by any section | Plotting scripts, data used to draw the figure |
| `pipeline/` | Code that produces the numbers | Curated reviewer tables |
| `data/` | Large predictions / datasets | Reviewer-facing summaries |
| `data/analysis/` | Intermediate analysis tables (`NN_section_slug/`) | Final figures or tiny reviewer summaries |

## Rules

1. **One claim per section directory** under `results/revision/`.
2. **Results only** inside each section: `.csv` / `.md`. No nested `SOURCE.md`, manifests, or scoring essays unless the file *is* the result.
3. **Figures live in `results/images/`**, not inside section folders. Sections may link to `../../images/<name>.pdf`.
4. **No duplication of large artifacts.** Point to `data/...` paths in markdown if reviewers need the raw file.
5. **Prefer regenerable tables.** Export scripts stay under `pipeline/eval/`; their outputs are copied/written into `results/`.

## Naming (required everywhere)

One stem family across code / data / figures:

```text
<NN>_<section>_<slug>
```

| Kind | Path pattern |
|---|---|
| Figure | `results/images/<NN>_<section>_<slug>.{pdf,png}` |
| Plot script | `pipeline/eval/plot/plot_<NN>_<section>_<slug>.py` |
| Analyze script | `pipeline/eval/analyze/analyze_<NN>_<section>_<slug>.py` |
| Eval script | `pipeline/eval/eval/eval_*.py` (metrics) |
| Analysis data | `data/analysis/<NN>_<section>_<slug>/` |
| Reviewer summary | `results/revision/<NN>_<section>/` |

Examples already in tree:

```text
01_benchmark_leakage_nn_similarity_density
01_benchmark_leakage_revision_listwise_query_nn_density
01_benchmark_cross_journal_journal_split_ndcg
01_benchmark_reviewer3_similarity_scatter
01_benchmark_easy_hard_rerank
02_reranking_ablation_bars
02_reranking_semantic_misrank_pairwise_accuracy_bars
03_end_to_end_candidate_pool_size
03_end_to_end_reranker_time_ndcg
04_generalization_subfield_performance
04_generalization_ood_leave_one_out_id_ood_ndcg20
05_expert_evaluation_absolute_score_heatmap
05_expert_evaluation_pairwise_winrate_bars
05_expert_evaluation_absolute_and_pairwise
05_expert_evaluation_item_gold_validation_mech
05_expert_evaluation_pos_mech_by_rank_window
```

## Related layers (repo root)

| Layer | Role |
|---|---|
| `pipeline/` + `utils/` | Executable code |
| `data/` + `model/` | Large artifacts / weights (git-ignored) |
| `results/` | What reviewers open first |
