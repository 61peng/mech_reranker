# Retrieving Mechanism-Aware Evidence for Causal Relations in Materials Science

**Mech-Ranker** ranks literature evidence for a specified materials-science cause and effect. For example, when increasing chromium content contracts the TiC lattice, a measurement establishes the change in lattice parameter. Evidence about smaller chromium atoms occupying titanium sites helps explain the contraction. **MatMech-EvR** evaluates whether a system can retrieve evidence that supports such an explanation.

[Main results](results/revision/06_main_results/ranking_metrics_with_ci.md) · [Experiments](results/revision/README.md) · [Index by review comment](results/revision/review_index.md) · [Running the reranker](#running-the-reranker)

## Results on MatMech-EvR

On the hard test set, each of 2,000 queries has a fixed pool of 200 candidates. Hard negatives concern related causal relations but were judged to provide insufficient mechanistic support for the target. Scores below are percentages. PFT and LFT denote pointwise and listwise full fine-tuning.

| Reranker | Size | R-Precision | nDCG@20 |
|:---|---:|---:|---:|
| Contextual AI Reranker v2 | 6B | 52.52 | 67.62 |
| Qwen3-Reranker | 8B | 52.42 | 67.24 |
| Qwen3-Reranker + PFT | 8B | 59.39 | 74.56 |
| Qwen3-Reranker + LFT | 8B | 58.99 | 74.26 |
| Mech-Ranker | 0.6B | 56.97 | 71.85 |
| Mech-Ranker | 4B | 62.55 | 77.63 |
| **Mech-Ranker** | **8B** | **63.35** | **78.67** |

In full-corpus retrieval, relation-based retrieval recovers **98.86%** of annotated positives per query at 200 candidates. Counting relevant items missed during retrieval, the 8B system achieves **78.28 nDCG@20**. In a separate blinded comparison, experts preferred its top-20 list to that of Qwen3-Reranker + LFT in **142 of 240 judgments**, with 76 preferences for the baseline and 22 ties. [Candidate recall](results/revision/03_end_to_end/stage1_recall.md) · [End-to-end ranking](results/revision/03_end_to_end/end_to_end_summary.md) · [Expert preferences](results/revision/05_expert_evaluation/pairwise_winrate.md)

## Benchmark and method

MatMech-EvR draws on a corpus of 710,653 causal relations and 4,034,120 associated evidence items. Its 8,000 training queries and 2,000 test queries come from separate source papers. For a target relation, original evidence associations supply initial positives. Experts assess additional candidates found through similar relations and direct evidence retrieval. Labels express whether an item supports the target mechanism. They leave the relative strength of two supporting items unspecified. [Benchmark statistics](results/revision/01_benchmark/dataset_stats_combined_summary.md)

Relation-based evidence retrieval (RER) finds semantically similar causal relations and collects their associated evidence. Mech-Ranker scores each candidate using the target cause, target effect, and evidence text. It uses a frozen Qwen3-Reranker backbone with a low-rank adapter. Initial listwise training supplies scores for mining hard negatives. Continued listwise training samples negatives that share the query’s link type in the processing–structure–properties–performance (PSPP) framework and that the initial reranker scored above a positive item. The sampler mixes these with random negatives drawn from the remaining pool. [Sampling ablation](results/revision/02_reranking/ablation_metrics_with_ci.md)

![Overview of relation-based retrieval, evidence reranking, and benchmark construction](results/images/framework.png)

## Supplementary experiments

### Ranking evidence when the PSPP link type is held constant

Each pair contains one supporting and one non-supporting item of the same PSPP type as the query. The 8B reranker ranks the supporting item first in **93.18%** of comparisons averaged across queries, compared with **85.51%** for the stored retrieval score. The initial listwise stage already reaches 93.05%. [Pair counts, accuracy and ranking metrics](results/revision/02_reranking/semantic_misrank_correction.md)

<img src="results/images/02_reranking_semantic_misrank_pairwise_accuracy_bars.png" width="620" alt="Pairwise accuracy of the retrieval baseline and both training stages at three reranker sizes">

### Expert-rated mechanism support within the top 20

For the 40 independently double-rated queries, benchmark-positive items retain their original ranks. Both experts gave the strongest mechanism-support rating to **38%** of Mech-Ranker’s positives at ranks 1–5 and **23%** at ranks 16–20. The bars show the two experts’ mean score, and the line shows the share of items on which both awarded 2. [Results for all four rank windows](results/revision/05_expert_evaluation/pos_mech_by_rank_window.md)

![Mechanism-support ratings among benchmark positives for Mech-Ranker, Contextual AI Reranker and BM25](results/images/05_expert_evaluation_pos_mech_by_rank_window.png)

## Running the reranker

The repository includes the training and evaluation code, aggregate results, and figures. Running inference requires a local copy of a candidate set, a Qwen3-Reranker backbone, and a matching Stage 2 adapter. The corpus, per-query prediction files, and trained weights are not distributed in this checkout.

From the repository root, create a Python 3.12 environment and install the [core dependencies](requirements.txt). For GPU inference, use a PyTorch build compatible with the available CUDA environment.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
```

The example below takes one JSON object per query. Each record contains `pair_id`, `cause_aspect`, `effect_aspect`, and an `evidences` list. Each evidence item has an `evidence_id` and text in `statement` or `original_context`. Include the binary `label` field for evaluation. Substitute your local paths.

```bash
python pipeline/rerank/run_qwen3_lora.py \
  --model_name /path/to/Qwen3-Reranker-8B \
  --adapter_path /path/to/stage2/adapter \
  --input_path /path/to/test.jsonl \
  --output_dir outputs/reranking
```

The reranker writes one JSONL file with evidence IDs, ranks, scores, and labels. To evaluate it on the supplied candidate pools:

```bash
python pipeline/eval/eval/eval_rerank.py \
  --jsonl_path /path/to/predictions.jsonl --print
```

[Training configurations (ms-swift)](pipeline/README.md) · [Hard-negative mining](pipeline/training/revision/build_listwise_hardneg_data.py) · [Query-level bootstrap](pipeline/eval/eval/eval_rerank_bootstrap.py) · [Full-corpus evaluation](pipeline/eval/eval/eval_03_end_to_end_ranking.py)
