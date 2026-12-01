# From Semantic Similarity to Causal Relevance: Retrieving Mechanism-Aware Evidence via Dual-Task Learning in Materials Science

This repository contains the implementation of mechanism-aware evidence retrieval models and baseline reranking methods for materials science literature.

Given a target causal relation in materials science, the goal is to retrieve and rank evidence passages that can explain or support the underlying mechanism behind the causal relation, rather than only measuring surface-level semantic similarity.

## Overview

Mechanism-aware evidence retrieval is different from conventional semantic retrieval. In materials science, two passages may be semantically similar but differ in whether they provide valid mechanistic support for a specific causal relation. This repository provides code for:

- Mechanism-aware reranking models for causal evidence retrieval.
- Dual-task learning components for incorporating causal and PSPP-related signals.
- Baseline retrieval and reranking methods, including sparse retrieval, dense retrieval, scientific embedding models, and LLM-based rerankers.
- Evaluation scripts for ranking performance, category-level analysis, and fusion parameter analysis.

## Repository Structure

### Main Components

* `pipeline/`: Part2 code — `retrieval/`, `rerank/`, `training/`, `eval/` (`eval/` metrics, `analyze/` data, `plot/` figures), plus `paths.py` and `prompts/`.
* `utils/`: shared prompt / API helpers.
* `data/`: `matmech/`, `rebuilded_matmech/` (Part1 outputs), `pipeline_output/{retrieval,training,rerank}/`, `analysis/<NN>_<section>_<slug>/` (revision analysis tables). Not tracked by Git.
* `rebuild_matmech/`: Part1 scripts that read `data/matmech` and write `data/rebuilded_matmech` (see `rebuild_matmech/README.md`).
* `model/`: local model directory for base models and trained checkpoints. This directory is not tracked by Git.
* `results/`: reviewer-facing package (small CSV/MD tables + figures). See [`results/README.md`](results/README.md) for the directory contract. Do not put raw prediction jsonl here.

## Environment Setup

This project uses [uv](https://docs.astral.sh/uv/) for environment management. Dependency versions are pinned in `requirements.txt` (core) and `requirements-vllm.txt` (optional vLLM stack), not duplicated in this README.

### 1. Create a virtual environment

```bash
uv venv --python 3.12
source .venv/bin/activate
```

### 2. Install core dependencies

```bash
uv pip install -r requirements.txt
```

For GPU experiments, install a PyTorch build that matches your CUDA driver before or after the command above, for example:

```bash
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
```

### 3. Optional extras by script

| Scripts | Extra install |
| --- | --- |
| `run_bm25.py`, `run_tf-idf.py`, `run_qlm.py` | covered by `requirements.txt` |
| `run_specter.py`, `run_specter_contrastive.py` | `adapters` (included in core) |
| `run_llm.py` | `openai` (included in core); configure API in `utils/get_api.py` |
| `run_erank.py`, `run_rank1.py`, `run_reasonrank.py` | `uv pip install -r requirements-vllm.txt` |
| `run_Matroyshka-ReRanker.py` | `huggingface-hub` (included in core) |

To reproduce the full environment from an existing venv:

```bash
uv pip freeze > requirements-lock.txt
```

Use `requirements-lock.txt` only for exact reproduction; prefer `requirements.txt` for day-to-day setup.

## Data Preparation

The full dataset is not included in this repository yet.

The expected data directory is:

```text
data/pipeline_output/retrieval/
├── test.jsonl
```

A typical retrieval instance contains a target causal relation and a set of candidate evidence items. Each candidate evidence item is ranked according to whether it provides mechanism-level support for the target causal relation.

The data format will be added later.

## Model Preparation

Base models and trained checkpoints should be placed under:

```text
model/
├── base_model/
└── trained_model/
```

These directories are not tracked by Git because they may contain large model files.

Example:

```text
model/
├── base_model/
│   └── Qwen3-Reranker/
└── trained_model/
    └── matmech-reranker/
```

## Running Baselines and Rerankers

The `pipeline/rerank/` directory contains scripts for different retrieval and reranking methods.

Examples include:

```bash
python pipeline/rerank/run_bm25.py
```

```bash
python pipeline/rerank/run_tf-idf.py
```

```bash
python pipeline/rerank/run_matscibert.py
```

```bash
python pipeline/rerank/run_specter.py
```

```bash
python pipeline/rerank/run_qwen3_reranker.py
```

```bash
python pipeline/rerank/run_qwen3_final.py
```

Please check the corresponding script for input paths, output paths, and model configuration.

## Evaluation

Revision eval code lives under `pipeline/eval/{eval,analyze,plot}/`. Shared ranking helpers:

```bash
python -u pipeline/eval/eval/eval_rerank.py --input_path ...
python -u pipeline/eval/eval/eval_rerank_bootstrap.py --input_path ... --type baseline
python -u pipeline/eval/eval/export_06_main_results_tables.py
```

Section scripts follow `<NN>_<section>_<slug>` naming, e.g.:

```bash
python -u pipeline/eval/eval/eval_04_generalization_subfield_performance.py
python -u pipeline/eval/analyze/analyze_01_benchmark_dataset_stats.py
python -u pipeline/eval/plot/plot_03_end_to_end_candidate_pool_size.py
```

See [`pipeline/eval/README.md`](pipeline/eval/README.md) and [`results/revision/README.md`](results/revision/README.md). Metrics typically include nDCG@K, MAP, MRR, Recall@K, Hit@K, R-Precision.

## Training

The `pipeline/training/` directory contains scripts for preparing training data and training different model components.

### Generate training data

Example scripts:

```bash
python pipeline/training/generate_qwen_data.py
python pipeline/training/generate_pair_training_data.py
python pipeline/training/generate_specter_data.py
python pipeline/training/generate_classification_data.py
```

### Train dense retrieval or contrastive models

```bash
python pipeline/training/train_biencoder_sft.py
python pipeline/training/train_specter2_contrastive.py
```

### Train link classification models

```bash
python pipeline/training/train_link_classifier.py
python pipeline/training/train_link_classifier_v2.py
```

More detailed training instructions will be added later.

## Citation

If you find this repository useful, please cite our paper:

```bibtex
@article{matmech_evidence_retrieval,
  title={From Semantic Similarity to Causal Relevance: Retrieving Mechanism-Aware Evidence via Dual-Task Learning in Materials Science},
  author={Anonymous},
  journal={},
  year={2026}
}
```

## License

The license will be added later.