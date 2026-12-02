# pipeline (Part2)

## Data layout

```
data/
  matmech/                      # parsed PDFs (Part1 input)
  rebuilded_matmech/            # Part1 outputs (evidence / mechanism JSON)
  pipeline_output/
    retrieval/                  # step1–7 products
    training/                   # training-format dumps
    rerank/                     # rerank run outputs (was repo output/)
pipeline/
  retrieval/  rerank/  training/  eval/
  paths.py    prompts/
```

## Run step6 (resume)

```bash
python pipeline/retrieval/step_6_llm_fn_annotate_train.py \
  --all --resume --batch_size 30 \
  --train_path data/pipeline_output/retrieval/step5_build_dataset/revision/train.jsonl \
  --guideline_path data/pipeline_output/retrieval/step6_false_negtive/annotation_guideline.md \
  --out_dir data/pipeline_output/retrieval/step6_false_negtive/train \
  --output_file_root data/rebuilded_matmech \
  --mechanism_root data/rebuilded_matmech \
  --model qwen3.8-27b-fp8
```

Defaults already point at these paths. Mechanism JSON is read from
`data/rebuilded_matmech/<journal>/json/mechanism/`; FN outputs go under
`data/pipeline_output/retrieval/step6_false_negtive/`.

## Path helpers

```python
from pipeline.paths import (
    rebuilded_matmech_root, retrieval_path, training_path, rerank_path, resolve_path,
)
rebuilded_matmech_root()                 # data/rebuilded_matmech
retrieval_path("step6_false_negtive")
resolve_path("output_file/Foo/json/mechanism")  # → data/rebuilded_matmech/...
```


# How to Finetune

### 1. activate environment

```
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ms-swift
```

### 2. LoRA SFT

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
swift sft \
  --model model/base_model/Qwen3-Reranker-4B \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --split_dataset_ratio 0.02 \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 5e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-4B_listwise_lora \
  --load_from_cache_file true
```


**multi-gpu**

```
export CUDA_VISIBLE_DEVICES=0,1
export NPROC_PER_NODE=2

MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
swift sft \
  --model model/base_model/Qwen3-Reranker-8B \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --deepspeed zero3 \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --split_dataset_ratio 0.02 \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 5e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-8B_listwise_lora \
  --load_from_cache_file true
```

### 3. full SFT

**single-gpu**

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
swift sft \
  --model model/base_model/Qwen3-Reranker-4B \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type full \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --split_dataset_ratio 0.02 \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-4B_listwise_full \
  --load_from_cache_file true
```

- pointwise

```
export MAX_POSITIVE_SAMPLES=7
export MAX_NEGATIVE_SAMPLES=10
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no

swift sft \
  --model model/base_model/Qwen3-Reranker-4B \
  --task_type generative_reranker \
  --loss_type pointwise_reranker \
  --train_type full \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --split_dataset_ratio 0.02 \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --gradient_checkpointing true \
  --eval_strategy steps \
  --eval_steps 200 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-4B_pointwise_full \
  --load_from_cache_file true
```

**multi-gpu**(deepspeed)

```
export CUDA_VISIBLE_DEVICES=0,1,2,3,4
export NPROC_PER_NODE=5

MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
swift sft \
  --model model/base_model/Qwen3-Reranker-8B \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type full \
  --deepspeed zero3 \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --split_dataset_ratio 0.02 \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --gradient_checkpointing true \
  --eval_strategy no \
  --save_strategy epoch \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-8B_listwise_full \
  --load_from_cache_file true
```


- pointwise

```
export MAX_POSITIVE_SAMPLES=7
export MAX_NEGATIVE_SAMPLES=10
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no

swift sft \
  --model model/base_model/Qwen3-Reranker-8B \
  --task_type generative_reranker \
  --loss_type pointwise_reranker \
  --train_type full \
  --deepspeed zero3 \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --split_dataset_ratio 0.02 \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --gradient_checkpointing true \
  --eval_strategy no \
  --save_strategy epoch \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-8B_pointwise_full \
  --load_from_cache_file true
```

### 4. Ablation (LoRA continued training)

Continue training from the stage-1 listwise LoRA; the optimizer restarts, and outputs go to a new directory. Run the four ablations **separately** — do not stack them in a single training run.

| Setting | Negative composition | plugin | Legend |
| --- | --- | --- | --- |
| Hard SameLink + Random (Ours) | hard prefix is Hard∩SameLink; the rest are random/easy | `listwise_hardneg.py` | Mech-Ranker |
| 100% Hard SameLink | Hard∩SameLink only | `listwise_hardneg.py` | w/o Random |
| 100% Random | original `train_reranker.jsonl`, official random negatives | `listwise_rank_eval.py` | w/o Link-aware |
| 100% Same-Link | same PSPP link; no hard filtering | `listwise_rank_eval.py` | w/o Hard |

- `listwise_hardneg.py`: mixes hard/easy sampling by index at train time, and attaches query-level eval consistent with `eval_rerank`.
- `listwise_rank_eval.py`: swaps evaluation only; does not change official listwise sampling.

Stage-1 adapters:

- 0.6B: `model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735`
- 4B: `model/trained_model/revision/Qwen3-Reranker-4B_listwise_lora/v0-20261026-174400/checkpoint-735`
- 8B: `model/trained_model/revision/Qwen3-Reranker-8B_listwise_lora/v0-20261026-175134/checkpoint-369`

#### Data preparation

Hard SameLink + Random (negatives = hard samelink prefix + the rest):

```
python pipeline/training/revision/build_listwise_hardneg_data.py \
  --same_link_hard \
  --scores data/pipeline_output/training/revision/fusion/train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --output data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_0.6B.jsonl \
  --index data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_0.6B_index.json
```

100% Hard SameLink (`--hard_only`):

```
python pipeline/training/revision/build_listwise_hardneg_data.py \
  --same_link_hard \
  --hard_only \
  --scores data/pipeline_output/training/revision/fusion/train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --output data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_only_0.6B.jsonl \
  --index data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_only_0.6B_index.json
```

For 4B / 8B, swap `--scores` / `--output` / `--index` to the fusion scores and filenames for that size (e.g. `..._4B_listwise_lora_735.jsonl`, `..._8B_listwise_lora_369.jsonl`).

100% Same-Link (shared across all three sizes):

```
python pipeline/training/revision/generate_qwen_sametype_data.py \
  --input data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl \
  --output data/pipeline_output/training/revision/listwise_rerank/train_reranker_samelink_neg.jsonl \
  --max_negatives 50
```

#### Ours: Hard SameLink + Random

`HARD_NEGATIVE_SAMPLES=5`: sample 5 hard samelink + 5 other negatives per positive (`MAX_NEGATIVE_SAMPLES=10`).

**0.6B**

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
HARD_NEGATIVE_SAMPLES=5 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
LISTWISE_HARDNEG_INDEX=data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_0.6B_index.json \
RERANK_EVAL_BATCH_SIZE=64 \
swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_0.6B.jsonl \
  --val_dataset data/pipeline_output/training/revision/listwise_rerank/test.jsonl \
  --external_plugins pipeline/training/revision/listwise_hardneg.py \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink \
  --load_from_cache_file true
```

**4B** (`RERANK_EVAL_BATCH_SIZE=32`)

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
HARD_NEGATIVE_SAMPLES=5 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
LISTWISE_HARDNEG_INDEX=data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_4B_index.json \
RERANK_EVAL_BATCH_SIZE=32 \
swift sft \
  --model model/base_model/Qwen3-Reranker-4B \
  --adapters model/trained_model/revision/Qwen3-Reranker-4B_listwise_lora/v0-20261026-174400/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_4B.jsonl \
  --val_dataset data/pipeline_output/training/revision/listwise_rerank/test.jsonl \
  --external_plugins pipeline/training/revision/listwise_hardneg.py \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-4B_listwise_lora_hardneg_samelink \
  --load_from_cache_file true
```

**8B** (single GPU recommended; `RERANK_EVAL_BATCH_SIZE=16`)

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
HARD_NEGATIVE_SAMPLES=5 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
LISTWISE_HARDNEG_INDEX=data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_8B_index.json \
RERANK_EVAL_BATCH_SIZE=16 \
swift sft \
  --model model/base_model/Qwen3-Reranker-8B \
  --adapters model/trained_model/revision/Qwen3-Reranker-8B_listwise_lora/v0-20261026-175134/checkpoint-369 \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_8B.jsonl \
  --val_dataset data/pipeline_output/training/revision/listwise_rerank/test.jsonl \
  --external_plugins pipeline/training/revision/listwise_hardneg.py \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-8B_listwise_lora_hardneg_samelink \
  --load_from_cache_file true
```

#### w/o Random: 100% Hard SameLink

`HARD_NEGATIVE_SAMPLES=10`; the negative pool is almost entirely hard samelink.

**0.6B**

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
HARD_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
LISTWISE_HARDNEG_INDEX=data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_only_0.6B_index.json \
RERANK_EVAL_BATCH_SIZE=64 \
swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_only_0.6B.jsonl \
  --val_dataset data/pipeline_output/training/revision/listwise_rerank/test.jsonl \
  --external_plugins pipeline/training/revision/listwise_hardneg.py \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora_hardneg_samelink_only \
  --load_from_cache_file true
```

**4B / 8B**: swap `model` / `adapters` / `dataset` / `LISTWISE_HARDNEG_INDEX` / `output_dir` for the matching size; use `RERANK_EVAL_BATCH_SIZE=32` for 4B and `16` for 8B. Data files are `train_reranker_hardneg_samelink_only_{4B,8B}.jsonl` and the same-named `_index.json`.

#### w/o Link-aware: 100% Random

Continue training on the same stage-1 training set with official listwise random negatives. Use only the `listwise_rank_eval.py` plugin.

**0.6B** (example with 1 epoch; increase `--num_train_epochs` if you need longer)

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
RERANK_EVAL_BATCH_SIZE=64 \
swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker.jsonl \
  --val_dataset data/pipeline_output/training/revision/listwise_rerank/test.jsonl \
  --external_plugins pipeline/training/revision/listwise_rank_eval.py \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 1 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora_random \
  --load_from_cache_file true
```

**4B / 8B**: swap `model` / `adapters` / `output_dir`; data remains `train_reranker.jsonl`. Prior ablation runs often use `--num_train_epochs 3`; `output_dir` may also be written as `..._listwise_lora` (a new `v*-timestamp` subdirectory will be created).

#### w/o Hard: 100% Same-Link

Keep only negatives that share the query's PSPP link; no hard filtering. Official listwise + `listwise_rank_eval.py`. All three sizes share `train_reranker_samelink_neg.jsonl`.

**0.6B**

```
MAX_POSITIVE_SAMPLES=7 \
MAX_NEGATIVE_SAMPLES=10 \
LISTWISE_RERANKER_TEMPERATURE=1.0 \
LISTWISE_RERANKER_MIN_GROUP_SIZE=2 \
RERANK_EVAL_BATCH_SIZE=64 \
swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type listwise_reranker \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/listwise_rerank/train_reranker_samelink_neg.jsonl \
  --val_dataset data/pipeline_output/training/revision/listwise_rerank/test.jsonl \
  --external_plugins pipeline/training/revision/listwise_rank_eval.py \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --num_train_epochs 3 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora_sametype \
  --load_from_cache_file true
```

**4B / 8B**: swap `model` / `adapters` / `output_dir` (e.g. `..._4B_listwise_lora_sametype`, `..._8B_listwise_lora_sametype`); data unchanged.

### 5. Other approaches

Three families of ablations tried beyond listwise LoRA (defaults shown for 0.6B). Test results default to `data/pipeline_output/rerank/revision/reviewer2/`; when a method has multiple checkpoints, only one representative file is listed.

#### 5.1 Stage-2 learning

##### Evidence-link pointwise BCE

Continue training from listwise `checkpoint-735`: document is `[LINK] {link}\n{text}`, pointwise BCE (`pos_weight≈10.93`).

```
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no
export RERANKER_POS_WEIGHT=10.925982

swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type relation_bce \
  --external_plugins utils/pointwise_reranker_collator.py \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/evidence_relation_cls/train_evidence_link.jsonl \
  --val_dataset data/pipeline_output/training/revision/evidence_relation_cls/val_evidence_link.jsonl \
  --max_length 1024 \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 32 \
  --gradient_accumulation_steps 2 \
  --num_train_epochs 1 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy steps \
  --eval_steps 2000 \
  --save_strategy steps \
  --save_steps 2000 \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link \
  --load_from_cache_file true
```

Inference (`--fields text_link`):

```
python pipeline/fusion/run_relation_bce.py \
  --fields text_link \
  --adapter_path model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link/v0-20261027-194640/checkpoint-23756 \
  --output_dir data/pipeline_output/rerank/revision/reviewer2
```

Output: `test_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link_23756.jsonl` (Hit@1 91.95, nDCG@20 71.31)

##### Evidence-text pointwise BCE

Same as above, but the document is evidence text only (no `[LINK]`); data is `train_evidence.jsonl` / `val_evidence.jsonl`.

```
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no
export RERANKER_POS_WEIGHT=10.925982

swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type relation_bce \
  --external_plugins utils/pointwise_reranker_collator.py \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/evidence_relation_cls/train_evidence.jsonl \
  --val_dataset data/pipeline_output/training/revision/evidence_relation_cls/val_evidence.jsonl \
  --max_length 1024 \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 32 \
  --gradient_accumulation_steps 2 \
  --num_train_epochs 1 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy steps \
  --eval_steps 2000 \
  --save_strategy steps \
  --save_steps 2000 \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_text \
  --load_from_cache_file true
```

```
python pipeline/fusion/run_relation_bce.py \
  --fields text \
  --adapter_path model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_text/v0-20261027-114056/checkpoint-23756 \
  --output_dir data/pipeline_output/rerank/revision/reviewer2
```

Output: `test_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_text_23756.jsonl` (Hit@1 92.30, nDCG@20 71.57)

##### Evidence-text from base

Do not load the listwise adapter; train text BCE from the base model directly (otherwise same as the previous section — drop `--adapters`, set `output_dir` to `..._bce_lora_evidence_text`).

Output: `test_Qwen3-Reranker-0.6B_bce_lora_evidence_text_23756.jsonl` (Hit@1 91.85, nDCG@20 71.10)

##### Same-link weighted pointwise BCE

Do not drop negatives: same-link negatives get weight 2, cross-link get 1; positive weights are set so total positive/negative mass is equal. Document remains evidence text. `val_dataset` uses the per-pair test file with `pair_id`; select the model by query-level nDCG@20.

```
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no
export RERANK_EVAL_BATCH_SIZE=64

swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type relation_bce \
  --external_plugins utils/pointwise_reranker_collator.py \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/evidence_text_weighted/train.jsonl \
  --val_dataset data/pipeline_output/training/revision/evidence_text_weighted/test.jsonl \
  --max_length 1024 \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 32 \
  --gradient_accumulation_steps 2 \
  --num_train_epochs 1 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy steps \
  --eval_steps 2000 \
  --save_strategy steps \
  --save_steps 2000 \
  --save_total_limit 15 \
  --load_best_model_at_end true \
  --metric_for_best_model 'nDCG@20' \
  --greater_is_better true \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_evidence_text_link_weighted \
  --load_from_cache_file true
```

Each eval during training writes a score file; best model for selection:

Output: `test_Qwen3-Reranker-0.6B_evidence_text_link_weighted_10000.jsonl` (Hit@1 92.60, nDCG@20 71.62)

##### Gated evidence classifier

Freeze the listwise LoRA; train a binary gate head on mean-pooled hidden states; rank by pos−neg logit (no longer yes/no).

```
python pipeline/training/train_evidence_classifier.py \
  --adapter_path model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --train_jsonl data/pipeline_output/training/revision/evidence_relation_cls/train_evidence_link.jsonl \
  --val_jsonl data/pipeline_output/training/revision/evidence_relation_cls/val_evidence_link.jsonl \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_gate_evidence_link \
  --layer_type gate \
  --bf16
```

```
python pipeline/fusion/run_gated_classifier.py \
  --fields text_link \
  --adapter_path model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --classifier_path model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_gate_evidence_link/checkpoint-32000 \
  --output_dir data/pipeline_output/rerank/revision/reviewer2
```

Output: `test_Qwen3-Reranker-0.6B_listwise_gate_evidence_link_32000.jsonl` (Hit@1 84.60, nDCG@20 62.45)

#### 5.2 Fusion (freeze Stage-1 / Stage-2)

##### Scalar global fusion

`s = z(s_listwise) + λ · z(s_evidence_text)`; fit λ on the training set only (≈0.22), then apply at test time with `apply_global_fusion.py`.

```
python pipeline/fusion/apply_global_fusion.py \
  --rank_jsonl data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --relation_jsonl data/pipeline_output/rerank/revision/reviewer2/test_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_text_23756.jsonl \
  --fusion_json data/pipeline_output/training/revision/fusion/global_fusion_0.6B.json \
  --output data/pipeline_output/rerank/revision/reviewer2/test_Qwen3-Reranker-0.6B_listwise_735_evidence_text_23756_global.jsonl
```

Output: `test_Qwen3-Reranker-0.6B_listwise_735_evidence_text_23756_global.jsonl` (Hit@1 91.50, nDCG@20 70.89)

##### Score MLP fusion

Freeze listwise scores and gate scores; train a shallow MLP to output the final ranking score.

```
python pipeline/fusion/train_global_fusion.py train \
  --rank_jsonl data/pipeline_output/training/revision/fusion/train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --gate_jsonl data/pipeline_output/training/revision/fusion/train_Qwen3-Reranker-0.6B_listwise_gate_evidence_link_32000.jsonl \
  --output data/pipeline_output/training/revision/fusion/fusion_mlp.pt

python pipeline/fusion/train_global_fusion.py apply \
  --rank_jsonl data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --gate_jsonl data/pipeline_output/rerank/revision/reviewer2/test_Qwen3-Reranker-0.6B_listwise_gate_evidence_link_32000.jsonl \
  --checkpoint data/pipeline_output/training/revision/fusion/fusion_mlp.pt \
  --output data/pipeline_output/rerank/revision/reviewer2/test_fusion_mlp.jsonl
```

Output: `test_fusion_mlp.jsonl` (Hit@1 91.05, nDCG@20 70.72)

##### α-gate

Freeze listwise + evidence-link logits and last-token hidden states; learn α to mix the two streams. First run `pipeline/fusion/extract_fusion_hidden.py` to cache hiddens. Only a 160-query holdout; **no full test jsonl**.

```
python pipeline/fusion/train_residual_gate.py train \
  --output data/pipeline_output/training/revision/fusion/residual_gate_v2.pt \
  --device cuda:0
```

Weights: `data/pipeline_output/training/revision/fusion/residual_gate_v2.pt`

##### Fusion residual

`s = s_listwise + MLP(z_listwise, z_link, h_listwise, h_link)`, with zero-init on the last layer. Also depends on cached hiddens; **no full test jsonl**.

```
python pipeline/fusion/train_listwise_residual.py train \
  --output data/pipeline_output/training/revision/fusion/fusion_residual.pt \
  --device cuda:0
```

Weights: `data/pipeline_output/training/revision/fusion/fusion_residual.pt`

#### 5.3 Joint training (listwise + BCE)

On the same LoRA: `L = listwise CE + 0.1·BCE`; data is `dual_task/` (document is text_link).

##### From listwise

```
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no
export RERANKER_POS_WEIGHT=10.925982
export LISTWISE_BCE_WEIGHT=0.1
export MAX_POSITIVE_SAMPLES=7
export MAX_NEGATIVE_SAMPLES=10
export LISTWISE_RERANKER_TEMPERATURE=1.0
export LISTWISE_RERANKER_MIN_GROUP_SIZE=2

swift sft \
  --model model/base_model/Qwen3-Reranker-0.6B \
  --adapters model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735 \
  --task_type generative_reranker \
  --loss_type listwise_bce \
  --external_plugins pipeline/training/revision/listwise_bce_reranker.py \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset data/pipeline_output/training/revision/dual_task/train.jsonl \
  --val_dataset data/pipeline_output/training/revision/dual_task/val.jsonl \
  --max_length 1024 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 32 \
  --dataloader_num_workers 0 \
  --num_train_epochs 30 \
  --learning_rate 1e-5 \
  --lr_scheduler_type cosine \
  --warmup_ratio 0.05 \
  --weight_decay 0.01 \
  --lora_rank 8 \
  --lora_alpha 32 \
  --target_modules all-linear \
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --load_best_model_at_end true \
  --metric_for_best_model ndcg20 \
  --greater_is_better true \
  --early_stop_interval 15 \
  --logging_steps 10 \
  --output_dir model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_bce_lora_dual \
  --load_from_cache_file true
```

Output: `test_Qwen3-Reranker-0.6B_listwise_bce_lora_dual_1960.jsonl` (Hit@1 90.10, nDCG@20 70.12)

##### From base

Drop `--adapters`, set `learning_rate` to `5e-5`, and set `output_dir` to `..._base_listwise_bce_lora_dual`.

Output: `test_Qwen3-Reranker-0.6B_base_listwise_bce_lora_dual_2205.jsonl` (best tried: Hit@1 93.15, nDCG@20 71.68; val selected checkpoint 2450, which underperforms 2205 on test)
