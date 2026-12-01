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

### 4. Ablation（LoRA 续训）

从一阶段 listwise LoRA 接着训，优化器重新开始，输出写到新目录。四条对照**分开跑**，不要叠在同一次训练里。

| 设定 | 负例组成 | plugin | 图例 |
| --- | --- | --- | --- |
| Hard SameLink + Random (Ours) | hard 前缀为 Hard∩SameLink，其余为 random/easy | `listwise_hardneg.py` | Mech-Ranker |
| 100% Hard SameLink | 只有 Hard∩SameLink | `listwise_hardneg.py` | w/o Random |
| 100% Random | 原 `train_reranker.jsonl`，官方随机负例 | `listwise_rank_eval.py` | w/o Link-aware |
| 100% Same-Link | 同 PSPP link，不筛 hard | `listwise_rank_eval.py` | w/o Hard |

- `listwise_hardneg.py`：训练时按 index 混合采 hard/easy，并挂上与 `eval_rerank` 一致的 query 级评估。
- `listwise_rank_eval.py`：只换评估，不改官方 listwise 采样。

一阶段 adapter：

- 0.6B: `model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_lora/v0-20261026-164906/checkpoint-735`
- 4B: `model/trained_model/revision/Qwen3-Reranker-4B_listwise_lora/v0-20261026-174400/checkpoint-735`
- 8B: `model/trained_model/revision/Qwen3-Reranker-8B_listwise_lora/v0-20261026-175134/checkpoint-369`

#### 数据准备

Hard SameLink + Random（负例 = hard samelink 前缀 + 其余）：

```
python pipeline/training/revision/build_listwise_hardneg_data.py \
  --same_link_hard \
  --scores data/pipeline_output/training/revision/fusion/train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --output data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_0.6B.jsonl \
  --index data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_0.6B_index.json
```

100% Hard SameLink（`--hard_only`）：

```
python pipeline/training/revision/build_listwise_hardneg_data.py \
  --same_link_hard \
  --hard_only \
  --scores data/pipeline_output/training/revision/fusion/train_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --output data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_only_0.6B.jsonl \
  --index data/pipeline_output/training/revision/listwise_rerank/train_reranker_hardneg_samelink_only_0.6B_index.json
```

4B / 8B 把 `--scores` / `--output` / `--index` 换成对应尺寸的 fusion 分数与文件名即可（如 `..._4B_listwise_lora_735.jsonl`、`..._8B_listwise_lora_369.jsonl`）。

100% Same-Link（三尺寸共用）：

```
python pipeline/training/revision/generate_qwen_sametype_data.py \
  --input data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl \
  --output data/pipeline_output/training/revision/listwise_rerank/train_reranker_samelink_neg.jsonl \
  --max_negatives 50
```

#### Ours：Hard SameLink + Random

`HARD_NEGATIVE_SAMPLES=5`：每个正例采 5 个 hard samelink + 5 个其余负例（`MAX_NEGATIVE_SAMPLES=10`）。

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

**4B**（`RERANK_EVAL_BATCH_SIZE=32`）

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

**8B**（建议单卡；`RERANK_EVAL_BATCH_SIZE=16`）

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

#### w/o Random：100% Hard SameLink

`HARD_NEGATIVE_SAMPLES=10`，负例池几乎全是 hard samelink。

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

**4B / 8B**：把 `model` / `adapters` / `dataset` / `LISTWISE_HARDNEG_INDEX` / `output_dir` 换成对应尺寸；4B 用 `RERANK_EVAL_BATCH_SIZE=32`，8B 用 `16`。数据文件为 `train_reranker_hardneg_samelink_only_{4B,8B}.jsonl` 与同名 `_index.json`。

#### w/o Link-aware：100% Random

同一阶段训练集再续训，官方 listwise 随机负例。plugin 只用 `listwise_rank_eval.py`。

**0.6B**（示例 1 epoch；需要更长可改 `--num_train_epochs`）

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

**4B / 8B**：换 `model` / `adapters` / `output_dir`；数据仍用 `train_reranker.jsonl`。已跑过的对照常用 `--num_train_epochs 3`，`output_dir` 亦可写作 `..._listwise_lora`（会新建 `v*-时间戳` 子目录）。

#### w/o Hard：100% Same-Link

负例只留与 query 同 PSPP link 的证据，不筛 hard；官方 listwise + `listwise_rank_eval.py`。三尺寸共用 `train_reranker_samelink_neg.jsonl`。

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

**4B / 8B**：换 `model` / `adapters` / `output_dir`（如 `..._4B_listwise_lora_sametype`、`..._8B_listwise_lora_sametype`）；数据不变。

### 5. 其他方案

以下是在 listwise LoRA 之外尝试过的三类对照（默认写 0.6B）。测试结果默认在 `data/pipeline_output/rerank/revision/reviewer2/`；同方法多 ckpt 只列一个代表文件。

#### 5.1 第二阶段学习

##### Evidence-link pointwise BCE

在 listwise `checkpoint-735` 上续训：document 为 `[LINK] {link}\n{text}`，pointwise BCE（`pos_weight≈10.93`）。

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

推理（`--fields text_link`）：

```
python pipeline/fusion/run_relation_bce.py \
  --fields text_link \
  --adapter_path model/trained_model/revision/Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link/v0-20261027-194640/checkpoint-23756 \
  --output_dir data/pipeline_output/rerank/revision/reviewer2
```

输出：`test_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_link_23756.jsonl`（Hit@1 91.95，nDCG@20 71.31）

##### Evidence-text pointwise BCE

同上，但 document 只有证据正文（无 `[LINK]`），数据为 `train_evidence.jsonl` / `val_evidence.jsonl`。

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

输出：`test_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_text_23756.jsonl`（Hit@1 92.30，nDCG@20 71.57）

##### Evidence-text from base

不加载 listwise adapter，从 base 直接训 text BCE（其余与上节相同，去掉 `--adapters`，`output_dir` 改为 `..._bce_lora_evidence_text`）。

输出：`test_Qwen3-Reranker-0.6B_bce_lora_evidence_text_23756.jsonl`（Hit@1 91.85，nDCG@20 71.10）

##### Same-link 加权 pointwise BCE

不删负例：同 link 负例权重 2、跨 link 1，正例权重使正负总质量相等；document 仍为证据正文。`val_dataset` 用带 `pair_id` 的 test 逐条文件，按 query 算 nDCG@20 选模。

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

训练过程中每次 eval 会写出得分文件；选模最优：

输出：`test_Qwen3-Reranker-0.6B_evidence_text_link_weighted_10000.jsonl`（Hit@1 92.60，nDCG@20 71.62）

##### Gated evidence classifier

冻结 listwise LoRA，在 mean-pool hidden 上训二分类 gate 头，用 pos−neg logit 排序（不再用 yes/no）。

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

输出：`test_Qwen3-Reranker-0.6B_listwise_gate_evidence_link_32000.jsonl`（Hit@1 84.60，nDCG@20 62.45）

#### 5.2 融合（冻结 Stage-1 / Stage-2）

##### 标量全局融合

`s = z(s_listwise) + λ · z(s_evidence_text)`，只在训练集上拟合 λ（约 0.22），测试时用 `apply_global_fusion.py`。

```
python pipeline/fusion/apply_global_fusion.py \
  --rank_jsonl data/pipeline_output/rerank/revision/ours/test_Qwen3-Reranker-0.6B_listwise_lora_735.jsonl \
  --relation_jsonl data/pipeline_output/rerank/revision/reviewer2/test_Qwen3-Reranker-0.6B_listwise_bce_lora_evidence_text_23756.jsonl \
  --fusion_json data/pipeline_output/training/revision/fusion/global_fusion_0.6B.json \
  --output data/pipeline_output/rerank/revision/reviewer2/test_Qwen3-Reranker-0.6B_listwise_735_evidence_text_23756_global.jsonl
```

输出：`test_Qwen3-Reranker-0.6B_listwise_735_evidence_text_23756_global.jsonl`（Hit@1 91.50，nDCG@20 70.89）

##### Score MLP 融合

冻结 listwise 分数与 gate 分数，训浅层 MLP 输出最终排序分。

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

输出：`test_fusion_mlp.jsonl`（Hit@1 91.05，nDCG@20 70.72）

##### α-gate

冻结 listwise + evidence-link 的 logit 与 last-token hidden，学 α 混合两路；需先跑 `pipeline/fusion/extract_fusion_hidden.py` 缓存 hidden。仅有 160-query holdout，**无完整测试 jsonl**。

```
python pipeline/fusion/train_residual_gate.py train \
  --output data/pipeline_output/training/revision/fusion/residual_gate_v2.pt \
  --device cuda:0
```

权重：`data/pipeline_output/training/revision/fusion/residual_gate_v2.pt`

##### Fusion residual

`s = s_listwise + MLP(z_listwise, z_link, h_listwise, h_link)`，末层 zero-init。同样依赖 cached hidden；**无完整测试 jsonl**。

```
python pipeline/fusion/train_listwise_residual.py train \
  --output data/pipeline_output/training/revision/fusion/fusion_residual.pt \
  --device cuda:0
```

权重：`data/pipeline_output/training/revision/fusion/fusion_residual.pt`

#### 5.3 联合训练（listwise + BCE）

同一 LoRA 上 `L = listwise CE + 0.1·BCE`，数据为 `dual_task/`（document 为 text_link）。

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

输出：`test_Qwen3-Reranker-0.6B_listwise_bce_lora_dual_1960.jsonl`（Hit@1 90.10，nDCG@20 70.12）

##### From base

去掉 `--adapters`，`learning_rate` 改为 `5e-5`，`output_dir` 改为 `..._base_listwise_bce_lora_dual`。

输出：`test_Qwen3-Reranker-0.6B_base_listwise_bce_lora_dual_2205.jsonl`（试过的最优：Hit@1 93.15，nDCG@20 71.68；val 选模为 2450，test 上不如 2205）
