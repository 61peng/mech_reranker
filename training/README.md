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
  --dataset dataset/train_reranker.jsonl \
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
  --eval_strategy steps \
  --eval_steps 200 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir training/qwen3_reranker_4b_listwise_lora \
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
  --dataset dataset/train_reranker.jsonl \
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
  --gradient_checkpointing true \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/Qwen3-Reranker-8B_listwise_lora \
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
  --dataset dataset/train_reranker.jsonl \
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
  --save_total_limit 3 \
  --logging_steps 10 \
  --output_dir model/trained_model/Qwen3-Reranker-4B_listwise_full \
  --load_from_cache_file true
```

- pointwise

```
export MAX_POSITIVE_SAMPLES=7
export MAX_NEGATIVE_SAMPLES=10
export GENERATIVE_RERANKER_POSITIVE_TOKEN=yes
export GENERATIVE_RERANKER_NEGATIVE_TOKEN=no

swift sft \
  --model model/Qwen3-Reranker-4B \
  --task_type generative_reranker \
  --loss_type pointwise_reranker \
  --train_type full \
  --torch_dtype bfloat16 \
  --dataset dataset/train_reranker.jsonl \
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
  --gradient_checkpointing true \
  --eval_strategy steps \
  --eval_steps 200 \
  --save_strategy steps \
  --save_steps 200 \
  --save_total_limit 2 \
  --logging_steps 10 \
  --output_dir model/trained_model/Qwen3-Reranker-4B_pointwise_full \
  --load_from_cache_file true
```

**multi-gpu**(deepspeed)

```
export CUDA_VISIBLE_DEVICES=0,1,2,3
export NPROC_PER_NODE=4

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
  --dataset dataset/train_reranker.jsonl \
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
  --output_dir model/trained_model/Qwen3-Reranker-8B_listwise_full \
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
  --dataset dataset/train_reranker.jsonl \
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
  --save_total_limit 4 \
  --logging_steps 10 \
  --output_dir model/trained_model/qwen3_reranker_8b_pointwise_full \
  --load_from_cache_file true
```