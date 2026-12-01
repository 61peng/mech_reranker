#!/bin/bash
# Two-stage: (1) 8B LoRA rerank on exclude-self RER top200
#            (2) end-to-end nDCG@20 vs gold excluding originally-True
set -euo pipefail
cd "$(dirname "$0")/../../../.."

CAND_DIR=data/pipeline_output/rerank/revision/end2end/rer_qwen_exclude_self
ANAL=data/analysis/03_end_to_end_exclude_self
CAND=${CAND_DIR}/rer_qwen_exclude_self_top200.jsonl
PRED=${CAND_DIR}/rer_qwen_exclude_self_top200_Qwen3-Reranker-8B_listwise_lora_hardneg_samelink_224.jsonl
GOLD=${ANAL}/gold_positives_exclude_self.jsonl

# ----- Stage 1: rerank (GPU) -----
python pipeline/rerank/run_qwen3_lora.py \
  --model_name model/base_model/Qwen3-Reranker-8B \
  --adapter_path model/trained_model/revision/Qwen3-Reranker-8B_listwise_lora_hardneg_samelink/v1-20261109-224731/checkpoint-224 \
  --input_path "${CAND}" \
  --output_dir "${CAND_DIR}" \
  --batch_size 4 --max_length 4096 --dtype bfloat16

# ----- Stage 2: end-to-end eval (CPU OK) -----
python pipeline/eval/eval/eval_03_end_to_end_ranking.py \
  --gold "${GOLD}" \
  --out-dir "${ANAL}/end_to_end" \
  --run 8B_RER_Qwen_exclude_self \
    "${PRED}" \
    "${CAND}"
