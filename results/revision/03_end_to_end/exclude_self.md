# Exclude-self RER control (03)

Rebuild RER top-200 by skipping same-`pair_id` relations (refill relation budget), then 8B LoRA hardneg rerank. Gold for the control excludes originally-True evidences (`retrieved_pair_id == query pair_id`).

Not the same as the main `03` tables: main end-to-end uses the standard RER/DER pools.

Full tables: `data/analysis/03_end_to_end_exclude_self/`.  
Candidates / preds: `data/pipeline_output/rerank/revision/end2end/rer_qwen_exclude_self/`.

## Stage-1 recall

| Run | Gold | n_pos | R@50 | R@100 | R@150 | R@200 |
|---|---|---:|---:|---:|---:|---:|
| RER_Qwen_exclude_self | exclude originally-True | 22819 | 50.70 | 70.62 | 85.84 | 98.35 |
| RER_Qwen_original_top200 | full DER∪RER | 34257 | 69.20 | 81.69 | 90.74 | 98.86 |

Row 2 matches `stage1_recall.md` RER–Qwen.

## End-to-end (exclude-self gold)

| Model | pool cov. | R@20 | MRR | MAP | R-Prec. | nDCG@20 |
|---|---:|---:|---:|---:|---:|---:|
| 8B_RER_Qwen_exclude_self | 98.35 | 68.58 | 83.06 | 58.02 | 51.43 | 67.88 |

## Pool-local (in-pool positives; 1859 queries)

| Hit@1 | Hit@5 | nDCG@20 | MRR | MAP |
|---:|---:|---:|---:|---:|
| 75.52 | 92.74 | 68.57 | 83.24 | 58.97 |
