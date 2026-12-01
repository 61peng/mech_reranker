# `pipeline/fusion/`

Score fusion / gate / relation-BCE helpers (formerly `pipeline/rerank/revision/`).

| Script | Role |
|---|---|
| `run_relation_bce.py` | Score candidates with evidence–relation BCE head |
| `run_gated_classifier.py` | Binary evidence gate head scores |
| `fuse_relation_bce.py` | Add rank logit + relation logit |
| `global_fusion.py` | Learnable λ / z-score fusion utilities |
| `train_global_fusion.py` / `apply_global_fusion.py` | Train / apply global λ fusion |
| `extract_fusion_hidden.py` | Cache last-token hiddens for residual gate |
| `train_residual_gate.py` / `train_listwise_residual.py` | Residual gate on cached logits+hiddens |

Prediction JSONL still lands under `data/pipeline_output/rerank/revision/…`.
