#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
from typing import List, Dict, Any, Set

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
from utils.build_prompt import build_query_text, build_doc_text


# =========================================================
# 0. Fixed config: edit here
# =========================================================
CONFIG = {
    # Raw ranking input (not balanced pairs or listwise groups; the original test.jsonl)
    "input_path": "data/pipeline_output/retrieval/step7_relabel_dataset/revision/test.jsonl",

    # Trained checkpoint (best.pt). Examples:
    #   model/trained_model/biencoder/matscibert_pointwise/best.pt
    #   model/trained_model/biencoder/specter2_listwise/best.pt
    "checkpoint_path": "model/trained_model/biencoder/specter2_listwise/best.pt",

    # Output path
    "output_path": "data/pipeline_output/rerank/revision/baseline/test_specter2_listwise.jsonl",

    # Inference batch size (for encoding evidence)
    "doc_batch_size": 64,

    # dtype: "float32" / "bfloat16" / "float16"
    "dtype": "bfloat16",

    # device: "cuda" / "cpu"
    "device": "cuda",

    # Resume from existing output
    "resume": True,
}


# =========================================================
# 1. Utility functions
# =========================================================
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception as e:
                raise ValueError(f"Invalid JSON at line {line_idx} in {path}: {e}")
    return rows


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_done_pair_ids(output_path: str) -> Set[str]:
    done = set()
    if not os.path.exists(output_path):
        return done

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                done.add(x["pair_id"])
            except Exception:
                continue
    return done



def build_doc_text(ev: Dict[str, Any]) -> str:
    statement = ev.get("statement", None)
    if statement is not None and str(statement).strip():
        return str(statement).strip()

    parts = []
    for k in ["statement", "original_context", "type"]:
        v = ev.get(k, None)
        if v is not None and str(v).strip():
            parts.append(f"{k}: {v}")
    return "\n".join(parts).strip()


# =========================================================
# 2. Model definition (aligned with training script)
# =========================================================
class BiEncoderModel(nn.Module):
    def __init__(self, model_name: str, pooling="mean", normalize=True, init_scale=20.0):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        self.pooling = pooling
        self.normalize = normalize
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(init_scale, dtype=torch.float)))

    def mean_pooling(self, last_hidden_state, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = (last_hidden_state * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-6)
        return summed / counts

    def encode(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.encoder(**inputs)

        if self.pooling == "cls":
            emb = outputs.last_hidden_state[:, 0]
        elif self.pooling == "mean":
            emb = self.mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
        elif self.pooling == "pooler":
            if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                emb = outputs.pooler_output
            else:
                emb = outputs.last_hidden_state[:, 0]
        else:
            raise ValueError(f"Unsupported pooling: {self.pooling}")

        if self.normalize:
            emb = F.normalize(emb, p=2, dim=1)
        return emb


# =========================================================
# 3. Inference wrapper
# =========================================================
class BiEncoderReranker:
    def __init__(self, checkpoint_path: str, device: str = "cuda", dtype: str = "bfloat16"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = self._parse_dtype(dtype)

        ckpt = torch.load(checkpoint_path, map_location="cpu")
        cfg = ckpt["config"]

        if cfg["model_type"] == "matscibert":
            model_name = cfg["matscibert_model_name"]
        elif cfg["model_type"] == "specter2":
            model_name = cfg["specter2_model_name"]
        else:
            raise ValueError(f"Unsupported model_type: {cfg['model_type']}")

        self.model = BiEncoderModel(
            model_name=model_name,
            pooling=cfg["pooling"],
            normalize=cfg["normalize"],
            init_scale=cfg["init_scale"],
        )
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval().to(self.device)

        # Prefer tokenizer saved alongside the checkpoint
        ckpt_dir = os.path.dirname(checkpoint_path)
        tokenizer_dir = os.path.join(ckpt_dir, "tokenizer")
        if os.path.exists(tokenizer_dir):
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        self.query_max_length = cfg["query_max_length"]
        self.doc_max_length = cfg["doc_max_length"]
        self.use_amp = (self.device.type == "cuda" and self.dtype in [torch.float16, torch.bfloat16])

        # Cast model to half precision when configured
        if self.device.type == "cuda" and self.dtype in [torch.float16, torch.bfloat16]:
            self.model = self.model.to(self.dtype)

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ["float16", "fp16"]:
            return torch.float16
        if dtype in ["bfloat16", "bf16"]:
            return torch.bfloat16
        if dtype in ["float32", "fp32"]:
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype}")

    def _move_to_device(self, batch_inputs: Dict[str, torch.Tensor]):
        return {k: v.to(self.device) for k, v in batch_inputs.items()}

    @torch.no_grad()
    def encode_query(self, query_text: str) -> torch.Tensor:
        inputs = self.tokenizer(
            [query_text],
            padding=True,
            truncation=True,
            max_length=self.query_max_length,
            return_tensors="pt",
        )
        inputs = self._move_to_device(inputs)

        with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.use_amp):
            emb = self.model.encode(inputs)   # [1, d]
        return emb[0].detach().cpu()

    @torch.no_grad()
    def encode_docs(self, doc_texts: List[str], batch_size: int = 64) -> torch.Tensor:
        all_embs = []

        for start in range(0, len(doc_texts), batch_size):
            batch_docs = doc_texts[start:start + batch_size]

            inputs = self.tokenizer(
                batch_docs,
                padding=True,
                truncation=True,
                max_length=self.doc_max_length,
                return_tensors="pt",
            )
            inputs = self._move_to_device(inputs)

            with torch.autocast(device_type="cuda", dtype=self.dtype, enabled=self.use_amp):
                emb = self.model.encode(inputs)

            all_embs.append(emb.detach().cpu())

        return torch.cat(all_embs, dim=0)

    @torch.no_grad()
    def score(self, query_text: str, doc_texts: List[str], batch_size: int = 64) -> List[float]:
        q = self.encode_query(query_text)              # [d]
        d = self.encode_docs(doc_texts, batch_size)    # [n, d]

        # Same as training: logit = cosine * scale
        scale = self.model.logit_scale.exp().detach().cpu().item()
        cosine = torch.matmul(d, q)                    # [n]
        logits = cosine * scale
        probs = torch.sigmoid(logits)                  # Monotonic transform toward relevance probability

        return probs.tolist()


# =========================================================
# 4. Rerank one sample
# =========================================================
def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: BiEncoderReranker,
    batch_size: int = 64,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []
    doc_texts = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if not doc_text:
            continue
        valid_items.append(ev)
        doc_texts.append(doc_text)

    if len(valid_items) == 0:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    scores = reranker.score(query_text=query_text, doc_texts=doc_texts, batch_size=batch_size)

    scored = []
    for ev, score in zip(valid_items, scores):
        scored.append({
            "evidence_id": ev.get("evidence_id", None),
            "score": float(score),
            "label": bool(ev.get("label", False)),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    return {
        "pair_id": sample["pair_id"],
        "results": scored
    }


# =========================================================
# 5. Main
# =========================================================
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default=CONFIG["input_path"])
    parser.add_argument("--checkpoint_path", type=str, default=CONFIG["checkpoint_path"])
    parser.add_argument("--output_path", type=str, default=CONFIG["output_path"])
    parser.add_argument("--doc_batch_size", type=int, default=CONFIG["doc_batch_size"])
    parser.add_argument("--dtype", type=str, default=CONFIG["dtype"])
    parser.add_argument("--device", type=str, default=CONFIG["device"])
    parser.add_argument("--resume", action="store_true", default=CONFIG["resume"])
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    cfg = dict(CONFIG)
    cfg["input_path"] = args.input_path
    cfg["checkpoint_path"] = args.checkpoint_path
    cfg["output_path"] = args.output_path
    cfg["doc_batch_size"] = args.doc_batch_size
    cfg["dtype"] = args.dtype
    cfg["device"] = args.device
    cfg["resume"] = False if args.no_resume else args.resume

    os.makedirs(os.path.dirname(cfg["output_path"]) or ".", exist_ok=True)

    done_pair_ids = set()
    if cfg["resume"]:
        done_pair_ids = load_done_pair_ids(cfg["output_path"])

    print("=" * 80)
    print(f"Input path     : {cfg['input_path']}")
    print(f"Checkpoint     : {cfg['checkpoint_path']}")
    print(f"Output path    : {cfg['output_path']}")
    print(f"Device         : {cfg['device']}")
    print(f"Dtype          : {cfg['dtype']}")
    print(f"Resume         : {cfg['resume']}")
    print(f"Done pair_ids  : {len(done_pair_ids)}")
    print("=" * 80)

    reranker = BiEncoderReranker(
        checkpoint_path=cfg["checkpoint_path"],
        device=cfg["device"],
        dtype=cfg["dtype"],
    )

    total_samples = sum(1 for _ in open(cfg["input_path"], "r", encoding="utf-8"))
    written = 0
    skipped = 0
    total = 0

    with open(cfg["output_path"], "a" if cfg["resume"] else "w", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(cfg["input_path"]), total=total_samples, desc="Reranking"):
            total += 1
            pair_id = sample["pair_id"]

            if cfg["resume"] and pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                reranker=reranker,
                batch_size=cfg["doc_batch_size"],
            )

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % 20 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

    print("=" * 80)
    print(f"Done. total={total}, skipped={skipped}, written={written}")
    print("=" * 80)


if __name__ == "__main__":
    main()