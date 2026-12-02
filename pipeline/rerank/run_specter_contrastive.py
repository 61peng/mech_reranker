#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

# optional adapters support
try:
    from adapters import AutoAdapterModel
    HAS_ADAPTERS = True
except Exception:
    HAS_ADAPTERS = False


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ensure_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x.strip()
    return str(x).strip()


def normalize_label(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        return bool(x)
    if isinstance(x, str):
        return x.strip().lower() in {"1", "true", "yes", "y", "positive", "pos"}
    return False


def resolve_checkpoint_dir(model_dir: str) -> str:
    model_dir = os.path.abspath(model_dir)

    if os.path.exists(os.path.join(model_dir, "model.pt")):
        return model_dir

    best_dir = os.path.join(model_dir, "best")
    if os.path.exists(os.path.join(best_dir, "model.pt")):
        return best_dir

    raise FileNotFoundError(
        f"Cannot find model.pt under {model_dir} or {best_dir}"
    )


def clean_state_dict_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    for k, v in state_dict.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        cleaned[nk] = v
    return cleaned


def get_pair_id(sample: Dict[str, Any]) -> str:
    for k in ["pair_id", "uid", "id"]:
        if k in sample and sample[k] is not None and str(sample[k]).strip():
            return str(sample[k])
    query = ensure_text(sample.get("pair_text", sample.get("query", "")))
    return query[:80] if query else "unknown_pair"


def get_query_text(sample: Dict[str, Any]) -> str:
    return ensure_text(sample.get("pair_text", sample.get("query", "")))


def get_evidence_list(sample: Dict[str, Any]) -> List[Any]:
    evidences = sample.get("evidences", [])
    if evidences is None:
        return []
    if isinstance(evidences, list):
        return evidences
    return []


def get_evidence_id(ev: Any, idx: int) -> str:
    if isinstance(ev, dict):
        for k in ["evidence_id", "uid", "id"]:
            if k in ev and ev[k] is not None and str(ev[k]).strip():
                return str(ev[k])
    return f"evidence_{idx}"


def get_evidence_text(ev: Any) -> str:
    if isinstance(ev, str):
        return ensure_text(ev)

    if not isinstance(ev, dict):
        return ensure_text(ev)

    for k in ["statement", "doc", "text", "original_context", "content", "sentence"]:
        if k in ev and ev[k]:
            return ensure_text(ev[k])

    return ""


class SpecterContrastiveModel(nn.Module):
    def __init__(
        self,
        model_name_or_path: str,
        proj_dim: int = 256,
        dropout: float = 0.1,
        use_adapters: str = "auto",
    ):
        super().__init__()

        self.model_name_or_path = model_name_or_path
        self.use_adapters = use_adapters

        self.encoder = self._load_encoder(model_name_or_path, use_adapters)
        hidden_size = self.encoder.config.hidden_size

        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, proj_dim),
        )

    def _load_encoder(self, model_name_or_path: str, use_adapters: str):
        if use_adapters == "true" or (use_adapters == "auto" and HAS_ADAPTERS):
            if HAS_ADAPTERS:
                try:
                    print(f"[Info] Trying AutoAdapterModel from: {model_name_or_path}")
                    return AutoAdapterModel.from_pretrained(model_name_or_path)
                except Exception as e:
                    print(f"[Warn] AutoAdapterModel load failed: {e}")
                    print("[Info] Falling back to AutoModel...")
        print(f"[Info] Loading AutoModel from: {model_name_or_path}")
        return AutoModel.from_pretrained(model_name_or_path)

    @staticmethod
    def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def encode(self, inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        outputs = self.encoder(**inputs)
        pooled = self.mean_pool(outputs.last_hidden_state, inputs["attention_mask"])
        z = self.proj(pooled)
        z = F.normalize(z, p=2, dim=-1)
        return z


@torch.no_grad()
def encode_texts(
    model: SpecterContrastiveModel,
    tokenizer,
    texts: List[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> torch.Tensor:
    all_embs = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start + batch_size]
        batch_texts = [t if t.strip() else "[EMPTY]" for t in batch_texts]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        embs = model.encode(inputs)
        all_embs.append(embs.cpu())

    if len(all_embs) == 0:
        return torch.empty(0, model.proj[-1].out_features)

    return torch.cat(all_embs, dim=0)


def load_model_and_tokenizer(checkpoint_dir: str, device: torch.device):
    train_args_path = os.path.join(checkpoint_dir, "train_args.json")
    model_pt_path = os.path.join(checkpoint_dir, "model.pt")

    if not os.path.exists(train_args_path):
        raise FileNotFoundError(f"train_args.json not found: {train_args_path}")
    if not os.path.exists(model_pt_path):
        raise FileNotFoundError(f"model.pt not found: {model_pt_path}")

    with open(train_args_path, "r", encoding="utf-8") as f:
        train_args = json.load(f)

    model_name_or_path = train_args.get("model_name_or_path", "model/specter2_base")
    proj_dim = int(train_args.get("proj_dim", 256))
    dropout = float(train_args.get("dropout", 0.1))
    use_adapters = train_args.get("use_adapters", "auto")
    max_length = int(train_args.get("max_length", 384))

    print("[Info] Loaded train args:")
    print(json.dumps({
        "model_name_or_path": model_name_or_path,
        "proj_dim": proj_dim,
        "dropout": dropout,
        "use_adapters": use_adapters,
        "max_length": max_length,
    }, ensure_ascii=False, indent=2))

    # Prefer loading the tokenizer from the checkpoint directory
    try:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        print(f"[Info] Tokenizer loaded from checkpoint dir: {checkpoint_dir}")
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        print(f"[Info] Tokenizer loaded from base model dir: {model_name_or_path}")

    model = SpecterContrastiveModel(
        model_name_or_path=model_name_or_path,
        proj_dim=proj_dim,
        dropout=dropout,
        use_adapters=use_adapters,
    )

    ckpt = torch.load(model_pt_path, map_location="cpu")
    if "model_state_dict" not in ckpt:
        raise KeyError("`model_state_dict` not found in model.pt")

    state_dict = clean_state_dict_keys(ckpt["model_state_dict"])
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    print("[Load] missing_keys =", missing)
    print("[Load] unexpected_keys =", unexpected)

    if len(missing) > 0 or len(unexpected) > 0:
        raise RuntimeError(
            "Checkpoint load mismatch detected.\n"
            f"missing_keys: {missing}\n"
            f"unexpected_keys: {unexpected}"
        )

    model.to(device)
    model.eval()

    return model, tokenizer, max_length


def infer_one_sample(
    sample: Dict[str, Any],
    model: SpecterContrastiveModel,
    tokenizer,
    device: torch.device,
    batch_size: int,
    max_length: int,
) -> Dict[str, Any]:
    pair_id = get_pair_id(sample)
    query = get_query_text(sample)
    evidences = get_evidence_list(sample)

    results = []

    if not evidences:
        return {
            "pair_id": pair_id,
            "query": query,
            "results": [],
        }

    query_emb = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=[query if query.strip() else "[EMPTY_QUERY]"],
        device=device,
        batch_size=1,
        max_length=max_length,
    )[0]  # [dim]

    evidence_ids = []
    evidence_texts = []
    evidence_labels = []
    evidence_raws = []

    for idx, ev in enumerate(evidences):
        evidence_ids.append(get_evidence_id(ev, idx))
        evidence_texts.append(get_evidence_text(ev))
        evidence_labels.append(normalize_label(ev.get("label", False)) if isinstance(ev, dict) else False)
        evidence_raws.append(ev)

    doc_embs = encode_texts(
        model=model,
        tokenizer=tokenizer,
        texts=evidence_texts,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
    )  # [N, dim]

    scores = torch.matmul(doc_embs, query_emb.unsqueeze(-1)).squeeze(-1)  # cosine, since both are already normalized

    for idx in range(len(evidences)):
        ev = evidence_raws[idx]
        row = {
            "evidence_id": evidence_ids[idx],
            "score": float(scores[idx].item()),
            "label": bool(evidence_labels[idx]),
            "text": evidence_texts[idx],
        }

        # Keep some original fields for debugging
        if isinstance(ev, dict):
            for extra_key in ["statement", "type", "source", "section", "paragraph", "cluster_id"]:
                if extra_key in ev:
                    row[extra_key] = ev[extra_key]

        results.append(row)

    results = sorted(results, key=lambda x: x["score"], reverse=True)

    # Assign ranks for easier inspection
    for rank, row in enumerate(results, start=1):
        row["rank"] = rank

    return {
        "pair_id": pair_id,
        "query": query,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Path to .../best or the training output root directory")
    parser.add_argument("--input_jsonl", type=str, required=True,
                        help="Original test-set jsonl")
    parser.add_argument("--output_jsonl", type=str, required=True,
                        help="Output ranked results jsonl")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=None,
                        help="If omitted, read from train_args.json")
    parser.add_argument("--device", type=str, default=None,
                        help="e.g. cuda / cuda:0 / cpu; auto-detect if omitted")
    args = parser.parse_args()

    checkpoint_dir = resolve_checkpoint_dir(args.model_dir)

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Info] device = {device}")
    print(f"[Info] checkpoint_dir = {checkpoint_dir}")

    model, tokenizer, train_max_length = load_model_and_tokenizer(checkpoint_dir, device)
    max_length = args.max_length if args.max_length is not None else train_max_length
    print(f"[Info] inference max_length = {max_length}")

    samples = read_jsonl(args.input_jsonl)
    outputs = []

    for sample in samples:
        outputs.append(
            infer_one_sample(
                sample=sample,
                model=model,
                tokenizer=tokenizer,
                device=device,
                batch_size=args.batch_size,
                max_length=max_length,
            )
        )

    write_jsonl(args.output_jsonl, outputs)
    print(f"[Info] Saved {len(outputs)} rows to: {args.output_jsonl}")


if __name__ == "__main__":
    main()