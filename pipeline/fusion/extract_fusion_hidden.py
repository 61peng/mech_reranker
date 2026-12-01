#!/usr/bin/env python3
"""Extract frozen reranker scores and last-token hidden states in one pass.

``--prompt listwise`` matches ``run_qwen3_lora.py``: the query is
``[CAUSE] ... [EFFECT] ...`` and the document is the evidence text.
``--prompt text_link`` matches ``run_relation_bce.py --fields text_link``:
the document starts with ``[LINK] <retrieved_link>``.

Both modes use the Qwen3-Reranker chat template. ``score`` is
``log P(yes) - log P(no)``. The hidden state is the last non-padding token
of the last layer, saved as float16. Left padding makes that token the last
position in the batch.

Outputs, under ``--output_dir``:
  <stem>.jsonl   one query per line, with scores and the hidden-row offset
  <stem>.f16     raw float16 matrix, shape (n_rows, hidden_size)
  <stem>.meta.json

A finished query is skipped on resume. Hidden rows are truncated back to the
rows named in the jsonl, so a query interrupted mid-write is redone.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

from pipeline.training.revision.generate_evidence_relation_cls import (  # noqa: E402
    normalize_link,
    relation_text,
)
from utils.build_prompt import (  # noqa: E402
    INSTRUCTION,
    build_doc_text,
    build_query_text,
    format_instruction,
)
from utils.relation_bce import TEXT_LINK_INSTRUCTION, evidence_document  # noqa: E402


def load_qwen3_reranker():
    path = os.path.join(PROJECT_ROOT, "pipeline", "rerank", "run_qwen3_lora.py")
    spec = importlib.util.spec_from_file_location("run_qwen3_lora", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen3Reranker


Qwen3Reranker = load_qwen3_reranker()


def iter_jsonl(path: str):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def output_stem(adapter_path: str, input_path: str) -> str:
    adapter_path = adapter_path.rstrip("/")
    ckpt_dir = os.path.basename(adapter_path)
    if ckpt_dir.startswith("checkpoint-"):
        ckpt = ckpt_dir.split("-", 1)[1]
        run_name = os.path.basename(os.path.dirname(os.path.dirname(adapter_path)))
        tag = f"{run_name}_{ckpt}"
    else:
        tag = ckpt_dir
    stem = os.path.basename(input_path).split(".")[0]
    return f"{stem}_{tag}"


def listwise_pairs(sample: Dict[str, Any]) -> Tuple[List[Tuple[dict, str]], int]:
    query_text = build_query_text(sample)
    pending = []
    skipped = 0
    for evidence in sample.get("evidences") or []:
        if not isinstance(evidence, dict):
            continue
        document = build_doc_text(evidence)
        if not document:
            skipped += 1
            continue
        pending.append((evidence, format_instruction(INSTRUCTION, query_text, document)))
    return pending, skipped


def text_link_pairs(sample: Dict[str, Any]) -> Tuple[List[Tuple[dict, str]], List[dict], int]:
    target = relation_text(sample.get("cause_aspect"), sample.get("effect_aspect"))
    pending = []
    missing = []
    skipped = 0
    for evidence in sample.get("evidences") or []:
        if not isinstance(evidence, dict):
            continue
        text = " ".join(build_doc_text(evidence).split())
        if not text:
            skipped += 1
            continue
        link = normalize_link(evidence.get("retrieved_link"))
        if not target or not link:
            missing.append(evidence)
            continue
        document = evidence_document("", text, "text_link", link)
        pending.append((evidence, format_instruction(TEXT_LINK_INSTRUCTION, target, document)))
    return pending, missing, skipped


class HiddenWriter:
    def __init__(self, path: str, hidden_size: int):
        self.path = path
        self.hidden_size = hidden_size
        self.count = 0
        self.handle = open(path, "ab+")

    def resume(self, count: int):
        count = max(int(count), 0)
        self.handle.truncate(count * self.hidden_size * np.dtype(np.float16).itemsize)
        self.handle.seek(0, os.SEEK_END)
        self.count = count

    def append(self, hidden: np.ndarray) -> int:
        if hidden.ndim != 2 or hidden.shape[1] != self.hidden_size:
            raise ValueError(f"expected (*, {self.hidden_size}) hidden states, got {hidden.shape}")
        hidden = np.ascontiguousarray(hidden, dtype=np.float16)
        start = self.count
        hidden.tofile(self.handle)
        self.count += hidden.shape[0]
        return start

    def flush(self):
        self.handle.flush()

    def close(self):
        self.handle.close()


def load_done(jsonl_path: str) -> Tuple[Set[str], int]:
    done = set()
    rows = 0
    if not os.path.exists(jsonl_path):
        return done, rows
    with open(jsonl_path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            done.add(record["pair_id"])
            rows += sum(1 for item in record["results"] if item.get("hidden_row") is not None)
    return done, rows


def result_row(evidence: dict, score: Optional[float], yes_prob: Optional[float], hidden_row: Optional[int], missing: bool):
    return {
        "evidence_id": evidence.get("evidence_id"),
        "label": bool(evidence.get("label", False)),
        "score": None if score is None else float(score),
        "yes_prob": None if yes_prob is None else float(yes_prob),
        "hidden_row": hidden_row,
        "missing": missing,
    }


def causal_lm(reranker):
    model = reranker.model
    if hasattr(model, "get_base_model"):
        model = model.get_base_model()
    return model


def encode_prompts(reranker, prompts: List[str]) -> List[List[int]]:
    """Same tokenization as ``Qwen3Reranker.process_inputs``, without padding."""
    raw = reranker.tokenizer(
        prompts,
        padding=False,
        truncation="longest_first",
        return_attention_mask=False,
        max_length=reranker.max_length - len(reranker.prefix_tokens) - len(reranker.suffix_tokens),
    )
    prefix = reranker.prefix_tokens
    suffix = reranker.suffix_tokens
    return [prefix + ids + suffix for ids in raw["input_ids"]]


def pad_ids(reranker, rows: List[List[int]]) -> Dict[str, torch.Tensor]:
    features = [{"input_ids": row} for row in rows]
    inputs = reranker.tokenizer.pad(features, padding=True, return_tensors="pt")
    device = reranker.model.device
    moved = {}
    for key, value in inputs.items():
        if device.type == "cuda":
            value = value.pin_memory()
        moved[key] = value.to(device, non_blocking=device.type == "cuda")
    return moved


def iter_length_batches(lengths: List[int], batch_size: int, max_tokens: int):
    """Group similar lengths so padding stays small and each step fills the GPU."""
    order = sorted(range(len(lengths)), key=lambda index: lengths[index])
    batch: List[int] = []
    max_len = 0
    for index in order:
        length = lengths[index]
        new_max = max(max_len, length)
        padded = (len(batch) + 1) * new_max
        if batch and (len(batch) >= batch_size or padded > max_tokens):
            yield batch
            batch = []
            new_max = length
        batch.append(index)
        max_len = new_max
    if batch:
        yield batch


@torch.inference_mode()
def score_ids(reranker, rows: List[List[int]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Last-token logit only. Full-sequence lm_head is the memory bottleneck."""
    causal = causal_lm(reranker)
    inputs = pad_ids(reranker, rows)
    outputs = causal.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        use_cache=False,
    )
    last = outputs.last_hidden_state[:, -1, :]
    logits = causal.lm_head(last)
    yes = logits[:, reranker.token_true_id]
    no = logits[:, reranker.token_false_id]
    log_probs = torch.nn.functional.log_softmax(torch.stack([no, yes], dim=1), dim=1)
    score = (log_probs[:, 1] - log_probs[:, 0]).float().cpu().numpy()
    yes_prob = log_probs[:, 1].exp().float().cpu().numpy()
    hidden = last.float().cpu().numpy().astype(np.float16)
    return score, yes_prob, hidden


def extract_query(sample: Dict[str, Any], reranker, prompt: str, batch_size: int, max_tokens: int, writer: HiddenWriter):
    if prompt == "listwise":
        pending, skipped = listwise_pairs(sample)
        missing = []
    elif prompt == "text_link":
        pending, missing, skipped = text_link_pairs(sample)
    else:
        raise ValueError(prompt)

    results = [result_row(evidence, 0.0, None, None, True) for evidence in missing]
    if pending:
        encoded = encode_prompts(reranker, [prompt_text for _, prompt_text in pending])
        n = len(encoded)
        scores = np.empty(n, dtype=np.float64)
        yes_probs = np.empty(n, dtype=np.float64)
        hidden = np.empty((n, writer.hidden_size), dtype=np.float16)
        for indexes in iter_length_batches([len(row) for row in encoded], batch_size, max_tokens):
            batch_scores, batch_yes, batch_hidden = score_ids(reranker, [encoded[index] for index in indexes])
            for local, index in enumerate(indexes):
                scores[index] = batch_scores[local]
                yes_probs[index] = batch_yes[local]
                hidden[index] = batch_hidden[local]
        start = writer.append(hidden)
        for offset, (evidence, _) in enumerate(pending):
            results.append(result_row(
                evidence,
                float(scores[offset]),
                float(yes_probs[offset]),
                start + offset,
                False,
            ))
    return {
        "pair_id": sample["pair_id"],
        "results": results,
        "n_skipped_empty": skipped,
        "n_missing": len(missing),
    }


def write_meta(path: str, args, hidden_size: int, n_rows: int):
    meta = {
        "input_path": args.input_path,
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "prompt": args.prompt,
        "max_length": args.max_length,
        "hidden_size": hidden_size,
        "hidden_dtype": "float16",
        "hidden_position": "last_token",
        "score": "log P(yes) - log P(no)",
        "n_rows": n_rows,
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Save frozen reranker logits and last-token hidden states.")
    parser.add_argument("--prompt", choices=["listwise", "text_link"], required=True)
    parser.add_argument("--input_path", default="data/pipeline_output/retrieval/step7_relabel_dataset/revision/train.jsonl")
    parser.add_argument("--model_name", default="model/base_model/Qwen3-Reranker-0.6B")
    parser.add_argument("--adapter_path", required=True)
    parser.add_argument("--output_dir", default="data/pipeline_output/training/revision/fusion/hidden")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--max_tokens", type=int, default=131072)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", default="auto")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    stem = output_stem(args.adapter_path, args.input_path)
    jsonl_path = os.path.join(args.output_dir, f"{stem}.jsonl")
    hidden_path = os.path.join(args.output_dir, f"{stem}.f16")
    meta_path = os.path.join(args.output_dir, f"{stem}.meta.json")

    done, n_rows = load_done(jsonl_path)
    print(f"JSONL: {jsonl_path}")
    print(f"Hidden: {hidden_path}")
    print(f"Already done pair_ids: {len(done)}  hidden rows: {n_rows}")

    reranker = Qwen3Reranker(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        max_length=args.max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
    )
    hidden_size = int(reranker.model.config.hidden_size)
    writer = HiddenWriter(hidden_path, hidden_size)
    writer.resume(n_rows)
    write_meta(meta_path, args, hidden_size, writer.count)

    total = sum(1 for _ in open(args.input_path, encoding="utf-8"))
    written = 0
    with open(jsonl_path, "a", encoding="utf-8") as handle:
        for sample in tqdm(iter_jsonl(args.input_path), total=total, desc=args.prompt):
            if sample["pair_id"] in done:
                continue
            record = extract_query(sample, reranker, args.prompt, args.batch_size, args.max_tokens, writer)
            writer.flush()
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            if written % 20 == 0:
                write_meta(meta_path, args, hidden_size, writer.count)
                print(f"written={written} hidden_rows={writer.count}")

    write_meta(meta_path, args, hidden_size, writer.count)
    writer.close()
    print(f"Done. new queries={written} hidden_rows={writer.count}")
    print(f"Meta: {meta_path}")


if __name__ == "__main__":
    main()
