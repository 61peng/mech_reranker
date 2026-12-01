"""
Build per-evidence embeddings for the revision test set.

Defaults target:
  input : data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl
  output: data/pipeline_output/retrieval/step6_false_negtive/test/revision/
            evidence_embeddings.npy
            evidence_meta.jsonl
            all_tentative_neg_max_pos_sim.jsonl  (if --compute_neg_sim)
            build_manifest.json

Lookup key for downstream annotate is (pair_id, evidence_id). evidence_id is
taken from the JSON field, falling back to list index so it stays aligned with
the current candidate list (0..N-1), not a stale draft top200 slot.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(records: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def get_evidence_text(ev: Dict[str, Any]) -> str:
    text = ev.get("statement", None)
    if text is None or not str(text).strip():
        text = ev.get("original_context", "")
    return str(text).strip()


def normalize_label(x) -> bool:
    if isinstance(x, bool):
        return bool(x)
    if isinstance(x, int):
        return bool(x)
    if isinstance(x, str):
        return x.lower() in {"true", "1", "yes", "positive"}
    return bool(x)


def build_evidence_instruction(text: str) -> str:
    return (
        "Represent this materials-science mechanism evidence for semantic matching: "
        + text
    )


def mean_pooling(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts


@torch.no_grad()
def encode_texts(
    texts: List[str],
    tokenizer,
    model,
    device: str,
    batch_size: int = 32,
    max_length: int = 512,
) -> np.ndarray:
    all_embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding evidences"):
        batch_texts = texts[i : i + batch_size]
        batch = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        emb = mean_pooling(outputs.last_hidden_state, batch["attention_mask"])
        emb = F.normalize(emb, p=2, dim=1)
        all_embeddings.append(emb.cpu().numpy().astype(np.float32))

    return np.concatenate(all_embeddings, axis=0)


def compute_all_neg_max_pos_sim(
    embs: np.ndarray, meta: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Per tentative-neg: max cosine to same-query positives. Annotate-compatible keys."""
    by_row: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for m in meta:
        by_row[int(m["row_idx"])].append(m)

    out: List[Dict[str, Any]] = []
    for row_idx, items in tqdm(sorted(by_row.items()), desc="Neg→pos max sim"):
        pos_items = [x for x in items if int(x["label"]) == 1]
        neg_items = [x for x in items if int(x["label"]) == 0]
        if not pos_items or not neg_items:
            continue

        pos_idx = [int(x["global_idx"]) for x in pos_items]
        neg_idx = [int(x["global_idx"]) for x in neg_items]
        sim = embs[neg_idx] @ embs[pos_idx].T
        max_sims = sim.max(axis=1)
        max_pos_off = sim.argmax(axis=1)

        for i, neg in enumerate(neg_items):
            matched = pos_items[int(max_pos_off[i])]
            score = float(max_sims[i])
            out.append(
                {
                    "row_idx": row_idx,
                    "pair_id": neg.get("pair_id"),
                    "journal": neg.get("journal"),
                    "query_doi": neg.get("query_doi"),
                    "query_link": neg.get("query_link"),
                    "ev_idx": int(neg["ev_idx"]),
                    "evidence_id": int(neg["evidence_id"]),
                    "max_pos_similarity": score,
                    "meets_paper_threshold_0.99": score >= 0.99,
                    "matched_pos_ev_idx": int(matched["ev_idx"]),
                    "matched_pos_evidence_id": int(matched["evidence_id"]),
                    "retrieved_rank": neg.get("retrieved_rank"),
                    "retrieved_score": neg.get("retrieved_score"),
                    "retrieved_pair_id": neg.get("retrieved_pair_id"),
                    "retrieved_doi": neg.get("retrieved_doi"),
                    "retrieved_link": neg.get("retrieved_link"),
                }
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed revision test evidences for FN auto-relabel."
    )
    parser.add_argument(
        "--input_path",
        type=str,
        default="data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="model/base_model/Qwen3-Embedding-8B",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/pipeline_output/retrieval/step6_false_negtive/test/revision",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--cuda_visible_devices",
        type=str,
        default=None,
        help="Optional, e.g. '0' or '2'. Applied before model load.",
    )
    parser.add_argument(
        "--compute_neg_sim",
        action="store_true",
        help="Also write all_tentative_neg_max_pos_sim.jsonl for annotate --neg_sim_path.",
    )
    parser.add_argument(
        "--skip_encode_if_exists",
        action="store_true",
        help="Reuse existing evidence_embeddings.npy + evidence_meta.jsonl if present.",
    )
    args = parser.parse_args()

    if args.cuda_visible_devices is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    os.makedirs(args.output_dir, exist_ok=True)
    emb_path = os.path.join(args.output_dir, "evidence_embeddings.npy")
    meta_path = os.path.join(args.output_dir, "evidence_meta.jsonl")
    neg_sim_path = os.path.join(args.output_dir, "all_tentative_neg_max_pos_sim.jsonl")
    manifest_path = os.path.join(args.output_dir, "build_manifest.json")

    if args.skip_encode_if_exists and os.path.isfile(emb_path) and os.path.isfile(meta_path):
        print(f"Reusing existing embeddings: {emb_path}")
        embs = np.load(emb_path)
        meta = load_jsonl(meta_path)
        assert len(meta) == embs.shape[0], (
            f"meta {len(meta)} != emb rows {embs.shape[0]}"
        )
    else:
        rows = load_jsonl(args.input_path)
        meta: List[Dict[str, Any]] = []
        texts_for_embedding: List[str] = []
        n_skip_empty = 0
        global_idx = 0

        for row_idx, row in enumerate(rows):
            pair_id = row.get("pair_id", f"row_{row_idx}")
            pair_text = (row.get("pair_text") or "").strip()
            journal = row.get("journal")
            query_doi = row.get("doi")
            query_link = row.get("link")
            evidences = row.get("evidences") or []

            for ev_idx, ev in enumerate(evidences):
                ev_text = get_evidence_text(ev)
                if not ev_text:
                    n_skip_empty += 1
                    continue

                raw_eid = ev.get("evidence_id", None)
                try:
                    evidence_id = int(raw_eid) if raw_eid is not None else int(ev_idx)
                except Exception:
                    evidence_id = int(ev_idx)

                label = int(normalize_label(ev.get("label", False)))
                record = {
                    "global_idx": global_idx,
                    "row_idx": row_idx,
                    "pair_id": pair_id,
                    "pair_text": pair_text,
                    "journal": journal,
                    "query_doi": query_doi,
                    "query_link": query_link,
                    "ev_idx": ev_idx,
                    "evidence_id": evidence_id,
                    "retrieved_pair_id": ev.get("retrieved_pair_id"),
                    "retrieved_doi": ev.get("retrieved_doi"),
                    "retrieved_link": ev.get("retrieved_link"),
                    "retrieved_rank": ev.get("retrieved_rank"),
                    "retrieved_score": ev.get("retrieved_score"),
                    "type": ev.get("type"),
                    "label": label,
                    "text": ev_text,
                }
                meta.append(record)
                texts_for_embedding.append(build_evidence_instruction(ev_text))
                global_idx += 1

        print(f"Loaded query rows: {len(rows)}")
        print(f"Total evidence items to embed: {len(meta)} (skipped empty: {n_skip_empty})")

        print(f"Loading model: {args.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name, trust_remote_code=True
        )
        model = AutoModel.from_pretrained(
            args.model_name, trust_remote_code=True
        ).to(args.device)
        model.eval()

        embs = encode_texts(
            texts_for_embedding,
            tokenizer=tokenizer,
            model=model,
            device=args.device,
            batch_size=args.batch_size,
            max_length=args.max_length,
        )
        assert embs.shape[0] == len(meta)

        np.save(emb_path, embs)
        save_jsonl(meta, meta_path)
        print(f"Saved embeddings to: {emb_path}  shape={embs.shape}")
        print(f"Saved metadata to:   {meta_path}")

    n_pos = sum(1 for m in meta if int(m["label"]) == 1)
    n_neg = len(meta) - n_pos
    neg_sim_records: Optional[List[Dict[str, Any]]] = None
    if args.compute_neg_sim:
        neg_sim_records = compute_all_neg_max_pos_sim(embs, meta)
        save_jsonl(neg_sim_records, neg_sim_path)
        n_ge = sum(1 for r in neg_sim_records if r["meets_paper_threshold_0.99"])
        print(f"Saved neg max-pos sim to: {neg_sim_path}")
        print(f"  negatives scored: {len(neg_sim_records)}  (>=0.99: {n_ge})")

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_path": args.input_path,
        "model_name": args.model_name,
        "output_dir": args.output_dir,
        "n_meta": len(meta),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "emb_shape": list(embs.shape),
        "embedding_path": emb_path,
        "meta_path": meta_path,
        "neg_sim_path": neg_sim_path if args.compute_neg_sim else None,
        "n_neg_sim": len(neg_sim_records) if neg_sim_records is not None else None,
        "index_key": "(pair_id, evidence_id) from CURRENT test.jsonl list",
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Saved manifest to: {manifest_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
