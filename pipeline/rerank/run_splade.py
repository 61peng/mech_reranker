import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)

import json
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
from tqdm import tqdm
from sentence_transformers import SparseEncoder

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


# naver/splade-v3: MLM logits -> log(1 + ReLU) -> max pool, then a dot product.
# The checkpoint prompts are empty. Maximum sequence length is 512.
NATIVE_MAX_LENGTH = 512


def parse_dtype(dtype: str):
    dtype = dtype.lower()
    if dtype in ("float16", "fp16"):
        return torch.float16
    if dtype in ("bfloat16", "bf16"):
        return torch.bfloat16
    if dtype in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def resolve_device(device_map: str) -> str:
    if device_map == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_map


class SpladeReranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.device = resolve_device(device_map)
        self.batch_size = batch_size
        if max_length > NATIVE_MAX_LENGTH:
            print(f"Clamping max_length {max_length} to {NATIVE_MAX_LENGTH}")
            max_length = NATIVE_MAX_LENGTH
        self.max_length = max_length

        self.model = SparseEncoder(
            model_name,
            device=self.device,
            local_files_only=True,
            model_kwargs={"torch_dtype": parse_dtype(dtype)},
        )
        self.model.max_seq_length = self.max_length
        if self.model.similarity_fn_name != "dot":
            raise RuntimeError(
                f"Expected SPLADE dot-product similarity, got {self.model.similarity_fn_name}"
            )
        prompts = dict(self.model.prompts or {})
        print(
            f"SPLADE max_length={self.max_length}, similarity=dot, "
            f"prompts={prompts}"
        )

    def _encode(self, texts: List[str], kind: str) -> torch.Tensor:
        encode = self.model.encode_query if kind == "query" else self.model.encode_document
        vectors = encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_tensor=True,
            convert_to_sparse_tensor=False,
        )
        if vectors.dim() == 1:
            vectors = vectors.unsqueeze(0)
        return vectors.float()

    def score(self, query: str, documents: List[str]) -> List[float]:
        if not documents:
            return []
        query_emb = self._encode([query], "query")
        doc_emb = self._encode(documents, "document")
        scores = self.model.similarity(query_emb, doc_emb)
        return scores.squeeze(0).detach().cpu().tolist()


def iter_jsonl(path: str) -> Iterable[Dict[str, Any]]:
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
                done.add(json.loads(line)["pair_id"])
            except Exception:
                continue
    return done


def rerank_one_sample(sample: Dict[str, Any], reranker: SpladeReranker) -> Dict[str, Any]:
    query = build_query_text(sample)
    valid_items = []
    for ev in sample.get("evidences", []):
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {"pair_id": sample["pair_id"], "results": []}

    documents = [doc_text for _, doc_text in valid_items]
    scores = reranker.score(query, documents)
    if len(scores) != len(valid_items):
        raise RuntimeError(
            f"Score count mismatch for pair_id={sample.get('pair_id')}: "
            f"got {len(scores)} scores for {len(valid_items)} documents."
        )

    scored = []
    for (ev, _), score in zip(valid_items, scores):
        scored.append({
            "evidence_id": ev["evidence_id"],
            "score": float(score),
            "label": bool(ev.get("label", False)),
        })
    scored.sort(key=lambda x: x["score"], reverse=True)
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank
    return {"pair_id": sample["pair_id"], "results": scored}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument("--model_name", type=str, default="model/base_model/splade-v3")
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--instruction", type=str, default=INSTRUCTION)
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RERANK_OUTPUT_DIR)
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name.rstrip("/").split("/")[-1]
    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_file_name}.jsonl")

    print(f"Input path: {args.input_path}")
    print(f"Model: {args.model_name}")
    print(f"Model file name for output: {model_file_name}")
    print(f"Max length: {args.max_length}")
    print(f"Batch size: {args.batch_size}")
    print(
        "Instruction: not applied. splade-v3 query and document prompts are empty; "
        f"ignored text was: {args.instruction}"
    )
    print("Score: sparse dot product")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = SpladeReranker(
        model_name=args.model_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        dtype=args.dtype,
        device_map=args.device_map,
    )

    total = 0
    skipped = 0
    written = 0
    with open(args.input_path, "r", encoding="utf-8") as f:
        total_samples = sum(1 for _ in f)

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(args.input_path), desc="Reranking", total=total_samples):
            total += 1
            if sample["pair_id"] in done_pair_ids:
                skipped += 1
                continue
            result = rerank_one_sample(sample, reranker)
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1
            if written % args.save_every == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")
        fout.flush()
        os.fsync(fout.fileno())

    print(f"Done. total={total}, skipped={skipped}, written={written}")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()
