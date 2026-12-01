import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)

import json
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


# Official monoT5 template (Nogueira et al.; pygaggle / Castorini).
# Score is P(▁true) after a two-way softmax with ▁false, from the first decoder step.
TOKEN_TRUE = "▁true"
TOKEN_FALSE = "▁false"
SUFFIX = " Relevant:"


def parse_dtype(dtype: str):
    dtype = dtype.lower()
    if dtype in ("float16", "fp16"):
        return torch.float16
    if dtype in ("bfloat16", "bf16"):
        return torch.bfloat16
    if dtype in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def query_body(instruction: str, query: str) -> str:
    query = (query or "").strip()
    instruction = (instruction or "").strip()
    if instruction:
        return f"{instruction}\n\n{query}".strip()
    return query


def encode_t5_pair(tokenizer, body: str, document: str, suffix: str, max_length: int) -> List[int]:
    """Truncate the document only, so the Query/Document template and suffix stay intact."""
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False) if suffix else []
    eos_id = tokenizer.eos_token_id
    if eos_id is None:
        raise ValueError("T5 tokenizer has no eos token.")
    overhead = len(suffix_ids) + 1

    prefix_ids = tokenizer.encode(f"Query: {body} Document: ", add_special_tokens=False)
    if len(prefix_ids) + overhead > max_length:
        head = tokenizer.encode("Query: ", add_special_tokens=False)
        tail = tokenizer.encode(" Document: ", add_special_tokens=False)
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        keep = max_length - overhead - len(head) - len(tail)
        prefix_ids = head + body_ids[:max(keep, 0)] + tail
        if len(prefix_ids) + overhead > max_length:
            raise ValueError(
                f"max_length={max_length} is too small for the monoT5 template."
            )

    doc_budget = max_length - len(prefix_ids) - overhead
    if doc_budget <= 0:
        doc_ids = []
    else:
        doc_ids = tokenizer.encode(
            document,
            add_special_tokens=False,
            truncation=True,
            max_length=doc_budget,
        )
    return prefix_ids + doc_ids + suffix_ids + [eos_id]


def pad_batch(sequences: List[List[int]], pad_id: int):
    width = max(len(seq) for seq in sequences)
    input_ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, seq in enumerate(sequences):
        input_ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :len(seq)] = 1
    return input_ids, attention_mask


class MonoT5Reranker:
    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        torch_dtype = parse_dtype(dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
        ).eval()
        self.model.config.use_cache = False

        vocab = self.tokenizer.get_vocab()
        if TOKEN_TRUE not in vocab or TOKEN_FALSE not in vocab:
            raise KeyError("monoT5 tokenizer is missing ▁true / ▁false.")
        self.token_true_id = vocab[TOKEN_TRUE]
        self.token_false_id = vocab[TOKEN_FALSE]

        limit = int(getattr(self.model.config, "n_positions", 512) or 512)
        if max_length > limit:
            print(f"Clamping max_length {max_length} to T5 length {limit}")
            max_length = limit
        self.max_length = max_length
        print(
            f"monoT5 tokens: ▁true={self.token_true_id}, ▁false={self.token_false_id}; "
            f"max_length={self.max_length}"
        )

    @torch.inference_mode()
    def compute_scores(self, body: str, documents: List[str]) -> List[float]:
        if not documents:
            return []
        sequences = [
            encode_t5_pair(self.tokenizer, body, doc, SUFFIX, self.max_length)
            for doc in documents
        ]
        input_ids, attention_mask = pad_batch(sequences, self.tokenizer.pad_token_id)
        input_ids = input_ids.to(self.model.device)
        attention_mask = attention_mask.to(self.model.device)
        decoder_input_ids = torch.full(
            (input_ids.size(0), 1),
            self.model.config.decoder_start_token_id,
            dtype=torch.long,
            device=input_ids.device,
        )
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
        ).logits[:, 0, :]
        pair_logits = logits[:, [self.token_false_id, self.token_true_id]]
        return torch.softmax(pair_logits, dim=-1)[:, 1].float().tolist()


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


def batched(lst: List[Any], batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: MonoT5Reranker,
    instruction: str,
    batch_size: int,
) -> Dict[str, Any]:
    body = query_body(instruction, build_query_text(sample))
    valid_items = []
    for ev in sample.get("evidences", []):
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {"pair_id": sample["pair_id"], "results": []}
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    scored = []
    for chunk in batched(valid_items, batch_size):
        documents = [doc_text for _, doc_text in chunk]
        scores = reranker.compute_scores(body, documents)
        if len(scores) != len(chunk):
            raise RuntimeError(
                f"Score count mismatch for pair_id={sample.get('pair_id')}: "
                f"got {len(scores)} scores for {len(chunk)} documents."
            )
        for (ev, _), score in zip(chunk, scores):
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
    parser.add_argument("--model_name", type=str, default="model/base_model/monot5-base-msmarco")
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
    print(f"Instruction: {args.instruction}")
    print("Score: monoT5 P(true) vs P(false)")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = MonoT5Reranker(
        model_name=args.model_name,
        max_length=args.max_length,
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
            result = rerank_one_sample(
                sample=sample,
                reranker=reranker,
                instruction=args.instruction,
                batch_size=args.batch_size,
            )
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
