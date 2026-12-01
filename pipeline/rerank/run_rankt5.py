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

from pipeline.rerank.run_monot5 import encode_t5_pair, pad_batch, parse_dtype, query_body


# Official RankT5 encoder-decoder (Zhuang et al., SIGIR 2023).
# Input has no "Relevant:" postfix. The score is the raw logit of <extra_id_10>
# at the first decoder step, not a softmax probability.
TARGET_TOKEN = "<extra_id_10>"


class RankT5Reranker:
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
        if TARGET_TOKEN not in vocab:
            raise KeyError("RankT5 tokenizer is missing <extra_id_10>.")
        self.target_token_id = vocab[TARGET_TOKEN]

        limit = int(getattr(self.model.config, "n_positions", 512) or 512)
        if max_length > limit:
            print(f"Clamping max_length {max_length} to T5 length {limit}")
            max_length = limit
        self.max_length = max_length
        print(
            f"RankT5 target: {TARGET_TOKEN}={self.target_token_id}; "
            f"max_length={self.max_length}"
        )

    @torch.inference_mode()
    def compute_scores(self, body: str, documents: List[str]) -> List[float]:
        if not documents:
            return []
        sequences = [
            encode_t5_pair(self.tokenizer, body, doc, "", self.max_length)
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
        return logits[:, self.target_token_id].float().tolist()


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
    reranker: RankT5Reranker,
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
    parser.add_argument("--model_name", type=str, default="model/base_model/RankT5-base")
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
    print("Score: RankT5 <extra_id_10> logit")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = RankT5Reranker(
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
