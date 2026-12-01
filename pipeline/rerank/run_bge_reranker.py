import os
import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils.build_prompt import (
    INSTRUCTION,
    BGE_PAIRWISE_PROMPT,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


def last_logit_pool(logits: torch.Tensor,
                    attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return logits[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = logits.shape[0]
        return torch.stack([logits[i, sequence_lengths[i]] for i in range(batch_size)], dim=0)


def get_inputs(pairs, tokenizer, prompt=None, max_length=DEFAULT_RERANK_MAX_LENGTH):
    if prompt is None:
        prompt = BGE_PAIRWISE_PROMPT

    sep = "\n"
    prompt_inputs = tokenizer(prompt, return_tensors=None, add_special_tokens=False)["input_ids"]
    sep_inputs = tokenizer(sep, return_tensors=None, add_special_tokens=False)["input_ids"]

    # Reserve trailing "\n" + prompt so the final sequence stays within max_length.
    content_length = max_length - len(sep_inputs) - len(prompt_inputs)
    if content_length <= 0:
        raise ValueError("max_length is too small for the prompt")

    inputs = []
    query_lengths = []
    prompt_lengths = []

    for query, passage in pairs:
        query_inputs = tokenizer(
            f"A: {query}",
            return_tensors=None,
            add_special_tokens=False,
            max_length=content_length * 3 // 4,
            truncation=True,
        )
        passage_inputs = tokenizer(
            f"B: {passage}",
            return_tensors=None,
            add_special_tokens=False,
            max_length=content_length,
            truncation=True,
        )

        item = tokenizer.prepare_for_model(
            [tokenizer.bos_token_id] + query_inputs["input_ids"],
            sep_inputs + passage_inputs["input_ids"],
            truncation="only_second",
            max_length=content_length,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
            add_special_tokens=False,
        )
        item["input_ids"] = item["input_ids"] + sep_inputs + prompt_inputs
        item["attention_mask"] = [1] * len(item["input_ids"])

        inputs.append(item)
        query_lengths.append(len([tokenizer.bos_token_id] + query_inputs["input_ids"] + sep_inputs))
        prompt_lengths.append(len(sep_inputs + prompt_inputs))

    return tokenizer.pad(
        inputs,
        padding=True,
        max_length=max_length,
        pad_to_multiple_of=8,
        return_tensors="pt",
    ), query_lengths, prompt_lengths


class BGEGemma2LightweightReranker:
    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = self._parse_dtype(dtype)

        # Prefer local model files so hub remote-code cannot overwrite our
        # transformers-compat patch in gemma_model.py.
        local_only = os.path.isdir(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=local_only,
        )
        self.tokenizer.padding_side = "right"

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            local_files_only=local_only,
            torch_dtype=self.dtype if self.device == "cuda" else torch.float32,
        ).to(self.device).eval()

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

    @torch.no_grad()
    def compute_scores(
        self,
        query: str,
        documents: List[str],
        cutoff_layers: List[int],
        compress_ratio: int,
        compress_layer: List[int],
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        prompt: str = BGE_PAIRWISE_PROMPT,
    ) -> List[float]:
        if not documents:
            return []

        pairs = [[query, doc] for doc in documents]
        inputs, query_lengths, prompt_lengths = get_inputs(
            pairs=pairs,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_length=max_length,
        )
        inputs = inputs.to(self.model.device)

        outputs = self.model(
            **inputs,
            return_dict=True,
            cutoff_layers=cutoff_layers,
            compress_ratio=compress_ratio,
            compress_layer=compress_layer,
            query_lengths=query_lengths,
            prompt_lengths=prompt_lengths,
        )

        # Use output from a single cutoff layer
        pooled_scores = last_logit_pool(outputs.logits[0], outputs.attention_masks[0])
        scores = pooled_scores.detach().cpu().float().tolist()

        # Ensure return type is list[float]
        if isinstance(scores, float):
            scores = [scores]

        return [float(x) for x in scores]

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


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
                x = json.loads(line)
                done.add(x["pair_id"])
            except Exception:
                continue
    return done


def parse_int_list(x: str) -> List[int]:
    if not x:
        return []
    return [int(i.strip()) for i in x.split(",") if i.strip()]


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: BGEGemma2LightweightReranker,
    instruction: str,
    cutoff_layers: List[int],
    compress_ratio: int,
    compress_layer: List[int],
    max_length: int,
    prompt: str,
    batch_size: int = DEFAULT_RERANK_BATCH_SIZE,
) -> Dict[str, Any]:
    raw_query_text = build_query_text(sample)
    query_text = f"{instruction}\n\n{raw_query_text}".strip()

    evidences = sample.get("evidences", [])

    valid_items = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    scored = []
    for start in range(0, len(valid_items), batch_size):
        chunk = valid_items[start : start + batch_size]
        documents = [doc_text for _, doc_text in chunk]
        scores = reranker.compute_scores(
            query=query_text,
            documents=documents,
            cutoff_layers=cutoff_layers,
            compress_ratio=compress_ratio,
            compress_layer=compress_layer,
            max_length=max_length,
            prompt=prompt,
        )
        if len(scores) != len(chunk):
            raise RuntimeError(
                f"Score count mismatch for pair_id={sample.get('pair_id')}: "
                f"got {len(scores)} scores for {len(chunk)} documents "
                f"(batch start={start}, batch_size={batch_size})"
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

    return {
        "pair_id": sample["pair_id"],
        "results": scored
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default=DEFAULT_RERANK_TEST_PATH)
    parser.add_argument(
        "--model_name",
        type=str,
        default="model/base_model/bge-reranker-v2.5-gemma2-lightweight",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_RERANK_MAX_LENGTH,
        help="Total token budget including trailing sep+prompt (same reported cap as Qwen).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_RERANK_BATCH_SIZE,
        help="Number of evidences scored per forward pass (Qwen default is 4).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"]
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--instruction",
        type=str,
        default=INSTRUCTION,
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default=BGE_PAIRWISE_PROMPT,
    )
    parser.add_argument("--cutoff_layers", type=str, default="28")
    parser.add_argument("--compress_ratio", type=int, default=2)
    parser.add_argument("--compress_layer", type=str, default="24,40")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RERANK_OUTPUT_DIR)
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    cutoff_layers = parse_int_list(args.cutoff_layers)
    compress_layer = parse_int_list(args.compress_layer)

    os.makedirs(args.output_dir, exist_ok=True)

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name.rstrip("/").split("/")[-1]
    print(f"Model file name for output: {model_file_name}")
    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_file_name}.jsonl")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = BGEGemma2LightweightReranker(
        model_name=args.model_name,
        dtype=args.dtype,
        device=args.device,
    )

    total = 0
    skipped = 0
    written = 0

    with open(args.input_path, "r", encoding="utf-8") as f:
        total_samples = sum(1 for _ in f)

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(args.input_path), desc="Reranking", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                reranker=reranker,
                instruction=args.instruction,
                cutoff_layers=cutoff_layers,
                compress_ratio=args.compress_ratio,
                compress_layer=compress_layer,
                max_length=args.max_length,
                prompt=args.prompt,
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