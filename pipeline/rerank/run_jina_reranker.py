import os
import json
import argparse
from typing import List, Dict, Any, Set, Iterable

import torch
from tqdm import tqdm
from transformers import AutoModel

import sys
# Add project root to path for imports
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)




class JinaReranker:
    def __init__(
        self,
        model_name: str,
        dtype: str = "bfloat16",
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = self._parse_dtype(dtype)

        # Must use AutoModel, not AutoModelForSequenceClassification
        self.model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=self.dtype if self.device == "cuda" else torch.float32,
            trust_remote_code=True,
        )

        # Some custom models may not support rerank after .to(), but most do
        if hasattr(self.model, "to"):
            self.model = self.model.to(self.device)

        if hasattr(self.model, "eval"):
            self.model.eval()

        # Score with the model's own cosine relevance, passing instruction through
        # its <instruct> slot. rerank() hardcodes instruction=None and uses
        # max_query_length=512 / max_doc_length=2048.
        if not hasattr(self.model, "_compute_single_batch"):
            raise RuntimeError(
                f"Model loaded as {type(self.model).__name__} has no _compute_single_batch(). "
                "Load jina-reranker-v3 with AutoModel(..., trust_remote_code=True)."
            )
        self.model._ensure_tokenizer()
        formatter_module = __import__(
            self.model.__class__.__module__,
            fromlist=["format_docs_prompts_func"],
        )
        self._format_prompt = formatter_module.format_docs_prompts_func
        self.n_doc_truncated = 0
        self.n_evidences_scored = 0

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ["float16", "fp16"]:
            return torch.float16
        if dtype in ["bfloat16", "bf16"]:
            return torch.bfloat16
        if dtype in ["float32", "fp32"]:
            return torch.float32
        if dtype == "auto":
            return "auto"
        raise ValueError(f"Unsupported dtype: {dtype}")

    def _prompt_length(self, query: str, documents: List[str], instruction: str) -> int:
        text = self._format_prompt(
            query,
            documents,
            instruction=instruction,
            special_tokens=self.model.special_tokens,
            no_thinking=True,
        )
        return len(self.model._tokenizer.encode(text, add_special_tokens=False))

    def _fit_documents(
        self,
        query: str,
        documents: List[str],
        instruction: str,
        max_length: int,
    ) -> List[str]:
        """Truncate documents only so the packed Jina prompt stays within max_length."""
        if self._prompt_length(query, documents, instruction) <= max_length:
            return documents

        tokenizer = self.model._tokenizer
        doc_ids = [tokenizer.encode(doc, add_special_tokens=False) for doc in documents]
        if self._prompt_length(query, [""] * len(documents), instruction) > max_length:
            raise ValueError(
                f"Jina instruction+query+template already exceeds max_length={max_length}."
            )

        lo, hi = 0, max(len(ids) for ids in doc_ids)
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            pieces = [
                tokenizer.decode(ids[:mid], skip_special_tokens=True) for ids in doc_ids
            ]
            if self._prompt_length(query, pieces, instruction) <= max_length:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        fitted = [
            tokenizer.decode(ids[:best], skip_special_tokens=True) for ids in doc_ids
        ]
        fitted_len = self._prompt_length(query, fitted, instruction)
        if fitted_len > max_length:
            raise ValueError(
                f"Jina prompt has {fitted_len} tokens after document truncation; "
                f"max_length={max_length}"
            )
        self.n_doc_truncated += sum(
            1 for ids in doc_ids if len(ids) > best
        )
        return fitted

    @torch.no_grad()
    def compute_scores(
        self,
        query: str,
        documents: List[str],
        instruction: str,
        max_length: int,
    ) -> List[float]:
        """
        Jina relevance scores in input order.
        One forward contains this chunk; the score is the model's cosine
        similarity, not a yes/no probability.
        """
        if not documents:
            return []

        documents = self._fit_documents(query, documents, instruction, max_length)
        outputs = self.model._compute_single_batch(
            query,
            documents,
            instruction=instruction,
        )
        scores = outputs.scores.detach().float().view(-1).cpu().tolist()
        if len(scores) != len(documents):
            raise ValueError(
                f"Got {len(scores)} Jina scores for {len(documents)} documents."
            )
        self.n_evidences_scored += len(documents)
        return [float(score) for score in scores]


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


def batched(lst: List[Any], batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: JinaReranker,
    instruction: str,
    max_length: int,
    batch_size: int,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)

    evidences = sample.get("evidences", [])

    # Filter out empty evidence texts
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

    scored = []
    for chunk in batched(valid_items, batch_size):
        documents = [doc_text for _, doc_text in chunk]
        scores = reranker.compute_scores(
            query=query_text,
            documents=documents,
            instruction=instruction,
            max_length=max_length,
        )
        if len(scores) != len(chunk):
            raise ValueError(
                f"Batch score mismatch: got {len(scores)} scores for {len(chunk)} documents."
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
    parser.add_argument("--model_name", type=str, default="model/base_model/jina-reranker-v3")
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"]
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--instruction",
        type=str,
        default=INSTRUCTION,
    )
    parser.add_argument("--output_dir", type=str, default=DEFAULT_RERANK_OUTPUT_DIR)
    parser.add_argument("--save_every", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    model_file_name = args.model_name.rstrip("/").split("/")[-1]
    print(f"Input path: {args.input_path}")
    print(f"Model file name for output: {model_file_name}")
    print(f"Max length: {args.max_length} (packed prompt; document-only truncation; query and <instruct> kept)")
    print(f"Batch size: {args.batch_size}")
    print(f"Instruction: {args.instruction}")
    print("Score: Jina cosine relevance_score")

    output_path = os.path.join(args.output_dir, f"{input_file_name}_{model_file_name}.jsonl")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = JinaReranker(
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
                max_length=args.max_length,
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
    print(
        f"Documents truncated to fit {args.max_length}: "
        f"{reranker.n_doc_truncated}/{reranker.n_evidences_scored}"
    )
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    main()