import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)

import importlib.util
import json
import argparse
import types
from typing import List, Dict, Any, Set, Iterable

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


# Official retrieval settings. The shared task instruction is appended on the
# query side only; documents never receive it.
PROFILES = {
    "e5-large-v2": {
        "pooling": "mean",
        "query_prefix": "query: ",
        "doc_prefix": "passage: ",
        "max_length": 512,
        "trust_remote_code": False,
    },
    "bge-large-en-v1.5": {
        "pooling": "cls",
        "query_prefix": "Represent this sentence for searching relevant passages: ",
        "doc_prefix": "",
        "max_length": 512,
        "trust_remote_code": False,
    },
    "gte-large-en-v1.5": {
        "pooling": "cls",
        "query_prefix": "",
        "doc_prefix": "",
        "max_length": 8192,
        "trust_remote_code": False,
        # Checkpoint auto_map points at Alibaba-NLP/new-impl. Load that code locally.
        "code_dir": os.path.join(project_root, "model", "base_model", "new-impl"),
    },
}


def load_local_class(code_dir: str, module_name: str, class_name: str):
    """Load a class from a local package directory, including hyphenated names."""
    if not os.path.isdir(code_dir):
        raise FileNotFoundError(f"Local model code not found: {code_dir}")
    pkg_name = "local_model_code_" + os.path.basename(code_dir).replace("-", "_")
    if pkg_name not in sys.modules:
        package = types.ModuleType(pkg_name)
        package.__path__ = [code_dir]
        package.__package__ = pkg_name
        sys.modules[pkg_name] = package
    full_name = f"{pkg_name}.{module_name}"
    if full_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            full_name, os.path.join(code_dir, f"{module_name}.py")
        )
        module = importlib.util.module_from_spec(spec)
        module.__package__ = pkg_name
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
    return getattr(sys.modules[full_name], class_name)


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


def profile_for(model_name: str) -> dict:
    key = model_name.rstrip("/").split("/")[-1]
    if key not in PROFILES:
        known = ", ".join(PROFILES)
        raise ValueError(f"Unsupported embedder {key}. Expected one of: {known}")
    return PROFILES[key]


def restore_gte_buffers(model) -> None:
    """transformers 5 drops non-persistent buffers while loading this checkpoint."""
    embeddings = model.embeddings
    config = model.config
    embeddings.register_buffer(
        "position_ids",
        torch.arange(config.max_position_embeddings),
        persistent=False,
    )
    embeddings._init_rope(config)


def format_side(prefix: str, instruction: str, text: str, with_instruction: bool) -> str:
    body = (text or "").strip()
    if with_instruction and instruction:
        body = f"{instruction.strip()}\n\n{body}".strip()
    return f"{prefix}{body}"


class DenseEmbedder:
    def __init__(
        self,
        model_name: str,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        self.profile = profile_for(model_name)
        self.device = resolve_device(device_map)
        limit = int(self.profile["max_length"])
        if max_length > limit:
            print(f"Clamping max_length {max_length} to {limit}")
            max_length = limit
        self.max_length = max_length

        # The job environment is transformers 4.51, which takes torch_dtype.
        load_kwargs = {"torch_dtype": parse_dtype(dtype)}
        code_dir = self.profile.get("code_dir")
        if code_dir:
            config_cls = load_local_class(code_dir, "configuration", "NewConfig")
            model_cls = load_local_class(code_dir, "modeling", "NewModel")
            config = config_cls.from_pretrained(model_name)
            # Pass config so AutoTokenizer does not follow config.auto_map to the Hub.
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, config=config)
            self.model = model_cls.from_pretrained(model_name, config=config, **load_kwargs)
            restore_gte_buffers(self.model)
            print(f"Loaded local model code from {code_dir}")
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=self.profile["trust_remote_code"],
                **load_kwargs,
            )
        self.model = self.model.to(self.device).eval()
        print(
            f"Embedder pooling={self.profile['pooling']}, max_length={self.max_length}, "
            f"query_prefix={self.profile['query_prefix']!r}, doc_prefix={self.profile['doc_prefix']!r}"
        )

    @torch.inference_mode()
    def encode(self, texts: List[str]) -> torch.Tensor:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = {key: value.to(self.device) for key, value in batch.items()}
        hidden = self.model(**batch).last_hidden_state
        if self.profile["pooling"] == "cls":
            embeddings = hidden[:, 0]
        elif self.profile["pooling"] == "mean":
            mask = batch["attention_mask"]
            hidden = hidden.masked_fill(~mask[..., None].bool(), 0.0)
            embeddings = hidden.sum(dim=1) / mask.sum(dim=1).clamp(min=1)[..., None]
        else:
            raise ValueError(f"Unknown pooling {self.profile['pooling']}")
        return F.normalize(embeddings.float(), p=2, dim=-1)

    def score(self, query: str, documents: List[str], instruction: str) -> List[float]:
        if not documents:
            return []
        query_text = format_side(self.profile["query_prefix"], instruction, query, True)
        doc_texts = [
            format_side(self.profile["doc_prefix"], instruction, doc, False)
            for doc in documents
        ]
        query_emb = self.encode([query_text])
        doc_emb = self.encode(doc_texts)
        return (query_emb @ doc_emb.T).squeeze(0).tolist()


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
    embedder: DenseEmbedder,
    instruction: str,
    batch_size: int,
) -> Dict[str, Any]:
    query = build_query_text(sample)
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
        scores = embedder.score(query, documents, instruction)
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
    parser.add_argument("--model_name", type=str, required=True)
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
    print("Score: L2-normalized cosine")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    embedder = DenseEmbedder(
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
                embedder=embedder,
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
