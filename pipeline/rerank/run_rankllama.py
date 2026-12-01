import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, project_root)

import json
import argparse
from typing import List, Dict, Any, Set, Iterable, Optional

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftConfig, PeftModel

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


# Official RankLLaMA passage template (Ma et al., 2023; model card + author correction).
# Pair encoding, no trailing </s>. The classification head reads the last non-pad token,
# which is the last document token. MS MARCO titles are not available for our evidence.
QUERY_PREFIX = "query: "
DOCUMENT_PREFIX = "document: "
# Tevatron sets pad_token_id = 0 (<unk>) so batched pooling can find the real last token.
PAD_TOKEN_ID = 0


def parse_dtype(dtype: str):
    dtype = dtype.lower()
    if dtype in ("float16", "fp16"):
        return torch.float16
    if dtype in ("bfloat16", "bf16"):
        return torch.bfloat16
    if dtype in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def resolve_base_model(adapter_path: str, base_model_name: Optional[str]) -> str:
    """LoRA was trained on Llama-2-7b-hf, not the chat checkpoint."""
    if base_model_name:
        return base_model_name
    local = os.path.join(project_root, "model", "base_model", "Llama-2-7b-hf")
    if os.path.isdir(local) or os.path.islink(local):
        return local
    return PeftConfig.from_pretrained(adapter_path).base_model_name_or_path


def load_adapter_score_weight(adapter_path: str) -> torch.Tensor:
    """Trained linear head. modules_to_save is null in the config, but the weight is in the adapter."""
    bin_path = os.path.join(adapter_path, "adapter_model.bin")
    safetensors_path = os.path.join(adapter_path, "adapter_model.safetensors")
    if os.path.exists(safetensors_path):
        from safetensors.torch import load_file
        state = load_file(safetensors_path)
    elif os.path.exists(bin_path):
        state = torch.load(bin_path, map_location="cpu")
    else:
        raise FileNotFoundError(f"No adapter weights under {adapter_path}")

    for key in (
        "base_model.model.score.weight",
        "base_model.model.score.modules_to_save.default.weight",
    ):
        if key in state:
            return state[key].detach().float().cpu()
    raise KeyError(
        "RankLLaMA adapter has no trained score head. "
        "A randomly initialized head would make the ranking meaningless."
    )


def format_query(instruction: str, query: str) -> str:
    """Shared task instruction goes in the query slot. The `query:` prefix stays first."""
    query = (query or "").strip()
    instruction = (instruction or "").strip()
    if instruction:
        body = f"{instruction}\n\n{query}".strip()
    else:
        body = query
    return f"{QUERY_PREFIX}{body}"


def format_document(doc: str) -> str:
    return f"{DOCUMENT_PREFIX}{doc.strip()}"


class RankLlamaReranker:
    def __init__(
        self,
        adapter_path: str,
        base_model_name: Optional[str] = None,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
        dtype: str = "bfloat16",
        use_flash_attn: bool = False,
        device_map: str = "auto",
    ):
        self.adapter_path = adapter_path
        self.base_model_name = resolve_base_model(adapter_path, base_model_name)
        torch_dtype = parse_dtype(dtype)

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name, use_fast=True)
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.unk_token_id != PAD_TOKEN_ID:
                raise ValueError(
                    f"Expected Llama unk id {PAD_TOKEN_ID} as the pad token, "
                    f"got {self.tokenizer.unk_token_id}."
                )
            self.tokenizer.pad_token = self.tokenizer.unk_token
        self.tokenizer.padding_side = "right"

        model_kwargs = {
            "num_labels": 1,
            "torch_dtype": torch_dtype,
            "device_map": device_map,
        }
        if use_flash_attn:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        base_model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            **model_kwargs,
        )
        base_model.config.pad_token_id = self.tokenizer.pad_token_id

        peft_model = PeftModel.from_pretrained(base_model, adapter_path, is_trainable=False)
        self.model = peft_model.merge_and_unload().eval()
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.config.use_cache = False
        self._ensure_score_head()

        max_pos = int(getattr(self.model.config, "max_position_embeddings", max_length))
        if max_length > max_pos:
            print(f"Clamping max_length {max_length} to Llama context {max_pos}")
            max_length = max_pos
        self.max_length = max_length

    def _ensure_score_head(self):
        """PEFT 0.14 remaps score.weight; older loaders drop it and leave a random head."""
        target = load_adapter_score_weight(self.adapter_path)
        loaded = self.model.score.weight.detach().float().cpu()
        if loaded.shape != target.shape or not torch.allclose(loaded, target, atol=1e-2, rtol=1e-2):
            print("Restoring the trained RankLLaMA score head from the adapter.")
            with torch.no_grad():
                self.model.score.weight.copy_(
                    target.to(device=self.model.score.weight.device, dtype=self.model.score.weight.dtype)
                )
        else:
            print("Trained RankLLaMA score head loaded.")

    @torch.inference_mode()
    def compute_scores(self, queries: List[str], documents: List[str]) -> List[float]:
        if len(queries) != len(documents):
            raise ValueError(f"Got {len(queries)} queries and {len(documents)} documents.")
        if not queries:
            return []

        inputs = self.tokenizer(
            queries,
            documents,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        logits = self.model(**inputs).logits
        if logits.dim() != 2 or logits.size(-1) != 1:
            raise RuntimeError(
                f"Unexpected RankLLaMA logits shape {tuple(logits.shape)}; expected [batch, 1]."
            )
        return logits.view(-1).float().tolist()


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
    reranker: RankLlamaReranker,
    instruction: str,
    batch_size: int,
) -> Dict[str, Any]:
    query_text = format_query(instruction, build_query_text(sample))
    evidences = sample.get("evidences", [])

    valid_items = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    if not valid_items:
        return {"pair_id": sample["pair_id"], "results": []}

    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    scored = []
    for chunk in batched(valid_items, batch_size):
        documents = [format_document(doc_text) for _, doc_text in chunk]
        queries = [query_text] * len(documents)
        scores = reranker.compute_scores(queries, documents)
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
    parser.add_argument(
        "--model_name",
        type=str,
        default="model/base_model/rankllama-v1-7b-lora-passage",
        help="Path to the RankLLaMA LoRA adapter.",
    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default=None,
        help="Llama-2-7b-hf base weights. Defaults to model/base_model/Llama-2-7b-hf, then the adapter config.",
    )
    parser.add_argument("--max_length", type=int, default=DEFAULT_RERANK_MAX_LENGTH)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_RERANK_BATCH_SIZE)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
    )
    parser.add_argument("--use_flash_attn", action="store_true")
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
    print(f"Adapter: {args.model_name}")
    print(f"Model file name for output: {model_file_name}")
    print(f"Max length: {args.max_length}")
    print(f"Batch size: {args.batch_size}")
    print(f"Instruction: {args.instruction}")
    print("Score: RankLLaMA last-token classification logit")

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = RankLlamaReranker(
        adapter_path=args.model_name,
        base_model_name=args.base_model_name,
        max_length=args.max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
    )
    print(f"Base model: {reranker.base_model_name}")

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
