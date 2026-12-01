import os
import re
import sys
import json
import math
import argparse
from typing import List, Dict, Any, Set, Optional, Tuple

# Clear stale Ray env vars in sbatch so vLLM multi-GPU does not attach to an old cluster
# Must run before importing vllm
for k in list(os.environ.keys()):
    if k.startswith("RAY_"):
        os.environ.pop(k, None)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

from tqdm import tqdm
from ftfy import fix_text
from vllm import LLM, SamplingParams

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)


# =========================================================
# 1. Prompt templates
# =========================================================
# ERank's own 0-10 prompt. The {instruction} slot uses utils.INSTRUCTION.
# These templates are not the Qwen Instruct/Query/Document block.


ERANK_THINK_PROMPT = """Given a query and a document, please give a relevance score of 0~10.

The goal or relevance definition is: {instruction}

Here is the query:

{query}

Here is the document:

{doc}

After thinking, directly choose a relevance score from [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].

- 0 represents completely not related

- 10 means perfectly related.

Desired output format:

<think>put your thinking here</think><answer>Only allows an integer here</answer>

Your output:"""


ERANK_DIRECT_PROMPT = """Given a query and a document, give a relevance score from 0 to 10.

The relevance definition is:
{instruction}

Query:
{query}

Document:
{doc}

Output only one XML tag in the following format:
<answer>0</answer>

The integer must be one of: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.

Your output:"""


# =========================================================
# 2. Basic IO
# =========================================================

def iter_jsonl(path: str):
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


# =========================================================
# 3. ERank reranker
# =========================================================

class ERankReranker:
    def __init__(
        self,
        model_name_or_path: str,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 32768,
        max_num_batched_tokens: int = 65536,
        max_tokens: int = 128,
        dtype: str = "bfloat16",
        distributed_executor_backend: str = "mp",
        enable_prefix_caching: bool = True,
        trust_remote_code: bool = True,
        disable_log_stats: bool = True,
        prompt_mode: str = "direct",
        stop_at_answer: bool = False,
        max_length: int = DEFAULT_RERANK_MAX_LENGTH,
    ):
        self.model_name_or_path = model_name_or_path
        self.prompt_mode = prompt_mode
        self.max_length = max_length
        self.n_doc_truncated = 0
        self.n_evidences_scored = 0

        llm_kwargs = {
            "model": model_name_or_path,
            "tensor_parallel_size": tensor_parallel_size,
            "gpu_memory_utilization": gpu_memory_utilization,
            "max_model_len": max_model_len,
            "max_num_batched_tokens": max_num_batched_tokens,
            "dtype": dtype,
            "trust_remote_code": trust_remote_code,
            "enable_prefix_caching": enable_prefix_caching,
            "disable_log_stats": disable_log_stats,
        }

        # Prefer mp backend on single-node multi-GPU to avoid stray Ray connections in sbatch
        if distributed_executor_backend:
            llm_kwargs["distributed_executor_backend"] = distributed_executor_backend

        self.ranker = LLM(**llm_kwargs)
        self.tokenizer = self.ranker.get_tokenizer()

        sampling_kwargs = {
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "logprobs": 20,
        }

        if stop_at_answer or prompt_mode == "direct":
            # direct mode only needs <answer>N</answer>. Stopping here avoids
            # decoding hundreds of unused tokens per document.
            sampling_kwargs["stop"] = ["</answer>"]
            sampling_kwargs["include_stop_str_in_output"] = True

        try:
            self.sampling_params = SamplingParams(**sampling_kwargs)
        except TypeError:
            sampling_kwargs.pop("include_stop_str_in_output", None)
            self.sampling_params = SamplingParams(**sampling_kwargs)

    def prompt_template(self) -> str:
        if self.prompt_mode == "think":
            return ERANK_THINK_PROMPT
        if self.prompt_mode == "direct":
            return ERANK_DIRECT_PROMPT
        raise ValueError(f"Unsupported prompt_mode: {self.prompt_mode}")

    def prompt_token_ids(self, user_content: str) -> List[int]:
        """
        Render the chat prompt to token ids.

        direct mode appends an empty <think></think> after the assistant
        header. vLLM 0.19 LLM.chat does not put enable_thinking=False into
        the rendered prompt, so the model spends the whole budget on
        "Okay, let's see". The closed block is the same text the Qwen3
        template emits when thinking is off.
        """
        # transformers 5 defaults return_dict=True. list() on that object is
        # the field names ("input_ids"), which vLLM then compares with token
        # ids and raises "'>' not supported between instances of 'int' and 'str'".
        ids = list(self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        ))
        if ids and not isinstance(ids[0], int):
            raise TypeError(
                f"chat template returned {type(ids[0]).__name__}, expected token ids"
            )
        if self.prompt_mode == "direct":
            ids.extend(self.tokenizer.encode(
                "<think>\n\n</think>\n\n",
                add_special_tokens=False,
            ))
        return ids

    def chat_length(self, user_content: str) -> int:
        return len(self.prompt_token_ids(user_content))

    def build_user_content(self, query: str, doc: str, instruction: str) -> Tuple[str, bool]:
        """
        Keep the ERank prompt and chat wrapper.
        Truncate the document only, so the instruction, query, and score format
        stay inside max_length after the chat template is applied.
        """
        query = fix_text(str(query).strip())
        doc = fix_text(str(doc).strip())
        template, empty_len = self._template_and_empty_len(instruction, query)
        if empty_len > self.max_length:
            raise ValueError(
                f"ERank instruction+query+template already uses {empty_len} tokens; "
                f"max_length={self.max_length} is too small."
            )

        def content_for(document: str) -> str:
            return template.format(
                query=query,
                doc=document,
                instruction=instruction,
            )

        doc_ids = self.tokenizer.encode(doc, add_special_tokens=False)
        budget = self.max_length - empty_len
        truncated = len(doc_ids) > budget
        if truncated:
            doc_ids = doc_ids[:budget]
            doc = self.tokenizer.decode(doc_ids, skip_special_tokens=True)

        content = content_for(doc)
        content_len = self.chat_length(content)
        while content_len > self.max_length and doc_ids:
            overflow = content_len - self.max_length
            doc_ids = doc_ids[:-overflow]
            doc = self.tokenizer.decode(doc_ids, skip_special_tokens=True)
            content = content_for(doc)
            content_len = self.chat_length(content)
            truncated = True
        if content_len > self.max_length:
            raise ValueError(
                f"ERank chat prompt has {content_len} tokens after document truncation; "
                f"max_length={self.max_length}"
            )
        if truncated:
            self.n_doc_truncated += 1
        return content, truncated

    def _template_and_empty_len(self, instruction: str, query: str) -> Tuple[str, int]:
        """One chat-template measurement per query, reused for every document."""
        key = (self.prompt_mode, instruction, query)
        if getattr(self, "_empty_len_key", None) == key:
            return self._content_template, self._empty_len
        template = self.prompt_template()
        empty = template.format(query=query, doc="", instruction=instruction)
        self._empty_len_key = key
        self._content_template = template
        self._empty_len = self.chat_length(empty)
        return template, self._empty_len

    @staticmethod
    def parse_answer_int(text: str) -> Optional[int]:
        """
        Parse an integer answer in 0..10 from ERank output text.
        """
        text = (text or "").strip()

        # 1. Standard format: <answer>7</answer> or <answer>7
        match = re.search(
            r"<answer>\s*(10|[0-9])",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if match:
            return int(match.group(1))

        # 2. answer: 7 / score: 7 / relevance score: 7
        match = re.search(
            r"(?:answer|score|relevance score)\s*[:：]\s*(10|[0-9])",
            text,
            flags=re.IGNORECASE,
        )
        if match:
            return int(match.group(1))

        # 3. After </think>, search only the tail to avoid parsing reasoning digits as answers
        if "</think>" in text:
            tail = text.split("</think>")[-1]
            match = re.search(r"\b(10|[0-9])\b", tail)
            if match:
                return int(match.group(1))

        # 4. Very short output, e.g. only "7"
        short = text.strip()
        if re.fullmatch(r"(10|[0-9])", short):
            return int(short)

        return None

    def estimate_answer_prob(self, output, answer_int: int) -> float:
        """
        Estimate answer-token probability from vLLM generation logprobs.
        Returns the answer token-sequence probability; on failure returns 1.0 so the score reduces to the integer answer.

        final score = answer_int * prob(answer_token_sequence)
        """
        try:
            token_ids = list(output.outputs[0].token_ids)
            logprobs = output.outputs[0].logprobs or []

            answer_str = str(answer_int)
            answer_token_ids = self.tokenizer.encode(
                answer_str,
                add_special_tokens=False,
            )

            if not answer_token_ids:
                return 1.0

            # Find answer token sequence; prefer the last occurrence to avoid digits in reasoning
            best_start = -1
            max_start = len(token_ids) - len(answer_token_ids)

            for i in range(max_start + 1):
                if token_ids[i:i + len(answer_token_ids)] == answer_token_ids:
                    best_start = i

            if best_start == -1:
                return 1.0

            prob = 1.0
            found_any = False

            for j, tid in enumerate(answer_token_ids):
                pos = best_start + j

                if pos >= len(logprobs):
                    continue

                lp_dict = logprobs[pos]
                if lp_dict is None:
                    continue

                if tid in lp_dict:
                    prob *= math.exp(lp_dict[tid].logprob)
                    found_any = True

            if not found_any:
                return 1.0

            return float(prob)

        except Exception:
            return 1.0

    def extract_rank_score_from_output(self, output) -> Tuple[float, int, float, str]:
        """
        Returns:
            final_score: continuous ranking score, answer_int * answer_prob
            answer_int: parsed integer in 0..10
            answer_prob: estimated probability of the answer tokens
            raw_text: raw model output
        """
        text = output.outputs[0].text or ""
        text = text.strip()

        answer_int = self.parse_answer_int(text)

        if answer_int is None:
            print("[WARN] Failed to parse ERank score. Raw output:", repr(text[:500]))
            return -1.0, -1, 0.0, text

        answer_prob = self.estimate_answer_prob(output, answer_int)
        final_score = float(answer_int) * float(answer_prob)

        return final_score, answer_int, answer_prob, text

    def compute_scores(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        instruction: str,
        save_raw_output: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        docs: [{"content": "...", "first_stage_score": ...}, ...]

        Returns:
        [
            {
                "score": final_score,
                "answer_int": 7,
                "answer_prob": 0.83,
                "raw_output": "...",  # optional
            }
        ]
        """
        prompts = []
        for doc in docs:
            content, _truncated = self.build_user_content(
                query=query,
                doc=doc["content"],
                instruction=instruction,
            )
            prompts.append({"prompt_token_ids": self.prompt_token_ids(content)})
        self.n_evidences_scored += len(docs)

        outputs = self.ranker.generate(
            prompts,
            self.sampling_params,
            use_tqdm=False,
        )

        results = []

        for output in outputs:
            score, answer_int, answer_prob, raw_text = self.extract_rank_score_from_output(output)

            item = {
                "score": float(score),
                "answer_int": int(answer_int),
                "answer_prob": float(answer_prob),
            }

            if save_raw_output:
                item["raw_output"] = raw_text

            results.append(item)

        if len(results) != len(docs):
            raise ValueError(
                f"Score number mismatch: got {len(results)} scores for {len(docs)} docs."
            )

        return results


# =========================================================
# 4. Hybrid score
# =========================================================

def zscore(values: List[float]) -> List[float]:
    if not values:
        return []

    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / len(values)
    std = math.sqrt(var)

    if std < 1e-12:
        return [0.0 for _ in values]

    return [(x - mean) / std for x in values]


# =========================================================
# 5. Rerank one sample
# =========================================================

def rerank_one_sample_erank(
    sample: Dict[str, Any],
    reranker: ERankReranker,
    instruction: str,
    batch_size: int,
    use_hybrid: bool = False,
    hybrid_alpha: float = 0.2,
    use_tiebreak: bool = True,
    save_raw_output: bool = False,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if not doc_text:
            continue

        first_stage_score = float(
            ev.get(
                "retrieved_score",
                ev.get("first_stage_score", 0.0)
            )
        )

        valid_items.append({
            "evidence_id": ev["evidence_id"],
            "content": doc_text,
            "first_stage_score": first_stage_score,
            "label": bool(ev.get("label", False)),
        })

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    scored = []

    for chunk in batched(valid_items, batch_size):
        docs = [
            {
                "content": item["content"],
                "first_stage_score": item["first_stage_score"],
            }
            for item in chunk
        ]

        score_items = reranker.compute_scores(
            query=query_text,
            docs=docs,
            instruction=instruction,
            save_raw_output=save_raw_output,
        )

        if len(score_items) != len(chunk):
            raise ValueError(
                f"Score number mismatch: got {len(score_items)} scores for {len(chunk)} docs."
            )

        for item, score_item in zip(chunk, score_items):
            out = {
                "evidence_id": item["evidence_id"],
                "score": float(score_item["score"]),
                "rank_score": float(score_item["score"]),
                "answer_int": int(score_item["answer_int"]),
                "answer_prob": float(score_item["answer_prob"]),
                "first_stage_score": float(item["first_stage_score"]),
                "label": item["label"],
            }

            if save_raw_output and "raw_output" in score_item:
                out["raw_output"] = score_item["raw_output"]

            scored.append(out)

    if use_hybrid:
        first_scores = [x["first_stage_score"] for x in scored]
        rank_scores = [x["rank_score"] for x in scored]

        first_z = zscore(first_scores)
        rank_z = zscore(rank_scores)

        for x, fs, rs in zip(scored, first_z, rank_z):
            x["hybrid_score"] = float(
                hybrid_alpha * fs + (1.0 - hybrid_alpha) * rs
            )
            x["score"] = x["hybrid_score"]

    # ERank scores may tie; default tie-breaker is first_stage_score.
    # Use --no_use_tiebreak for ERank-only ordering.
    if use_tiebreak:
        scored.sort(
            key=lambda x: (x["score"], x["first_stage_score"]),
            reverse=True
        )
    else:
        scored.sort(
            key=lambda x: x["score"],
            reverse=True
        )

    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    return {
        "pair_id": sample["pair_id"],
        "results": scored,
    }


# =========================================================
# 6. Args
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    # Paths
    parser.add_argument(
        "--input_path",
        type=str,
        default=DEFAULT_RERANK_TEST_PATH,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_RERANK_OUTPUT_DIR,
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
    )

    # Model
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="model/base_model/ERank-14B",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=None,
        help=(
            "vLLM context window. Default is max_length + max_tokens. "
            "A 32768 window reserves KV for sequences this prompt never reaches "
            "and caps concurrent requests."
        ),
    )
    parser.add_argument(
        "--max_num_batched_tokens",
        type=int,
        default=65536,
        help="vLLM prefill token budget per step. Prompts are capped at max_length.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16"],
    )
    parser.add_argument(
        "--distributed_executor_backend",
        type=str,
        default="mp",
        choices=["mp", "ray", "uni"],
    )
    parser.add_argument(
        "--enable_prefix_caching",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no_enable_prefix_caching",
        dest="enable_prefix_caching",
        action="store_false",
    )

    # ERank inference
    parser.add_argument(
        "--instruction",
        type=str,
        default=INSTRUCTION,
        help="Task sentence placed in the ERank prompt. Default is the shared rerank instruction.",
    )
    parser.add_argument(
        "--prompt_mode",
        type=str,
        default="direct",
        choices=["direct", "think"],
        help="direct is faster and easier to parse; think follows ERank's original format more closely.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help=(
            "Prompts submitted to vLLM per call. This is not the pointwise "
            "batch of 4 used by encoder rerankers; vLLM stays idle at that size."
        ),
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_RERANK_MAX_LENGTH,
        help=(
            "Token cap of the chat prompt, including the ERank template. "
            "Only the document is truncated. This is not vLLM max_model_len."
        ),
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        default=None,
        help="Generation cap. Default 256 for direct, 512 for think.",
    )
    parser.add_argument(
        "--stop_at_answer",
        action="store_true",
        default=False,
    )

    # Score settings
    parser.add_argument(
        "--use_tiebreak",
        action="store_true",
        default=True,
        help="Use first_stage_score to break ties among ERank scores.",
    )
    parser.add_argument(
        "--no_use_tiebreak",
        dest="use_tiebreak",
        action="store_false",
    )
    parser.add_argument(
        "--use_hybrid",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--hybrid_alpha",
        type=float,
        default=0.2,
    )

    # Runtime
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Set to 20 for quick testing. None means run all samples.",
    )
    parser.add_argument(
        "--flush_every",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--save_raw_output",
        action="store_true",
        default=False,
    )

    return parser.parse_args()


# =========================================================
# 7. Main
# =========================================================

def main():
    args = parse_args()

    if args.max_tokens is None:
        args.max_tokens = 256 if args.prompt_mode == "direct" else 512
    if args.prompt_mode == "direct":
        args.stop_at_answer = True
    if args.max_model_len is None:
        args.max_model_len = args.max_length + args.max_tokens
    if args.max_model_len < args.max_length + args.max_tokens:
        raise ValueError(
            f"max_model_len={args.max_model_len} is smaller than "
            f"max_length+max_tokens={args.max_length + args.max_tokens}"
        )
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {args.batch_size}")

    if args.output_name is not None:
        output_file_name = args.output_name
    else:
        safe_model_name = args.model_name_or_path.rstrip("/").split("/")[-1]
        suffix = "_hybrid" if args.use_hybrid else ""
        output_file_name = f"test_{safe_model_name}{suffix}_{args.prompt_mode}.jsonl"

    output_path = os.path.join(args.output_dir, output_file_name)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    done_pair_ids = load_done_pair_ids(output_path)

    print(f"Input path: {args.input_path}")
    print(f"Output path: {output_path}")
    print(f"Model: {args.model_name_or_path}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")
    print(f"Tensor parallel size: {args.tensor_parallel_size}")
    print(f"Max model len: {args.max_model_len}")
    print(f"Max num batched tokens: {args.max_num_batched_tokens}")
    print(f"Batch size: {args.batch_size}")
    print(
        f"Max length: {args.max_length} "
        "(chat prompt cap; document-only truncation; instruction and query kept)"
    )
    print(f"Max tokens: {args.max_tokens}")
    print(f"Stop at </answer>: {args.stop_at_answer or args.prompt_mode == 'direct'}")
    print(f"Prompt mode: {args.prompt_mode}")
    print(f"Use tie-break: {args.use_tiebreak}")
    print(f"Use hybrid: {args.use_hybrid}")
    print(f"Instruction: {args.instruction}")

    reranker = ERankReranker(
        model_name_or_path=args.model_name_or_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_tokens=args.max_tokens,
        dtype=args.dtype,
        distributed_executor_backend=args.distributed_executor_backend,
        enable_prefix_caching=args.enable_prefix_caching,
        prompt_mode=args.prompt_mode,
        stop_at_answer=args.stop_at_answer,
        max_length=args.max_length,
    )

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(
            iter_jsonl(args.input_path),
            desc="ERank Reranking",
            total=total_samples,
        ):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            try:
                result = rerank_one_sample_erank(
                    sample=sample,
                    reranker=reranker,
                    instruction=args.instruction,
                    batch_size=args.batch_size,
                    use_hybrid=args.use_hybrid,
                    hybrid_alpha=args.hybrid_alpha,
                    use_tiebreak=args.use_tiebreak,
                    save_raw_output=args.save_raw_output,
                )
            except Exception as e:
                print(f"[ERROR] pair_id={pair_id}: {e}")
                continue

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % args.flush_every == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

            if args.max_samples is not None and written >= args.max_samples:
                print(f"max_samples={args.max_samples} reached. Stopping.")
                break

    print(f"Done. total={total}, skipped={skipped}, written={written}")
    print(
        f"Documents truncated to fit {args.max_length}: "
        f"{reranker.n_doc_truncated}/{reranker.n_evidences_scored}"
    )


if __name__ == "__main__":
    main()