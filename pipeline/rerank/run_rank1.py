import os
import sys
import json
import math
import argparse
from typing import List, Dict, Any, Set, Tuple

# Clear stale RAY_ADDRESS in sbatch so vLLM does not attach to an old Ray cluster
# Must run before importing vllm
for k in list(os.environ.keys()):
    if k.startswith("RAY_"):
        os.environ.pop(k, None)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

from tqdm import tqdm
from ftfy import fix_text
from vllm import LLM, SamplingParams

try:
    from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

    if not hasattr(Qwen2Tokenizer, "all_special_tokens_extended"):
        Qwen2Tokenizer.all_special_tokens_extended = property(
            lambda self: self.all_special_tokens
        )
        print("[Patch] Added all_special_tokens_extended to Qwen2Tokenizer.")
except Exception as e:
    print(f"[Patch Warning] Failed to patch Qwen2Tokenizer: {e}")


from transformers import AutoTokenizer

from utils.build_prompt import build_query_text, build_doc_text


# =========================================================
# 1. Basic IO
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
# 2. Rank1 reranker
# =========================================================

class Rank1Reranker:
    """
    Rank1-style pointwise reasoning reranker.

    Core logic:
    1. Build prompt: query + passage + <think>
    2. Generate reasoning until '</think> true' or '</think> false'
    3. Use logprobs of ' true' and ' false' to compute relevance score
    """

    def __init__(
        self,
        model_name_or_path: str,
        tensor_parallel_size: int = 2,
        context_size: int = 16000,
        max_output_tokens: int = 1024,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.90,
        distributed_executor_backend: str = "mp",
        force_fix_incomplete: bool = True,
    ):
        self.model_name_or_path = model_name_or_path
        self.context_size = context_size
        self.max_output_tokens = max_output_tokens
        self.force_fix_incomplete = force_fix_incomplete

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            use_fast=False,
        )
        self.tokenizer.padding_side = "left"

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Official Rank1 uses logprobs of " true" and " false" tokens
        self.true_token = self.tokenizer(
            " true",
            add_special_tokens=False
        ).input_ids[0]

        self.false_token = self.tokenizer(
            " false",
            add_special_tokens=False
        ).input_ids[0]

        print(f"true_token id: {self.true_token}")
        print(f"false_token id: {self.false_token}")

        self.model = LLM(
            model=model_name_or_path,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=True,
            max_model_len=context_size,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            distributed_executor_backend=distributed_executor_backend,
            tokenizer_mode="slow",
        )

        # Official Rank1 settings:
        # temperature=0, logprobs=20,
        # stop=["</think> true", "</think> false"],
        # skip_special_tokens=False
        self.sampling_params = SamplingParams(
            temperature=0,
            max_tokens=max_output_tokens,
            logprobs=20,
            stop=["</think> true", "</think> false"],
            skip_special_tokens=False,
        )

        self.force_sampling_params = SamplingParams(
            temperature=0,
            max_tokens=1,
            logprobs=20,
            allowed_token_ids=[self.true_token, self.false_token],
            skip_special_tokens=False,
        )

    def build_prompt(
        self,
        query: str,
        passage: str,
        task_instruction: str = "",
    ) -> str:
        """
        Official Rank1 prompt format:
        Determine if the following passage is relevant to the query.
        Answer only with 'true' or 'false'.
        Query: ...
        Passage: ...
        <think>
        """
        query = fix_text(str(query).strip())
        passage = fix_text(str(passage).strip())

        if task_instruction:
            query = f"{query}\nInstruction: {task_instruction.strip()}"

        prompt = (
            "Determine if the following passage is relevant to the query. "
            "Answer only with 'true' or 'false'.\n"
            f"Query: {query}\n"
            f"Passage: {passage}\n"
            "<think>"
        )

        return prompt

    def _score_from_logprobs(self, final_logprobs) -> float:
        """
        score = p(true) / (p(true) + p(false))
        """
        if final_logprobs is None:
            return 0.5

        if self.true_token not in final_logprobs or self.false_token not in final_logprobs:
            return 0.5

        true_logprob = final_logprobs[self.true_token].logprob
        false_logprob = final_logprobs[self.false_token].logprob

        true_score = math.exp(true_logprob)
        false_score = math.exp(false_logprob)

        return true_score / (true_score + false_score + 1e-12)

    def _clean_incomplete_text(self, text: str) -> str:
        """
        If the model does not emit </think> true/false,
        truncate to the last complete sentence, append </think>, and force true/false generation.
        """
        text = text.rstrip()

        if not text.endswith((".", "!", "?")):
            last_punct = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
            if last_punct != -1:
                text = text[:last_punct + 1]

        return text.strip()

    def _fix_incomplete_responses(
        self,
        prompts: List[str],
        generated_texts: List[str],
    ) -> Tuple[List[str], List[float]]:
        """
        Fix samples missing true/false logprobs:
        prompt + generated_text + </think>, then generate only true/false.
        """
        fixed_prompts = []

        for prompt, text in zip(prompts, generated_texts):
            cleaned_text = self._clean_incomplete_text(text)
            fixed_prompts.append(f"{prompt}\n{cleaned_text}\n</think>")

        outputs = self.model.generate(
            fixed_prompts,
            self.force_sampling_params,
            use_tqdm=False,
        )

        fixed_texts = []
        fixed_scores = []

        for output in outputs:
            text = output.outputs[0].text
            fixed_texts.append(text)

            try:
                final_logprobs = output.outputs[0].logprobs[-1]
                score = self._score_from_logprobs(final_logprobs)
            except Exception:
                score = 0.5

            fixed_scores.append(score)

        return fixed_texts, fixed_scores

    def compute_scores(
        self,
        pairs: List[Tuple[str, str]],
        task_instruction: str = "",
        save_debug: bool = False,
    ):
        """
        pairs: [(query, passage), ...]
        return:
            scores
            debug_texts optional
        """
        prompts = [
            self.build_prompt(query, passage, task_instruction=task_instruction)
            for query, passage in pairs
        ]

        outputs = self.model.generate(
            prompts,
            self.sampling_params,
            use_tqdm=False,
        )

        scores = [None] * len(outputs)
        texts = [None] * len(outputs)

        incomplete_prompts = []
        incomplete_texts = []
        incomplete_indices = []

        for i, output in enumerate(outputs):
            text = output.outputs[0].text
            texts[i] = text

            try:
                final_logprobs = output.outputs[0].logprobs[-1]
                score = self._score_from_logprobs(final_logprobs)

                # If true/false are missing from logprobs, score is 0.5; try repair in that case too
                if score == 0.5 and self.force_fix_incomplete:
                    incomplete_prompts.append(prompts[i])
                    incomplete_texts.append(text)
                    incomplete_indices.append(i)
                else:
                    scores[i] = score

            except Exception:
                if self.force_fix_incomplete:
                    incomplete_prompts.append(prompts[i])
                    incomplete_texts.append(text)
                    incomplete_indices.append(i)
                else:
                    scores[i] = 0.5

        if incomplete_indices and self.force_fix_incomplete:
            fixed_texts, fixed_scores = self._fix_incomplete_responses(
                incomplete_prompts,
                incomplete_texts,
            )

            for idx, fixed_text, fixed_score in zip(
                incomplete_indices,
                fixed_texts,
                fixed_scores,
            ):
                texts[idx] = (texts[idx] or "") + "\n[FIXED]\n" + fixed_text
                scores[idx] = fixed_score

        # Final fallback
        scores = [0.5 if s is None else float(s) for s in scores]

        if save_debug:
            return scores, texts

        return scores


# =========================================================
# 3. Rerank one sample
# =========================================================

def rerank_one_sample_rank1(
    sample: Dict[str, Any],
    reranker: Rank1Reranker,
    pair_batch_size: int,
    task_instruction: str,
    max_candidates: int,
    save_debug: bool,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if not doc_text:
            continue

        valid_items.append((ev, doc_text))

    # Optional: rerank only the top K candidates (-1 means all).
    # Tail candidates keep original order with very low scores.
    if max_candidates is not None and max_candidates > 0:
        rerank_items = valid_items[:max_candidates]
        tail_items = valid_items[max_candidates:]
    else:
        rerank_items = valid_items
        tail_items = []

    scored = []
    debug_outputs = []

    for chunk in batched(rerank_items, pair_batch_size):
        pairs = [
            (query_text, doc_text)
            for ev, doc_text in chunk
        ]

        if save_debug:
            scores, texts = reranker.compute_scores(
                pairs,
                task_instruction=task_instruction,
                save_debug=True,
            )
        else:
            scores = reranker.compute_scores(
                pairs,
                task_instruction=task_instruction,
                save_debug=False,
            )
            texts = None

        if len(scores) != len(chunk):
            raise ValueError(
                f"Score number mismatch: got {len(scores)} scores for {len(chunk)} pairs."
            )

        for idx, ((ev, _), score) in enumerate(zip(chunk, scores)):
            item = {
                "evidence_id": ev["evidence_id"],
                "score": float(score),
                "label": bool(ev.get("label", False)),
            }

            scored.append(item)

            if save_debug and texts is not None:
                debug_outputs.append({
                    "evidence_id": ev["evidence_id"],
                    "score": float(score),
                    "output": texts[idx],
                })

    # Tail candidates not scored by Rank1 are kept with very low scores
    for tail_rank, (ev, _) in enumerate(tail_items):
        scored.append({
            "evidence_id": ev["evidence_id"],
            "score": -1.0 - tail_rank * 1e-6,
            "label": bool(ev.get("label", False)),
        })

    scored.sort(key=lambda x: x["score"], reverse=True)

    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    output = {
        "pair_id": sample["pair_id"],
        "results": scored,
    }

    if save_debug:
        output["debug_outputs"] = debug_outputs

    return output


# =========================================================
# 4. Args
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    # Paths
    parser.add_argument(
        "--input_path",
        type=str,
        default="data/pipeline_output/retrieval/step6_false_negtive/test/draft/test_099_dedup.jsonl",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/pipeline_output/rerank/baseline_v2",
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
        default="model/base_model/rank1-32b",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--context_size",
        type=int,
        default=16000,
    )
    parser.add_argument(
        "--max_output_tokens",
        type=int,
        default=1024,
        help="Official Rank1 uses 8192, but 1024 is much faster for large-scale reranking.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["float16", "bfloat16"],
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--distributed_executor_backend",
        type=str,
        default="mp",
        choices=["mp", "ray", "uni"],
    )

    # Ranking
    parser.add_argument(
        "--pair_batch_size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--max_candidates",
        type=int,
        default=-1,
        help="Rerank only top-K candidates. -1 means rerank all candidates.",
    )
    parser.add_argument(
        "--task_instruction",
        type=str,
        default=(
            "The passage is relevant only if it provides mechanism-aware scientific evidence "
            "that supports or explains how the cause aspect affects the effect aspect in the given materials-science causal relationship."
        ),
    )
    parser.add_argument(
        "--no_task_instruction",
        action="store_true",
        help="Disable task-specific instruction and use only the query text.",
    )

    # Runtime
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Set to 20 for quick testing. None means run all samples.",
    )
    parser.add_argument(
        "--save_debug",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--flush_every",
        type=int,
        default=5,
    )
    parser.add_argument(
        "--force_fix_incomplete",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no_force_fix_incomplete",
        dest="force_fix_incomplete",
        action="store_false",
    )

    return parser.parse_args()


# =========================================================
# 5. Main
# =========================================================

def main():
    args = parse_args()

    task_instruction = "" if args.no_task_instruction else args.task_instruction

    safe_model_name = args.model_name_or_path.rstrip("/").split("/")[-1]

    if args.output_name is not None:
        output_file_name = args.output_name
    else:
        output_file_name = f"test_{safe_model_name}.jsonl"

    output_path = os.path.join(args.output_dir, output_file_name)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    done_pair_ids = load_done_pair_ids(output_path)

    print(f"Input path: {args.input_path}")
    print(f"Output path: {output_path}")
    print(f"Model: {args.model_name_or_path}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")
    print(f"Tensor parallel size: {args.tensor_parallel_size}")
    print(f"Context size: {args.context_size}")
    print(f"Max output tokens: {args.max_output_tokens}")
    print(f"Pair batch size: {args.pair_batch_size}")
    print(f"Max candidates: {args.max_candidates}")
    print(f"Task instruction enabled: {not args.no_task_instruction}")

    reranker = Rank1Reranker(
        model_name_or_path=args.model_name_or_path,
        tensor_parallel_size=args.tensor_parallel_size,
        context_size=args.context_size,
        max_output_tokens=args.max_output_tokens,
        dtype=args.dtype,
        gpu_memory_utilization=args.gpu_memory_utilization,
        distributed_executor_backend=args.distributed_executor_backend,
        force_fix_incomplete=args.force_fix_incomplete,
    )

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(
            iter_jsonl(args.input_path),
            desc="Rank1-32B Reranking",
            total=total_samples,
        ):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            try:
                result = rerank_one_sample_rank1(
                    sample=sample,
                    reranker=reranker,
                    pair_batch_size=args.pair_batch_size,
                    task_instruction=task_instruction,
                    max_candidates=args.max_candidates,
                    save_debug=args.save_debug,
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


if __name__ == "__main__":
    main()