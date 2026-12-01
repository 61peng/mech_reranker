import os
import re
import json
import sys
import argparse
import random
import hashlib

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

from typing import List, Dict, Any, Set, Tuple

from tqdm import tqdm
from ftfy import fix_text
from vllm import LLM, SamplingParams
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


def stable_seed(text: str, base_seed: int = 42) -> int:
    """
    Build a stable random seed from pair_id.
    Do not use built-in hash(), which is unstable across processes and runs.
    """
    raw = f"{base_seed}::{text}".encode("utf-8")
    return int(hashlib.md5(raw).hexdigest()[:8], 16)


# =========================================================
# 2. ReasonRank listwise reranker
# =========================================================

class ReasonRankListwiseReranker:
    def __init__(
        self,
        model_name: str,
        tensor_parallel_size: int,
        gpu_memory_utilization: float,
        max_model_len: int,
        window_size: int,
        step_size: int,
        max_passage_length: int,
        reasoning_maxlen: int,
        # distributed_executor_backend: str,
    ):
        self.model_name = model_name
        self.window_size = window_size
        self.step_size = step_size
        self.max_passage_length = max_passage_length
        self.reasoning_maxlen = reasoning_maxlen

        self.llm = LLM(
            model=model_name,
            trust_remote_code=True,
            dtype="bfloat16",
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            # distributed_executor_backend=distributed_executor_backend,
            enforce_eager=False,
        )

        self.tokenizer = self.llm.get_tokenizer()

        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=reasoning_maxlen + 100,
        )

    def truncate_doc(self, text: str) -> str:
        """
        Truncate passage by tokenizer tokens to avoid overly long windows.
        """
        text = fix_text(text.strip())
        text = re.sub(r"\[(\d+)\]", r"(\1)", text)

        token_ids = self.tokenizer.encode(text, add_special_tokens=False)
        token_ids = token_ids[: self.max_passage_length]

        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def build_prompt(self, query: str, window_items: List[Dict[str, Any]]) -> str:
        """
        Build ReasonRank / RankGPT-style listwise prompt input.
        Passage ids in window_items are local indices [1], [2], ...
        """
        num = len(window_items)

        system_prompt = (
            "You are RankLLM, an intelligent assistant that can rank passages "
            "based on their relevance to the query. Given a query and a passage list, "
            "you first think about the reasoning process in the mind and then provide "
            "the answer, i.e., the reranked passage list. The reasoning process and "
            "answer should be enclosed within <think> and <answer> tags, respectively."
        )

        prefix = (
            f"I will provide you with {num} passages, each indicated by a numerical identifier [].\n"
            f"Rank the passages based on their relevance to the search query: {query}.\n"
        )

        input_context = prefix + "\n"

        for local_idx, item in enumerate(window_items, start=1):
            content = self.truncate_doc(item["text"])
            input_context += f"[{local_idx}] {content}\n"

        post_prompt = (
            f"Search Query: {query}.\n"
            f"Rank the {num} passages above based on their relevance to the search query.\n"
            f"All the passages should be included and listed using identifiers, "
            f"in descending order of relevance.\n"
            f"The final answer should be enclosed within <answer> tags.\n"
            f"The format of the answer should be [] > [], e.g., [2] > [1]."
        )

        input_context += post_prompt

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": input_context},
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        return fix_text(prompt)

    @staticmethod
    def parse_ranked_local_indices(output_text: str, num_items: int) -> List[int]:
        """
        Parse local ranking indices from ReasonRank output.
        Returns 0-based local indices.
        """
        if not output_text:
            return list(range(num_items))

        text = output_text.strip()

        answer_match = re.search(
            r"<answer>\s*(.*?)\s*</answer>",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )

        if answer_match:
            text = answer_match.group(1).strip()
        else:
            if "</think>" in text:
                text = text.split("</think>")[-1].strip()

        ids = re.findall(r"\[(\d+)\]", text)

        if not ids:
            ids = re.findall(r"\b\d+\b", text)

        ranked = []
        seen = set()

        for x in ids:
            try:
                idx = int(x) - 1
            except Exception:
                continue

            if 0 <= idx < num_items and idx not in seen:
                ranked.append(idx)
                seen.add(idx)

        # Append missing passages at the end in original window order
        for idx in range(num_items):
            if idx not in seen:
                ranked.append(idx)
                seen.add(idx)

        return ranked

    def rerank_window(
        self,
        current_items: List[Dict[str, Any]],
        start: int,
        end: int,
        query_text: str,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """
        Run one listwise rerank pass on current_items[start:end].
        """
        window_items = current_items[start:end]
        prompt = self.build_prompt(query_text, window_items)

        outputs = self.llm.generate([prompt], self.sampling_params, use_tqdm=False)
        output_text = outputs[0].outputs[0].text

        ranked_local_indices = self.parse_ranked_local_indices(
            output_text=output_text,
            num_items=len(window_items),
        )

        reranked_window = [window_items[i] for i in ranked_local_indices]
        new_items = current_items[:start] + reranked_window + current_items[end:]

        return new_items, output_text

    def rerank_items(
        self,
        query_text: str,
        items: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Sliding-window listwise reranking.
        """
        n = len(items)
        current_items = list(items)
        debug_outputs = []

        if n <= 1:
            return current_items, debug_outputs

        if n <= self.window_size:
            current_items, output_text = self.rerank_window(
                current_items=current_items,
                start=0,
                end=n,
                query_text=query_text,
            )
            debug_outputs.append({
                "start": 0,
                "end": n,
                "output": output_text,
            })
            return current_items, debug_outputs

        windows_end = n
        windows_start = n - self.window_size

        while windows_end > 0 and windows_start + self.step_size != 0:
            windows_start = max(windows_start, 0)

            current_items, output_text = self.rerank_window(
                current_items=current_items,
                start=windows_start,
                end=windows_end,
                query_text=query_text,
            )

            debug_outputs.append({
                "start": windows_start,
                "end": windows_end,
                "output": output_text,
            })

            windows_end -= self.step_size
            windows_start -= self.step_size

        return current_items, debug_outputs


# =========================================================
# 3. Rerank one sample
# =========================================================

def rerank_one_sample_reasonrank(
    sample: Dict[str, Any],
    reranker: ReasonRankListwiseReranker,
    shuffle_candidates: bool,
    shuffle_seed: int,
    save_debug: bool = False,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)

    evidences = list(sample.get("evidences", []))

    # Shuffle candidates with a stable seed to reduce position bias when positives cluster at the top
    if shuffle_candidates:
        rng = random.Random(stable_seed(sample["pair_id"], shuffle_seed))
        rng.shuffle(evidences)

    valid_items = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if not doc_text:
            continue

        valid_items.append({
            "evidence_id": ev["evidence_id"],
            "text": doc_text,
            "label": bool(ev.get("label", False)),
        })

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    reranked_items, debug_outputs = reranker.rerank_items(
        query_text=query_text,
        items=valid_items,
    )

    results = []

    for rank, item in enumerate(reranked_items, start=1):
        # Listwise reranker has no explicit relevance score.
        # Use rank-derived score for compatibility with existing eval code.
        results.append({
            "evidence_id": item["evidence_id"],
            "score": 1.0 / rank,
            "rank": rank,
            "label": item["label"],
        })

    output = {
        "pair_id": sample["pair_id"],
        "results": results,
    }

    if save_debug:
        output["debug_outputs"] = debug_outputs
        output["shuffle_candidates"] = shuffle_candidates
        output["shuffle_seed"] = shuffle_seed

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
        help="If None, use test_{model_name}.jsonl or test_{model_name}_shuffle.jsonl.",
    )

    # Model
    parser.add_argument(
        "--model_name",
        type=str,
        default="model/base_model/reasonrank-7B",
    )
    parser.add_argument(
        "--tensor_parallel_size",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.90,
    )
    # parser.add_argument(
    #     "--distributed_executor_backend",
    #     type=str,
    #     default="mp",
    #     choices=["mp", "ray", "uni"],
    #     help="Use mp for single-node multi-GPU to avoid connecting to stale Ray clusters.",
    # )

    # ReasonRank / listwise settings
    parser.add_argument(
        "--window_size",
        type=int,
        default=40,
    )
    parser.add_argument(
        "--step_size",
        type=int,
        default=20,
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=32768,
    )
    parser.add_argument(
        "--max_passage_length",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--reasoning_maxlen",
        type=int,
        default=512,
    )

    # Candidate shuffle
    parser.add_argument(
        "--shuffle_candidates",
        action="store_true",
        default=True,
        help="Shuffle evidence candidates with a stable seed. Enabled by default.",
    )
    parser.add_argument(
        "--no_shuffle_candidates",
        dest="shuffle_candidates",
        action="store_false",
        help="Disable candidate shuffling.",
    )
    parser.add_argument(
        "--shuffle_seed",
        type=int,
        default=42,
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

    return parser.parse_args()


# =========================================================
# 5. Main
# =========================================================

def main():
    args = parse_args()

    safe_model_name = args.model_name.split("/")[-1]

    if args.output_name is not None:
        output_file_name = args.output_name
    else:
        suffix = "_shuffle" if args.shuffle_candidates else ""
        output_file_name = f"test_{safe_model_name}{suffix}.jsonl"

    output_path = os.path.join(args.output_dir, output_file_name)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    done_pair_ids = load_done_pair_ids(output_path)

    print(f"Input path: {args.input_path}")
    print(f"Output path: {output_path}")
    print(f"Model: {args.model_name}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")
    print(f"Shuffle candidates: {args.shuffle_candidates}")
    print(f"Shuffle seed: {args.shuffle_seed}")
    print(f"Window size: {args.window_size}")
    print(f"Step size: {args.step_size}")
    print(f"Reasoning maxlen: {args.reasoning_maxlen}")
    print(f"Tensor parallel size: {args.tensor_parallel_size}")
    # print(f"Distributed backend: {args.distributed_executor_backend}")

    reranker = ReasonRankListwiseReranker(
        model_name=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        window_size=args.window_size,
        step_size=args.step_size,
        max_passage_length=args.max_passage_length,
        reasoning_maxlen=args.reasoning_maxlen,
        # distributed_executor_backend=args.distributed_executor_backend,
    )

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(
            iter_jsonl(args.input_path),
            desc="ReasonRank Listwise Reranking",
            total=total_samples,
        ):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            try:
                result = rerank_one_sample_reasonrank(
                    sample=sample,
                    reranker=reranker,
                    shuffle_candidates=args.shuffle_candidates,
                    shuffle_seed=args.shuffle_seed,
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