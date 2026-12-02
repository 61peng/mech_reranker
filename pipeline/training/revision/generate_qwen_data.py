import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, project_root)
import json
import argparse
import random
from typing import Any, Dict, List, Optional, Tuple
from utils.build_prompt import build_query_text, build_doc_text, INSTRUCTION




def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON parse error at line {line_idx} in {path}: {e}") from e
    return data


def dump_jsonl(records: List[Dict[str, Any]], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")





def deduplicate_texts(items: List[Tuple[str, Dict[str, Any]]]) -> List[Tuple[str, Dict[str, Any]]]:
    seen = set()
    deduped = []
    for text, meta in items:
        norm = " ".join(text.split()).strip().lower()
        if not norm or norm in seen:
            continue
        seen.add(norm)
        deduped.append((text, meta))
    return deduped


def sort_negatives_by_hardness(
    negatives: List[Tuple[str, Dict[str, Any]]]
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Rank harder negatives first:
    1) Lower retrieved_rank is harder
    2) Higher retrieved_score is harder
    """
    def key_fn(item: Tuple[str, Dict[str, Any]]):
        _, meta = item
        rank = meta.get("retrieved_rank", None)
        score = meta.get("retrieved_score", None)

        # Smaller rank is harder; larger score is harder
        rank_key = rank if isinstance(rank, (int, float)) else 10**9
        score_key = -(score if isinstance(score, (int, float)) else -10**9)
        return (rank_key, score_key)

    return sorted(negatives, key=key_fn)


def select_negatives(
    negatives: List[Tuple[str, Dict[str, Any]]],
    strategy: str,
    max_negatives: Optional[int],
    num_hard_negatives: int,
    rng: random.Random,
) -> List[Tuple[str, Dict[str, Any]]]:
    if max_negatives is None or max_negatives <= 0:
        return negatives

    if len(negatives) <= max_negatives:
        return negatives

    if strategy == "all":
        return negatives[:max_negatives]

    if strategy == "random":
        return rng.sample(negatives, max_negatives)

    if strategy == "hard":
        hard_sorted = sort_negatives_by_hardness(negatives)
        return hard_sorted[:max_negatives]

    if strategy == "hard_random":
        hard_sorted = sort_negatives_by_hardness(negatives)
        n_hard = min(num_hard_negatives, max_negatives, len(hard_sorted))
        hard_part = hard_sorted[:n_hard]

        remaining_pool = hard_sorted[n_hard:]
        n_random = max_negatives - len(hard_part)
        if n_random > 0 and remaining_pool:
            random_part = rng.sample(remaining_pool, min(n_random, len(remaining_pool)))
        else:
            random_part = []

        chosen = hard_part + random_part

        # Shuffle so the training file does not always have the same order
        rng.shuffle(chosen)
        return chosen

    raise ValueError(f"Unknown negative strategy: {strategy}")


def to_swift_record(
    query: str,
    positives: List[str],
    negatives: List[str],
    instruction: Optional[str],
    metadata: Dict[str, Any],
) -> Dict[str, Any]:
    messages = []
    if instruction:
        messages.append({"role": "system", "content": instruction})
    messages.append({"role": "user", "content": query})

    rec = {
        "messages": messages,
        "positive_messages": [
            [{"role": "assistant", "content": doc}] for doc in positives
        ],
        "negative_messages": [
            [{"role": "assistant", "content": doc}] for doc in negatives
        ],
        "metadata": metadata,
    }
    return rec


def convert_one_sample(
    sample: Dict[str, Any],
    negative_strategy: str,
    max_negatives: Optional[int],
    num_hard_negatives: int,
    keep_all_positives: bool,
    max_positives: Optional[int],
    instruction: Optional[str],
    rng: random.Random,
) -> Optional[Dict[str, Any]]:
    query = build_query_text(sample)
    if not query:
        return None

    raw_positives: List[Tuple[str, Dict[str, Any]]] = []
    raw_negatives: List[Tuple[str, Dict[str, Any]]] = []

    evidences = sample.get("evidences", [])
    if not isinstance(evidences, list):
        return None

    for ev in evidences:
        if not isinstance(ev, dict):
            continue

        doc = build_doc_text(ev)
        if not doc:
            continue

        label = bool(ev.get("label", False))
        if label:
            raw_positives.append((doc, ev))
        else:
            raw_negatives.append((doc, ev))

    raw_positives = deduplicate_texts(raw_positives)
    raw_negatives = deduplicate_texts(raw_negatives)

    if len(raw_positives) == 0 or len(raw_negatives) == 0:
        return None

    if keep_all_positives or max_positives is None or max_positives <= 0:
        selected_pos = raw_positives
    else:
        # Prefer not cutting positives too aggressively; keep more true supporting evidence
        selected_pos = raw_positives[:max_positives]

    selected_neg = select_negatives(
        negatives=raw_negatives,
        strategy=negative_strategy,
        max_negatives=max_negatives,
        num_hard_negatives=num_hard_negatives,
        rng=rng,
    )

    positives = [x[0] for x in selected_pos]
    negatives = [x[0] for x in selected_neg]

    if len(positives) == 0 or len(negatives) == 0:
        return None

    metadata = {
        "pair_id": sample.get("pair_id"),
        "doi": sample.get("doi"),
        "journal": sample.get("journal"),
        "link": sample.get("link"),
        "aspect_idx": sample.get("aspect_idx"),
        "num_original_evidences": sample.get("num_evidences"),
        "num_positive": len(positives),
        "num_negative": len(negatives),
    }

    return to_swift_record(
        query=query,
        positives=positives,
        negatives=negatives,
        instruction=instruction,
        metadata=metadata,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Convert evidence jsonl to SWIFT listwise reranker training jsonl."
    )
    parser.add_argument(
        "--input",
        default="data/pipeline_output/retrieval/step5_build_dataset/revision/train.jsonl",
        help="Input jsonl path",
    )
    parser.add_argument("--output", default="data/pipeline_output/training/train_reranker.jsonl", help="Output jsonl path")

    parser.add_argument(
        "--negative_strategy",
        type=str,
        default="hard_random",
        choices=["all", "random", "hard", "hard_random"],
        help="How to select negatives when max_negatives is set."
    )
    parser.add_argument(
        "--max_negatives",
        type=int,
        default=50,
        help="Maximum number of negatives kept per query in output. <=0 means keep all."
    )
    parser.add_argument(
        "--num_hard_negatives",
        type=int,
        default=30,
        help="Number of hard negatives kept before random fill when using hard_random."
    )

    parser.add_argument(
        "--keep_all_positives",
        default=True,
        action="store_true",
        help="Keep all positives."
    )
    parser.add_argument(
        "--max_positives",
        type=int,
        default=0,
        help="Maximum positives per query if not keeping all. <=0 means keep all."
    )

    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    samples = load_jsonl(args.input)

    instruction = INSTRUCTION.strip()
    if instruction == "":
        instruction = None

    max_negatives = None if args.max_negatives <= 0 else args.max_negatives
    max_positives = None if args.max_positives <= 0 else args.max_positives

    records = []
    dropped_no_query = 0
    dropped_no_pos_or_neg = 0

    for sample in samples:
        query = build_query_text(sample)
        if not query:
            dropped_no_query += 1
            continue

        rec = convert_one_sample(
            sample=sample,
            negative_strategy=args.negative_strategy,
            max_negatives=max_negatives,
            num_hard_negatives=args.num_hard_negatives,
            keep_all_positives=args.keep_all_positives or (max_positives is None),
            max_positives=max_positives,
            instruction=instruction,
            rng=rng,
        )
        if rec is None:
            dropped_no_pos_or_neg += 1
            continue
        records.append(rec)

    dump_jsonl(records, args.output)

    print(f"Input samples: {len(samples)}")
    print(f"Output samples: {len(records)}")
    print(f"Dropped (empty query): {dropped_no_query}")
    print(f"Dropped (no positive or no negative after filtering): {dropped_no_pos_or_neg}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()


# Command: python pipeline/training/generate_qwen_data.py   --input dataset/train_v2.jsonl   --output dataset/train_reranker.jsonl   --negative_strategy hard_random   --max_negatives 50   --num_hard_negatives 30   --keep_all_positives