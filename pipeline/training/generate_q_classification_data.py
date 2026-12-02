import os
import json
import random
import argparse
from collections import Counter, defaultdict
from typing import Dict, Any, List


KEEP_LABELS = [
    "Structure → Property",
    "Processing → Structure",
    "Property → Performance",
    "Processing → Property",
    "Structure → Structure",
    "Processing → Performance",
    "Structure → Performance",
]


def normalize_link(link: str) -> str:
    if link is None:
        return ""
    return " ".join(str(link).strip().split())


def build_query_text(sample: Dict[str, Any]) -> str:
    """
    Build input text for the query classifier.
    Prefer pair_text; if absent, fall back to structured concatenation.
    """

    cause_aspect = str(sample.get("cause_aspect", "")).strip()
    effect_aspect = str(sample.get("effect_aspect", "")).strip()

    parts = []
    if cause_aspect:
        parts.append(f"[CAUSE] {cause_aspect}")
    if effect_aspect:
        parts.append(f"[EFFECT] {effect_aspect}")

    return " ".join(parts).strip()


def load_and_flatten_queries(input_jsonl: str, label2id: Dict[str, int]):
    rows: List[Dict[str, Any]] = []
    kept_counter = Counter()
    dropped_counter = Counter()

    with open(input_jsonl, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            sample = json.loads(line)

            pair_id = sample.get("pair_id", "")
            pair_text = str(sample.get("pair_text", "")).strip()
            link = normalize_link(sample.get("link", ""))
            cause_aspect = sample.get("cause_aspect", "")
            effect_aspect = sample.get("effect_aspect", "")

            if link not in label2id:
                dropped_counter[link] += 1
                continue

            text = build_query_text(sample)
            if not text:
                dropped_counter[link] += 1
                continue

            row = {
                "pair_id": pair_id,
                "label_text": link,
                "label_id": label2id[link],
                "text": text,
                "cause_aspect": cause_aspect,
                "effect_aspect": effect_aspect,
            }
            rows.append(row)
            kept_counter[link] += 1

    return rows, kept_counter, dropped_counter


def save_jsonl(data: List[Dict[str, Any]], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def stratified_split(data: List[Dict[str, Any]], val_ratio: float, seed: int):
    random.seed(seed)

    by_label = defaultdict(list)
    for x in data:
        by_label[x["label_id"]].append(x)

    train_data = []
    val_data = []

    for label_id, items in by_label.items():
        random.shuffle(items)
        n_val = max(1, int(len(items) * val_ratio))
        val_data.extend(items[:n_val])
        train_data.extend(items[n_val:])

    random.shuffle(train_data)
    random.shuffle(val_data)
    return train_data, val_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_jsonl",
        type=str,
        default="data/pipeline_output/retrieval/step5_build_dataset/revision/train.jsonl",
    )
    parser.add_argument("--train_out", type=str, default="data/pipeline_output/training/query_link_classification/train.jsonl")
    parser.add_argument("--val_out", type=str, default="data/pipeline_output/training/query_link_classification/val.jsonl")
    parser.add_argument("--label_map_out", type=str, default="data/pipeline_output/training/query_link_classification/label_map.json")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    label2id = {label: i for i, label in enumerate(KEEP_LABELS)}
    id2label = {i: label for label, i in label2id.items()}

    rows, kept_counter, dropped_counter = load_and_flatten_queries(args.input_jsonl, label2id)
    train_data, val_data = stratified_split(rows, args.val_ratio, args.seed)

    save_jsonl(train_data, args.train_out)
    save_jsonl(val_data, args.val_out)

    os.makedirs(os.path.dirname(args.label_map_out) or ".", exist_ok=True)
    with open(args.label_map_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "label2id": label2id,
                "id2label": id2label,
                "label_counter": dict(kept_counter),
                "dropped_label_counter": dict(dropped_counter),
                "num_samples": len(rows),
                "num_train": len(train_data),
                "num_val": len(val_data),
                "num_labels": len(KEEP_LABELS),
                "keep_labels": KEEP_LABELS,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 80)
    print(f"Input:      {args.input_jsonl}")
    print(f"Train out:  {args.train_out}")
    print(f"Val out:    {args.val_out}")
    print(f"Label map:  {args.label_map_out}")
    print(f"Num total:  {len(rows)}")
    print(f"Num train:  {len(train_data)}")
    print(f"Num val:    {len(val_data)}")
    print(f"Num labels: {len(KEEP_LABELS)}")

    print("\nKept label distribution:")
    for label in KEEP_LABELS:
        print(f"  {label}: {kept_counter[label]}")

    if dropped_counter:
        print("\nDropped label distribution:")
        for label, count in dropped_counter.most_common():
            print(f"  {label}: {count}")


if __name__ == "__main__":
    main()