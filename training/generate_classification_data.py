import os
import json
import argparse
from collections import Counter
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


def build_input_text(pair_text: str, statement: str) -> Dict[str, str]:
    return {
        "text_a": pair_text.strip(),
        "text_b": statement.strip(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="dataset/train.jsonl")
    parser.add_argument("--output_jsonl", type=str, default="dataset/train_classification.jsonl")
    parser.add_argument("--label_map_out", type=str, default="dataset/train_label_map.json")
    parser.add_argument("--use_only_labeled", action="store_true", help="Skip evidences without retrieved_link")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_jsonl) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.label_map_out) or ".", exist_ok=True)

    label2id = {label: i for i, label in enumerate(KEEP_LABELS)}
    id2label = {i: label for label, i in label2id.items()}

    rows: List[Dict[str, Any]] = []
    kept_counter = Counter()
    dropped_counter = Counter()

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            sample = json.loads(line)

            pair_id = sample.get("pair_id", "")
            pair_text = sample.get("pair_text", "").strip()
            link = sample.get("link", "")
            cause_aspect = sample.get("cause_aspect", "")
            effect_aspect = sample.get("effect_aspect", "")

            evidences = sample.get("evidences", [])
            for ev in evidences:
                statement = str(ev.get("statement", "")).strip()
                retrieved_link = normalize_link(ev.get("retrieved_link", ""))

                if args.use_only_labeled and not retrieved_link:
                    continue
                if not statement:
                    continue

                if retrieved_link not in label2id:
                    dropped_counter[retrieved_link] += 1
                    continue

                item = build_input_text(pair_text, statement)

                row = {
                    "pair_id": pair_id,
                    "query_link": link,
                    "cause_aspect": cause_aspect,
                    "effect_aspect": effect_aspect,
                    "evidence_id": ev.get("evidence_id", -1),
                    "label": bool(ev.get("label", False)),
                    "retrieved_rank": ev.get("retrieved_rank", None),
                    "retrieved_score": ev.get("retrieved_score", None),
                    "retrieved_pair_id": ev.get("retrieved_pair_id", ""),
                    "label_text": retrieved_link,
                    "label_id": label2id[retrieved_link],
                    "text_a": item["text_a"],
                    "text_b": item["text_b"],
                    "type": ev.get("type", ""),
                    "methods": ev.get("methods", []),
                }
                rows.append(row)
                kept_counter[retrieved_link] += 1

    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(args.label_map_out, "w", encoding="utf-8") as fout:
        json.dump(
            {
                "label2id": label2id,
                "id2label": id2label,
                "label_counter": dict(kept_counter),
                "dropped_label_counter": dict(dropped_counter),
                "num_samples": len(rows),
                "num_labels": len(KEEP_LABELS),
                "keep_labels": KEEP_LABELS,
            },
            fout,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 80)
    print(f"Saved flattened dataset to: {args.output_jsonl}")
    print(f"Saved label map to:        {args.label_map_out}")
    print(f"Num samples: {len(rows)}")
    print(f"Num labels:  {len(KEEP_LABELS)}")
    print("Kept label distribution:")
    for label in KEEP_LABELS:
        print(f"  {label}: {kept_counter[label]}")

    if dropped_counter:
        print("\nDropped label distribution:")
        for label, count in dropped_counter.most_common():
            print(f"  {label}: {count}")


if __name__ == "__main__":
    main()