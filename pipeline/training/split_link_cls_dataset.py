import os
import json
import random
import argparse
from collections import defaultdict


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", type=str, default="data/pipeline_output/training/link_classification/all_classification.jsonl")
    parser.add_argument("--train_out", type=str, default="data/pipeline_output/training/link_classification/train.jsonl")
    parser.add_argument("--val_out", type=str, default="data/pipeline_output/training/link_classification/val.jsonl")
    parser.add_argument("--val_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    data = load_jsonl(args.input_jsonl)

    # Stratify by label
    by_label = defaultdict(list)
    for x in data:
        by_label[x["label_id"]].append(x)

    train_data = []
    val_data = []

    for label_id, items in by_label.items():
        random.shuffle(items)
        n_val = max(1, int(len(items) * args.val_ratio))
        val_data.extend(items[:n_val])
        train_data.extend(items[n_val:])

    random.shuffle(train_data)
    random.shuffle(val_data)

    os.makedirs(os.path.dirname(args.train_out), exist_ok=True)
    save_jsonl(train_data, args.train_out)
    save_jsonl(val_data, args.val_out)

    print(f"train: {len(train_data)}")
    print(f"val:   {len(val_data)}")


if __name__ == "__main__":
    main()