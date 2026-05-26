import os
import json
import argparse
from sklearn.metrics import classification_report


MODELS = ["0.6B", "4B", "8B"]
HEADS = {
    "1layer": "Linear Projection Head",
    "2layer": "Nonlinear Projection Head",
    "gate": "Gated Residual Head",
}

CLASSES = [
    "Processing → Structure",
    "Structure → Property",
    "Property → Performance",
    "Processing → Property",
    "Processing → Performance",
    "Structure → Structure",
    "Structure → Performance",
]


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def normalize_label(text):
    return " ".join(str(text).strip().split())


def collect_cls_predictions(jsonl_path):
    gold_labels = []
    pred_labels = []

    for sample in load_jsonl(jsonl_path):
        gold_label = normalize_label(sample["query_link"])
        pred_label = normalize_label(sample["pred_query_link"])

        gold_labels.append(gold_label)
        pred_labels.append(pred_label)

    return gold_labels, pred_labels


def evaluate_one_file(jsonl_path):
    gold_labels, pred_labels = collect_cls_predictions(jsonl_path)

    if len(gold_labels) == 0:
        raise ValueError(f"No valid samples in {jsonl_path}.")

    report = classification_report(
        gold_labels,
        pred_labels,
        labels=CLASSES,
        target_names=CLASSES,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    per_class_f1 = []
    for cls_name in CLASSES:
        f1 = report[cls_name]["f1-score"] * 100.0
        per_class_f1.append(round(f1, 2))

    weighted_f1 = round(report["weighted avg"]["f1-score"] * 100.0, 2)
    macro_f1 = round(report["macro avg"]["f1-score"] * 100.0, 2)
    accuracy = round(report["accuracy"] * 100.0, 2)

    return {
        "num_samples": len(gold_labels),
        "per_class_f1": per_class_f1,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
        "accuracy": accuracy,
    }


def build_input_path(input_dir, model_name, head_key):
    filename = f"test_Qwen3-Reranker-{model_name}_query_link_classifier_{head_key}_best.jsonl"
    return os.path.join(input_dir, filename)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        type=str,
        default="output/report_v2",
        help="Directory containing the nine jsonl files",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="images/query_link_eval_summary.json",
        help="Output path for the summary JSON",
    )
    args = parser.parse_args()

    results = {
        "classes": CLASSES,
        "models": MODELS,
        "variants": [HEADS[k] for k in ["1layer", "2layer", "gate"]],
        "data": {}
    }

    print("=" * 80)
    print("Start collecting query link classification results...")
    print("=" * 80)

    for model in MODELS:
        results["data"][model] = {}

        for head_key, head_name in HEADS.items():
            input_path = build_input_path(args.input_dir, model, head_key)

            if not os.path.exists(input_path):
                raise FileNotFoundError(f"File not found: {input_path}")

            metrics = evaluate_one_file(input_path)
            results["data"][model][head_name] = metrics

            print(f"\n[Done] {model} - {head_name}")
            print(f"File         : {input_path}")
            print(f"Num samples  : {metrics['num_samples']}")
            print(f"Accuracy (%) : {metrics['accuracy']:.2f}")
            print(f"Macro-F1 (%) : {metrics['macro_f1']:.2f}")
            print(f"Weighted-F1 (%): {metrics['weighted_f1']:.2f}")
            print(f"Per-class F1 (%): {metrics['per_class_f1']}")

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 80)
    print(f"Saved summary json to: {args.output_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()