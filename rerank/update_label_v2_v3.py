import os
import json
import glob
import argparse
import csv
from collections import defaultdict


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_label(x):
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return bool(x)
    if isinstance(x, str):
        return x.lower() in {"true", "1", "yes", "positive"}
    return bool(x)


def build_latest_label_index(test_path):
    """
    从 dataset/test_099.jsonl 建立 label 索引。

    主要索引：
        label_by_pair_id[pair_id][evidence_id] = label

    备用索引：
        label_by_row_idx[row_idx][evidence_id] = label

    这样即使 report 文件里没有 pair_id，也可以按行号匹配。
    """
    label_by_pair_id = defaultdict(dict)
    label_by_row_idx = defaultdict(dict)

    rows = load_jsonl(test_path)

    for row_idx, row in enumerate(rows):
        pair_id = row.get("pair_id", f"row_{row_idx}")
        evidences = row.get("evidences", [])

        for ev_idx, ev in enumerate(evidences):
            evidence_id = ev.get("evidence_id", None)
            if evidence_id is None:
                continue

            evidence_id = str(evidence_id)
            label = normalize_label(ev.get("label", False))

            label_by_pair_id[str(pair_id)][evidence_id] = label
            label_by_row_idx[row_idx][evidence_id] = label

    return label_by_pair_id, label_by_row_idx


def insert_update_fields_after_label(res, new_label, old_label, source_name):
    """
    保持字段顺序：在 label 后面插入更新标记。
    """
    new_res = {}

    inserted = False
    for k, v in res.items():
        if k == "label":
            new_res[k] = new_label
            new_res["label_updated_from_test_099"] = True
            new_res["old_label"] = old_label
            new_res["label_update_source"] = source_name
            inserted = True
        else:
            new_res[k] = v

    # 如果原 result 里没有 label 字段，也补上
    if not inserted:
        new_res["label"] = new_label
        new_res["label_updated_from_test_099"] = True
        new_res["old_label"] = old_label
        new_res["label_update_source"] = source_name

    return new_res


def update_one_report_file(
    input_path,
    output_path,
    label_by_pair_id,
    label_by_row_idx,
    source_name="dataset/test_099.jsonl",
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    total_results = 0
    matched_results = 0
    changed_results = 0
    unmatched_results = 0

    logs = []

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for row_idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue

            data = json.loads(line)
            pair_id = data.get("pair_id", f"row_{row_idx}")
            results = data.get("results", [])

            new_results = []

            for res_idx, res in enumerate(results):
                total_results += 1

                evidence_id = res.get("evidence_id", None)

                if evidence_id is None:
                    unmatched_results += 1
                    new_results.append(res)
                    continue

                evidence_id = str(evidence_id)

                latest_label = None
                match_type = None

                # 优先用 pair_id + evidence_id
                if str(pair_id) in label_by_pair_id and evidence_id in label_by_pair_id[str(pair_id)]:
                    latest_label = label_by_pair_id[str(pair_id)][evidence_id]
                    match_type = "pair_id+evidence_id"

                # fallback: row_idx + evidence_id
                elif row_idx in label_by_row_idx and evidence_id in label_by_row_idx[row_idx]:
                    latest_label = label_by_row_idx[row_idx][evidence_id]
                    match_type = "row_idx+evidence_id"

                if latest_label is None:
                    unmatched_results += 1
                    new_results.append(res)
                    continue

                matched_results += 1

                old_label = normalize_label(res.get("label", False))

                if old_label != latest_label:
                    changed_results += 1

                    new_res = insert_update_fields_after_label(
                        res=res,
                        new_label=latest_label,
                        old_label=old_label,
                        source_name=source_name,
                    )

                    logs.append({
                        "file": os.path.basename(input_path),
                        "row_idx": row_idx,
                        "pair_id": pair_id,
                        "result_idx": res_idx,
                        "evidence_id": evidence_id,
                        "old_label": old_label,
                        "new_label": latest_label,
                        "match_type": match_type,
                        "score": res.get("score", res.get("score_lora", res.get("final_score", ""))),
                        "rank": res.get("rank", ""),
                    })

                    new_results.append(new_res)

                else:
                    new_results.append(res)

            data["results"] = new_results
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")

    summary = {
        "file": os.path.basename(input_path),
        "total_results": total_results,
        "matched_results": matched_results,
        "changed_results": changed_results,
        "unmatched_results": unmatched_results,
    }

    return summary, logs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test_label_path",
        type=str,
        default="dataset/test_099.jsonl",
        help="包含最新 label 的测试集文件"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="output/report_v2",
        help="旧排序结果目录"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/report_v3",
        help="更新 label 后的输出目录"
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.jsonl",
        help="需要处理的文件匹配模式"
    )
    args = parser.parse_args()

    print(f"Loading latest labels from: {args.test_label_path}")
    label_by_pair_id, label_by_row_idx = build_latest_label_index(args.test_label_path)

    input_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))

    if not input_files:
        raise FileNotFoundError(f"No jsonl files found in {args.input_dir} with pattern {args.pattern}")

    os.makedirs(args.output_dir, exist_ok=True)

    all_summaries = []
    all_logs = []

    for input_path in input_files:
        filename = os.path.basename(input_path)
        output_path = os.path.join(args.output_dir, filename)

        print(f"Processing: {filename}")

        summary, logs = update_one_report_file(
            input_path=input_path,
            output_path=output_path,
            label_by_pair_id=label_by_pair_id,
            label_by_row_idx=label_by_row_idx,
            source_name=args.test_label_path,
        )

        all_summaries.append(summary)
        all_logs.extend(logs)

    summary_path = os.path.join(args.output_dir, "update_label_summary.csv")
    log_path = os.path.join(args.output_dir, "update_label_log.csv")

    with open(summary_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "total_results",
                "matched_results",
                "changed_results",
                "unmatched_results",
            ],
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    with open(log_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "file",
                "row_idx",
                "pair_id",
                "result_idx",
                "evidence_id",
                "old_label",
                "new_label",
                "match_type",
                "score",
                "rank",
            ],
        )
        writer.writeheader()
        writer.writerows(all_logs)

    total_results = sum(x["total_results"] for x in all_summaries)
    total_matched = sum(x["matched_results"] for x in all_summaries)
    total_changed = sum(x["changed_results"] for x in all_summaries)
    total_unmatched = sum(x["unmatched_results"] for x in all_summaries)

    print("=" * 80)
    print(f"Input dir        : {args.input_dir}")
    print(f"Output dir       : {args.output_dir}")
    print(f"Files processed  : {len(input_files)}")
    print(f"Total results    : {total_results}")
    print(f"Matched results  : {total_matched}")
    print(f"Changed labels   : {total_changed}")
    print(f"Unmatched results: {total_unmatched}")
    print(f"Summary saved to : {summary_path}")
    print(f"Log saved to     : {log_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()