import os
import json
import glob
import argparse
import csv
from collections import defaultdict

import numpy as np
from tqdm import tqdm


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


def get_score_from_res(res):
    return res.get(
        "score",
        res.get(
            "score_lora",
            res.get(
                "final_score",
                res.get("recomputed_score", "")
            )
        )
    )


def build_duplicate_delete_set(
    embedding_path,
    meta_path,
    threshold=0.99,
):
    """
    根据 embedding + meta 构建需要删除的 false negative 集合。

    判断标准：
        对每个 query 内部：
            positive evidences: label == 1
            negative evidences: label == 0

        对每个 negative：
            score = max cosine(negative, positive)

        如果 score >= threshold：
            认为该 negative 是与正例重复或近重复的 false negative，
            后续在 report_v2 中直接删除。

    返回：
        delete_by_pair_id[pair_id] = {
            evidence_id: duplicate_info
        }

        delete_by_row_idx[row_idx] = {
            evidence_id: duplicate_info
        }
    """
    print(f"Loading metadata from: {meta_path}")
    meta = load_jsonl(meta_path)

    print(f"Loading embeddings from: {embedding_path}")
    embs = np.load(embedding_path)

    assert len(meta) == embs.shape[0], (
        f"Metadata length {len(meta)} does not match embedding number {embs.shape[0]}"
    )

    group_by_row = defaultdict(list)
    for m in meta:
        group_by_row[int(m["row_idx"])].append(m)

    delete_by_pair_id = defaultdict(dict)
    delete_by_row_idx = defaultdict(dict)

    duplicate_logs = []

    for row_idx, items in tqdm(group_by_row.items(), desc="Building duplicate delete set"):
        pos_items = [x for x in items if normalize_label(x.get("label", False))]
        neg_items = [x for x in items if not normalize_label(x.get("label", False))]

        if len(pos_items) == 0 or len(neg_items) == 0:
            continue

        pos_indices = [int(x["global_idx"]) for x in pos_items]
        neg_indices = [int(x["global_idx"]) for x in neg_items]

        pos_embs = embs[pos_indices]
        neg_embs = embs[neg_indices]

        # embedding 已归一化，点积即 cosine similarity
        sim_matrix = neg_embs @ pos_embs.T

        max_sims = sim_matrix.max(axis=1)
        max_pos_offsets = sim_matrix.argmax(axis=1)

        for neg_i, neg_item in enumerate(neg_items):
            score = float(max_sims[neg_i])

            if score < threshold:
                continue

            evidence_id = neg_item.get("evidence_id", None)
            if evidence_id is None:
                continue

            evidence_id = str(evidence_id)
            pair_id = str(neg_item.get("pair_id", f"row_{row_idx}"))

            matched_pos = pos_items[int(max_pos_offsets[neg_i])]
            matched_pos_evidence_id = matched_pos.get("evidence_id", None)

            info = {
                "row_idx": row_idx,
                "pair_id": pair_id,
                "evidence_id": evidence_id,
                "similarity": score,
                "matched_pos_evidence_id": str(matched_pos_evidence_id)
                if matched_pos_evidence_id is not None
                else None,
                "neg_ev_idx": neg_item.get("ev_idx"),
                "matched_pos_ev_idx": matched_pos.get("ev_idx"),
                "neg_retrieved_pair_id": neg_item.get("retrieved_pair_id"),
                "matched_pos_retrieved_pair_id": matched_pos.get("retrieved_pair_id"),
            }

            delete_by_pair_id[pair_id][evidence_id] = info
            delete_by_row_idx[row_idx][evidence_id] = info
            duplicate_logs.append(info)

    print("=" * 80)
    print(f"Threshold: {threshold}")
    print(f"Duplicate false negatives to delete: {len(duplicate_logs)}")
    print(f"Affected queries: {len(set(x['row_idx'] for x in duplicate_logs))}")
    print("=" * 80)

    return delete_by_pair_id, delete_by_row_idx, duplicate_logs


def update_one_report_file(
    input_path,
    output_path,
    delete_by_pair_id,
    delete_by_row_idx,
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    total_results = 0
    kept_results = 0
    deleted_results = 0
    unmatched_results = 0

    delete_logs = []

    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:

        for row_idx, line in enumerate(fin):
            line = line.strip()
            if not line:
                continue

            data = json.loads(line)
            pair_id = str(data.get("pair_id", f"row_{row_idx}"))
            results = data.get("results", [])

            new_results = []

            for res_idx, res in enumerate(results):
                total_results += 1

                evidence_id = res.get("evidence_id", None)

                if evidence_id is None:
                    unmatched_results += 1
                    kept_results += 1
                    new_results.append(res)
                    continue

                evidence_id = str(evidence_id)

                delete_info = None
                match_type = None

                # 优先使用 pair_id + evidence_id
                if pair_id in delete_by_pair_id and evidence_id in delete_by_pair_id[pair_id]:
                    delete_info = delete_by_pair_id[pair_id][evidence_id]
                    match_type = "pair_id+evidence_id"

                # fallback: row_idx + evidence_id
                elif row_idx in delete_by_row_idx and evidence_id in delete_by_row_idx[row_idx]:
                    delete_info = delete_by_row_idx[row_idx][evidence_id]
                    match_type = "row_idx+evidence_id"

                if delete_info is None:
                    kept_results += 1
                    new_results.append(res)
                    continue

                deleted_results += 1

                delete_logs.append({
                    "file": os.path.basename(input_path),
                    "report_row_idx": row_idx,
                    "pair_id": pair_id,
                    "result_idx": res_idx,
                    "evidence_id": evidence_id,
                    "old_label": normalize_label(res.get("label", False)),
                    "score_in_report": get_score_from_res(res),
                    "rank": res.get("rank", ""),
                    "duplicate_similarity": delete_info.get("similarity"),
                    "matched_pos_evidence_id": delete_info.get("matched_pos_evidence_id"),
                    "neg_ev_idx": delete_info.get("neg_ev_idx"),
                    "matched_pos_ev_idx": delete_info.get("matched_pos_ev_idx"),
                    "match_type": match_type,
                })

            data["results"] = new_results
            data["duplicate_removed_from_v4"] = deleted_results > 0
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")

    summary = {
        "file": os.path.basename(input_path),
        "total_results": total_results,
        "kept_results": kept_results,
        "deleted_results": deleted_results,
        "unmatched_results": unmatched_results,
    }

    return summary, delete_logs


def save_csv(path, rows, fieldnames):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--embedding_path",
        type=str,
        default="dataset/test_relabel_probe/evidence_embeddings.npy",
        help="之前生成的 evidence embedding 文件"
    )
    parser.add_argument(
        "--meta_path",
        type=str,
        default="dataset/test_relabel_probe/evidence_meta.jsonl",
        help="之前生成的 evidence metadata 文件。建议使用原始 test.jsonl 生成的 meta，而不是 test_099 生成的 meta。"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="output/outdated",
        help="旧排序结果目录"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output/outdated_v2",
        help="删除重复 false negative 后的输出目录"
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*.jsonl",
        help="需要处理的文件匹配模式"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.99,
        help="false negative 与 query 内正例的最大相似度阈值"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    delete_by_pair_id, delete_by_row_idx, duplicate_logs = build_duplicate_delete_set(
        embedding_path=args.embedding_path,
        meta_path=args.meta_path,
        threshold=args.threshold,
    )

    duplicate_candidate_path = os.path.join(
        args.output_dir,
        "duplicate_false_negative_candidates.jsonl"
    )
    save_jsonl(duplicate_candidate_path, duplicate_logs)

    input_files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))

    if not input_files:
        raise FileNotFoundError(
            f"No jsonl files found in {args.input_dir} with pattern {args.pattern}"
        )

    all_summaries = []
    all_delete_logs = []

    for input_path in input_files:
        filename = os.path.basename(input_path)
        output_path = os.path.join(args.output_dir, filename)

        print(f"Processing: {filename}")

        summary, delete_logs = update_one_report_file(
            input_path=input_path,
            output_path=output_path,
            delete_by_pair_id=delete_by_pair_id,
            delete_by_row_idx=delete_by_row_idx,
        )

        all_summaries.append(summary)
        all_delete_logs.extend(delete_logs)

    summary_path = os.path.join(args.output_dir, "delete_duplicate_summary.csv")
    log_csv_path = os.path.join(args.output_dir, "delete_duplicate_log.csv")
    log_jsonl_path = os.path.join(args.output_dir, "delete_duplicate_log.jsonl")

    save_csv(
        summary_path,
        all_summaries,
        fieldnames=[
            "file",
            "total_results",
            "kept_results",
            "deleted_results",
            "unmatched_results",
        ],
    )

    save_csv(
        log_csv_path,
        all_delete_logs,
        fieldnames=[
            "file",
            "report_row_idx",
            "pair_id",
            "result_idx",
            "evidence_id",
            "old_label",
            "score_in_report",
            "rank",
            "duplicate_similarity",
            "matched_pos_evidence_id",
            "neg_ev_idx",
            "matched_pos_ev_idx",
            "match_type",
        ],
    )

    save_jsonl(log_jsonl_path, all_delete_logs)

    total_results = sum(x["total_results"] for x in all_summaries)
    total_kept = sum(x["kept_results"] for x in all_summaries)
    total_deleted = sum(x["deleted_results"] for x in all_summaries)
    total_unmatched = sum(x["unmatched_results"] for x in all_summaries)

    print("=" * 80)
    print(f"Input dir              : {args.input_dir}")
    print(f"Output dir             : {args.output_dir}")
    print(f"Files processed        : {len(input_files)}")
    print(f"Threshold              : {args.threshold}")
    print(f"Duplicate candidates   : {len(duplicate_logs)}")
    print(f"Total report results   : {total_results}")
    print(f"Kept report results    : {total_kept}")
    print(f"Deleted report results : {total_deleted}")
    print(f"Unmatched results      : {total_unmatched}")
    print(f"Candidate log saved to : {duplicate_candidate_path}")
    print(f"Summary saved to       : {summary_path}")
    print(f"Delete log CSV saved to: {log_csv_path}")
    print(f"Delete log JSONL saved : {log_jsonl_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()