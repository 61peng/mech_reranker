import os
import json
import random
from collections import defaultdict

SELECTED_QUERIES_PATH = "data/pipeline_output/retrieval/selected_test_queries.jsonl"
OUTPUT_PATH = "data/pipeline_output/retrieval/step5_build_dataset/origin_draft/test_easy.jsonl"

PAIR_DATA_ROOT = "/public/home/lab2/project/evid_ident/pair_data"
REPO_ROOT = "/public/home/lab2/project/evid_ident"

MAX_EVIDENCES = 200
SEED = 42


def normalize_link(link):
    link = link.strip()
    link = link.replace("->", "→")
    link = " ".join(link.split())
    link = link.replace(" → ", "→").replace("→", " → ")
    link = " ".join(link.split())
    return link


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                x = json.loads(line)
                if "link" in x and x["link"] is not None:
                    x["link"] = normalize_link(x["link"])
                data.append(x)
    return data


def resolve_path(source_path):
    if os.path.exists(source_path):
        return source_path

    full_path = os.path.join(REPO_ROOT, source_path)
    if os.path.exists(full_path):
        return full_path

    return None


file_cache = {}


def load_evidence_file(source_path):
    real_path = resolve_path(source_path)
    if real_path is None:
        return None

    if real_path not in file_cache:
        try:
            with open(real_path, "r", encoding="utf-8") as f:
                file_cache[real_path] = json.load(f)
        except Exception as e:
            print(f"[WARN] load failed: {real_path} | {e}")
            file_cache[real_path] = None

    return file_cache[real_path]


def find_link_content(content, target_link):
    if target_link in content:
        return content[target_link]

    for k, v in content.items():
        if normalize_link(k) == target_link:
            return v
    return None


def extract_evidences_from_pair(source_path, link, aspect_idx):
    """
    Return all evidence for this aspect under the given pair:
    primary + secondary merged.
    """
    doc = load_evidence_file(source_path)
    if doc is None:
        return []

    content = doc.get("content", {})
    link_content = find_link_content(content, link)
    if link_content is None:
        return []

    aspects = link_content.get("aspects", [])
    if aspect_idx < 0 or aspect_idx >= len(aspects):
        return []

    aspect_item = aspects[aspect_idx]
    ev_root = aspect_item.get("evidence", {}).get("evidence", {})

    primary = ev_root.get("primary_evidence", [])
    secondary = ev_root.get("secondary_evidence", [])

    merged = []

    for x in primary:
        item = dict(x)
        item["type"] = "primary"
        merged.append(item)

    for x in secondary:
        item = dict(x)
        item["type"] = "secondary"
        merged.append(item)

    return merged


def build_pair_pool_from_pair_data_root(pair_data_root):
    """
    Scan pair_data/*/pair_dataset.jsonl
    and build a pool of all pairs available as negative sources.
    """
    pool = []

    for journal in sorted(os.listdir(pair_data_root)):
        journal_dir = os.path.join(pair_data_root, journal)
        if not os.path.isdir(journal_dir):
            continue

        pair_dataset_path = os.path.join(journal_dir, "pair_dataset.jsonl")
        if not os.path.exists(pair_dataset_path):
            print(f"[WARN] missing pair_dataset.jsonl: {pair_dataset_path}")
            continue

        print(f"Loading pair pool from: {pair_dataset_path}")
        part = load_jsonl(pair_dataset_path)
        pool.extend(part)

    print(f"Total pair pool size: {len(pool)}")
    return pool


def build_output_item(query, all_evidences):
    return {
        "pair_id": query["pair_id"],
        "doi": query["doi"],
        "journal": query["journal"],
        "source_file": query.get("source_file"),
        "source_path": query.get("source_path"),
        "link": query["link"],
        "aspect_idx": query["aspect_idx"],
        "cause_aspect": query.get("cause_aspect"),
        "effect_aspect": query.get("effect_aspect"),
        "pair_text": query.get("pair_text"),
        "num_evidences": len(all_evidences),
        "evidences": all_evidences
    }


def main():
    random.seed(SEED)

    selected_queries = load_jsonl(SELECTED_QUERIES_PATH)
    pair_pool = build_pair_pool_from_pair_data_root(PAIR_DATA_ROOT)

    print(f"Loaded selected queries: {len(selected_queries)}")
    print(f"Loaded pair pool: {len(pair_pool)}")

    missing_positive_count = 0
    insufficient_negative_count = 0

    with open(OUTPUT_PATH, "w", encoding="utf-8") as fout:
        for idx, query in enumerate(selected_queries):
            query_pair_id = query["pair_id"]

            # 1) Positives: all evidence from the query's own pair
            positive_evidences_raw = extract_evidences_from_pair(
                source_path=query["source_path"],
                link=query["link"],
                aspect_idx=query["aspect_idx"]
            )

            all_evidences = []
            evidence_id = 0

            for ev in positive_evidences_raw:
                item = dict(ev)
                item["evidence_id"] = evidence_id
                item["label"] = True
                item["retrieved_rank"] = 1
                item["retrieved_score"] = None
                item["retrieved_pair_id"] = query["pair_id"]
                item["retrieved_doi"] = query["doi"]
                item["retrieved_link"] = query["link"]
                item["retrieved_aspect_idx"] = query["aspect_idx"]
                item["retrieved_source_path"] = query["source_path"]
                all_evidences.append(item)
                evidence_id += 1

            if len(positive_evidences_raw) == 0:
                missing_positive_count += 1
                print(f"[WARN] no positive evidence found for {query_pair_id}")

            # 2) Negatives: sample from the global pair pool, excluding the query's own pair
            negative_candidates = [x for x in pair_pool if x["pair_id"] != query_pair_id]
            random.shuffle(negative_candidates)

            for neg_pair in negative_candidates:
                if len(all_evidences) >= MAX_EVIDENCES:
                    break

                neg_evs = extract_evidences_from_pair(
                    source_path=neg_pair["source_path"],
                    link=neg_pair["link"],
                    aspect_idx=neg_pair["aspect_idx"]
                )

                if not neg_evs:
                    continue

                for ev in neg_evs:
                    item = dict(ev)
                    item["evidence_id"] = evidence_id
                    item["label"] = False
                    item["retrieved_rank"] = None
                    item["retrieved_score"] = None
                    item["retrieved_pair_id"] = neg_pair["pair_id"]
                    item["retrieved_doi"] = neg_pair["doi"]
                    item["retrieved_link"] = neg_pair["link"]
                    item["retrieved_aspect_idx"] = neg_pair["aspect_idx"]
                    item["retrieved_source_path"] = neg_pair["source_path"]
                    all_evidences.append(item)
                    evidence_id += 1

                    if len(all_evidences) >= MAX_EVIDENCES:
                        break

            if len(all_evidences) < MAX_EVIDENCES:
                insufficient_negative_count += 1
                print(
                    f"[WARN] query {query_pair_id} only got {len(all_evidences)} evidences, "
                    f"less than {MAX_EVIDENCES}"
                )

            output_item = build_output_item(query, all_evidences)
            fout.write(json.dumps(output_item, ensure_ascii=False) + "\n")

            if (idx + 1) % 50 == 0:
                print(
                    f"processed {idx + 1}/{len(selected_queries)} | "
                    f"missing_positive={missing_positive_count} | "
                    f"insufficient_negative={insufficient_negative_count}"
                )

    print(f"\nSaved to {OUTPUT_PATH}")
    print(f"missing_positive_count = {missing_positive_count}")
    print(f"insufficient_negative_count = {insufficient_negative_count}")


if __name__ == "__main__":
    main()