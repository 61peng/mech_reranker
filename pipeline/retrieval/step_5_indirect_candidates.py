import argparse
import json
import os
from collections import defaultdict

import sys
from pathlib import Path as _Path

_REPO = _Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
from pipeline.paths import (  # noqa: E402
    REPO_ROOT as _PIPELINE_REPO_ROOT,
    dataset_path,
    resolve_path as resolve_data_path,
)

REPO_ROOT = str(_PIPELINE_REPO_ROOT)
DEFAULT_PAIR_DATA_ROOT = str(dataset_path("step1_pair_data"))
DEFAULT_RETRIEVED_FILENAME = "retrieved_pairs_Qwen3-Embedding-8B_top100.jsonl"
DEFAULT_MAX_EVIDENCES = 300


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


# dirname -> filenames; used to fill in source_path missing a DOI prefix
_dir_listing_cache = {}
# original source_path -> resolved real path (includes failed None)
_resolve_cache = {}


def _list_dir(dirname):
    if dirname not in _dir_listing_cache:
        try:
            _dir_listing_cache[dirname] = os.listdir(dirname)
        except OSError:
            _dir_listing_cache[dirname] = []
    return _dir_listing_cache[dirname]


def resolve_path(source_path, repo_root):
    """
    Resolve an evidence file path.
    Some retrieval results omit the DOI prefix in source_path
    (e.g. s42114-...json vs 10.1007_s42114-...json);
    fall back to basename / suffix matching within the same directory.
    """
    cache_key = (source_path, repo_root)
    if cache_key in _resolve_cache:
        return _resolve_cache[cache_key]

    candidates = []
    if source_path:
        candidates.append(source_path)
        if not os.path.isabs(source_path):
            # Map legacy output_file/... and dataset/... into data/
            try:
                candidates.append(str(resolve_data_path(source_path)))
            except Exception:
                pass
            candidates.append(os.path.join(repo_root, source_path))

    for path in candidates:
        if os.path.exists(path):
            _resolve_cache[cache_key] = path
            return path

    # Same-directory suffix fallback: basename or *_{basename}
    for path in candidates:
        dirname, basename = os.path.dirname(path), os.path.basename(path)
        if not dirname or not basename:
            continue
        for fn in _list_dir(dirname):
            if fn == basename or fn.endswith("_" + basename):
                resolved = os.path.join(dirname, fn)
                if os.path.exists(resolved):
                    _resolve_cache[cache_key] = resolved
                    return resolved

    _resolve_cache[cache_key] = None
    return None


file_cache = {}


def load_evidence_file(source_path, repo_root):
    real_path = resolve_path(source_path, repo_root)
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


def extract_evidences_from_pair(source_path, link, aspect_idx, repo_root):
    """
    Return all evidence for this aspect under the given pair:
    primary + secondary merged.
    """
    doc = load_evidence_file(source_path, repo_root)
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


def group_selected_queries_by_journal(selected_queries):
    grouped = defaultdict(list)
    for x in selected_queries:
        grouped[x["journal"]].append(x)
    return grouped


def load_retrieval_map_for_journal(journal, target_pair_ids, pair_data_root, retrieved_filename):
    """
    Load the retrieval file for a single journal,
    keeping only records whose query_pair_id is in target_pair_ids.
    Returns (retrieval_map, status_str).
    """
    retrieval_path = os.path.join(pair_data_root, journal, retrieved_filename)
    need = len(set(target_pair_ids))
    if not os.path.exists(retrieval_path):
        return {}, f"MISSING file  need={need}"

    retrieval_map = {}
    target_pair_ids = set(target_pair_ids)

    with open(retrieval_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            x = json.loads(line)
            qid = x["query_pair_id"]

            if qid in target_pair_ids:
                retrieval_map[qid] = x

    return retrieval_map, f"ok  need={need}  loaded={len(retrieval_map)}"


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
        "pair_text": (
            f"[CAUSE] {query.get('cause_aspect')}"
            f"[EFFECT] {query.get('effect_aspect')}"
        ),
        "num_evidences": len(all_evidences),
        "evidences": all_evidences
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build indirect candidate sets: expand retrieved similar relations into evidences."
    )
    parser.add_argument(
        "--selected",
        required=True,
        help="Selected query jsonl (e.g. selected_train_queries.jsonl)",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output jsonl path",
    )
    parser.add_argument(
        "--max-evidences",
        type=int,
        default=DEFAULT_MAX_EVIDENCES,
        help=f"Max evidences per query (default: {DEFAULT_MAX_EVIDENCES})",
    )
    parser.add_argument(
        "--pair-data-root",
        default=DEFAULT_PAIR_DATA_ROOT,
        help=f"Root of per-journal pair/retrieval data (default: {DEFAULT_PAIR_DATA_ROOT})",
    )
    parser.add_argument(
        "--retrieved-filename",
        default=DEFAULT_RETRIEVED_FILENAME,
        help=f"Retrieval filename under each journal (default: {DEFAULT_RETRIEVED_FILENAME})",
    )
    parser.add_argument(
        "--repo-root",
        default=REPO_ROOT,
        help=f"Repo root for resolving relative source_path (default: {REPO_ROOT})",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    selected_queries = load_jsonl(args.selected)
    grouped_queries = group_selected_queries_by_journal(selected_queries)

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    print(f"selected_queries = {len(selected_queries)}")
    print(f"journals = {len(grouped_queries)}")
    print(f"max_evidences = {args.max_evidences}")
    print(f"pair_data_root = {args.pair_data_root}")
    print(f"retrieved_filename = {args.retrieved_filename}")
    print(f"output = {args.output}")

    # Phase 1: finish loading retrieval for all journals first; print logs together
    print("\n=== Loading retrieval maps ===")
    journal_retrieval = {}
    name_width = max((len(j) for j in grouped_queries), default=10)
    for journal, queries in grouped_queries.items():
        target_pair_ids = [x["pair_id"] for x in queries]
        retrieval_map, status = load_retrieval_map_for_journal(
            journal,
            target_pair_ids,
            args.pair_data_root,
            args.retrieved_filename,
        )
        journal_retrieval[journal] = retrieval_map
        print(f"  {journal:<{name_width}}  {status}", flush=True)
    print(f"Loaded {len(journal_retrieval)} journals.\n", flush=True)

    # Phase 2: expand evidence; print progress only
    print("=== Building evidence dataset ===")
    missing_retrieval_count = 0
    missing_positive_count = 0
    processed_count = 0

    with open(args.output, "w", encoding="utf-8") as fout:
        for journal, queries in grouped_queries.items():
            retrieval_map = journal_retrieval[journal]

            for query in queries:
                query_pair_id = query["pair_id"]
                retrieved_item = retrieval_map.get(query_pair_id)

                if retrieved_item is None:
                    missing_retrieval_count += 1
                    print(f"[WARN] missing retrieved results for {query_pair_id}")

                    output_item = build_output_item(query, [])
                    fout.write(json.dumps(output_item, ensure_ascii=False) + "\n")
                    processed_count += 1
                    continue

                all_evidences = []
                evidence_id = 0

                for hit in retrieved_item["top_k_results"]:
                    hit_pair_id = hit["pair_id"]
                    hit_link = normalize_link(hit["link"])
                    hit_aspect_idx = hit["aspect_idx"]
                    hit_source_path = hit["source_path"]
                    hit_rank = hit["rank"]
                    hit_score = hit["score"]

                    evs = extract_evidences_from_pair(
                        source_path=hit_source_path,
                        link=hit_link,
                        aspect_idx=hit_aspect_idx,
                        repo_root=args.repo_root,
                    )

                    label = (hit_pair_id == query_pair_id)

                    for ev in evs:
                        item = dict(ev)
                        item["evidence_id"] = evidence_id
                        item["label"] = label
                        item["retrieved_rank"] = hit_rank
                        item["retrieved_score"] = hit_score
                        item["retrieved_pair_id"] = hit_pair_id
                        item["retrieved_doi"] = hit["doi"]
                        item["retrieved_link"] = hit_link
                        item["retrieved_aspect_idx"] = hit_aspect_idx
                        item["retrieved_source_path"] = hit_source_path

                        all_evidences.append(item)
                        evidence_id += 1

                        if len(all_evidences) >= args.max_evidences:
                            break

                    if len(all_evidences) >= args.max_evidences:
                        break

                if not any(x["label"] is True for x in all_evidences):
                    missing_positive_count += 1
                    print(f"[WARN] no positive evidence found for {query_pair_id}")

                output_item = build_output_item(query, all_evidences)
                fout.write(json.dumps(output_item, ensure_ascii=False) + "\n")

                processed_count += 1
                if processed_count % 50 == 0:
                    print(
                        f"processed {processed_count}/{len(selected_queries)} | "
                        f"missing_retrieval={missing_retrieval_count} | "
                        f"missing_positive={missing_positive_count}"
                    )

            del journal_retrieval[journal]

    print(f"\nSaved to {args.output}")
    print(f"missing_retrieval_count = {missing_retrieval_count}")
    print(f"missing_positive_count = {missing_positive_count}")


if __name__ == "__main__":
    main()
