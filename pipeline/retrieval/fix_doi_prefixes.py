"""
Fill missing publisher prefixes on DOIs across dataset JSON/JSONL.

Builds bare→full map from step1 pair_dataset + output_file evidence filenames,
then rewrites doi / pair_id / source_path-like fields in place (via temp file).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

DOI_KEYS = {
    "doi",
    "retrieved_doi",
    "source_doi",
    "target_doi",
    "query_doi",
}
ID_KEYS = {
    "pair_id",
    "query_pair_id",
    "retrieved_pair_id",
    "source_pair_id",
    "target_pair_id",
    "deleted_neg_retrieved_pair_id",
    "changed_neg_retrieved_pair_id",
}
PATH_KEYS = {
    "source_path",
    "retrieved_source_path",
    "source_file",
    "mechanism_path",
}


def is_prefixed(doi: str) -> bool:
    d = (doi or "").strip()
    return d.startswith("10.")


def bare_key(doi: str) -> str:
    d = (doi or "").strip()
    if not d:
        return ""
    if d.startswith("10.") and "_" in d:
        return d.split("_", 1)[1]
    if d.startswith("10.") and "/" in d:
        return d.split("/", 1)[1].replace("/", "_")
    return d


def build_doi_map(
    pair_data_root: Optional[str] = None,
    output_root: Optional[str] = None,
) -> Dict[str, str]:
    if pair_data_root is None or output_root is None:
        _repo = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        if _repo not in sys.path:
            sys.path.insert(0, _repo)
        from pipeline.paths import dataset_path, output_root as of_root

        if pair_data_root is None:
            pair_data_root = str(dataset_path("step1_pair_data"))
        if output_root is None:
            output_root = str(of_root())
    full_by_bare: Dict[str, str] = {}
    conflicts = 0

    def add(doi: str):
        nonlocal conflicts
        if not is_prefixed(doi):
            return
        b = bare_key(doi)
        if not b:
            return
        prev = full_by_bare.get(b)
        if prev and prev != doi:
            conflicts += 1
        else:
            full_by_bare[b] = doi

    if os.path.isdir(pair_data_root):
        for journal in os.listdir(pair_data_root):
            path = os.path.join(pair_data_root, journal, "pair_dataset.jsonl")
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    x = json.loads(line)
                    add(str(x.get("doi") or ""))

    if os.path.isdir(output_root):
        for journal in os.listdir(output_root):
            ev_dir = os.path.join(output_root, journal, "json", "evidence")
            if not os.path.isdir(ev_dir):
                continue
            for fn in os.listdir(ev_dir):
                if fn.endswith(".json"):
                    add(fn[:-5])

    if conflicts:
        print(f"[WARN] doi map conflicts: {conflicts}", file=sys.stderr)
    return full_by_bare


def fix_doi(doi: Optional[str], mapping: Dict[str, str]) -> Tuple[Optional[str], bool]:
    if doi is None:
        return doi, False
    if not isinstance(doi, str):
        return doi, False
    raw = doi.strip()
    if not raw or is_prefixed(raw):
        return doi, False
    full = mapping.get(bare_key(raw))
    if not full:
        return doi, False
    # preserve original whitespace style only if needed; use canonical full
    return full, True


def fix_id(pid: Optional[str], mapping: Dict[str, str]) -> Tuple[Optional[str], bool]:
    if pid is None or not isinstance(pid, str) or not pid:
        return pid, False
    if "__" not in pid:
        return fix_doi(pid, mapping)
    doi_part, rest = pid.split("__", 1)
    new_doi, ch = fix_doi(doi_part, mapping)
    if not ch:
        return pid, False
    return f"{new_doi}__{rest}", True


def fix_path(path: Optional[str], mapping: Dict[str, str]) -> Tuple[Optional[str], bool]:
    if path is None or not isinstance(path, str) or not path:
        return path, False
    changed = False
    dirname, basename = os.path.split(path)
    stem, ext = os.path.splitext(basename)
    # evidence/mechanism json basename may be bare doi
    new_stem, ch = fix_doi(stem, mapping)
    if ch:
        basename = new_stem + ext
        changed = True
        path = os.path.join(dirname, basename) if dirname else basename
    # also fix bare doi segment elsewhere? usually basename is enough
    return path, changed


def fix_obj(obj: Any, mapping: Dict[str, str], stats: Counter) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in DOI_KEYS and isinstance(v, str):
                nv, ch = fix_doi(v, mapping)
                if ch:
                    stats["doi"] += 1
                out[k] = nv
            elif k in ID_KEYS and isinstance(v, str):
                nv, ch = fix_id(v, mapping)
                if ch:
                    stats["id"] += 1
                out[k] = nv
            elif k in PATH_KEYS and isinstance(v, str):
                nv, ch = fix_path(v, mapping)
                if ch:
                    stats["path"] += 1
                out[k] = nv
            else:
                out[k] = fix_obj(v, mapping, stats)
        return out
    if isinstance(obj, list):
        return [fix_obj(x, mapping, stats) for x in obj]
    return obj


def iter_target_files(roots: List[str]) -> Iterable[str]:
    skip_dir_names = {".git", "__pycache__", "node_modules"}
    for root in roots:
        if os.path.isfile(root):
            yield root
            continue
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in skip_dir_names]
            for fn in filenames:
                if fn.endswith(".bak") or ".bak_" in fn or fn.endswith(".tmp"):
                    continue
                # skip numpy / huge embedding binaries
                if fn.endswith((".npy", ".npz", ".png", ".jpg", ".pdf", ".zip")):
                    continue
                if fn.endswith((".jsonl", ".json")):
                    yield os.path.join(dirpath, fn)


def process_jsonl(path: str, mapping: Dict[str, str], dry_run: bool) -> Counter:
    stats: Counter = Counter()
    tmp = path + ".doi_fix.tmp"
    n_lines = 0
    n_changed_lines = 0
    with open(path, "r", encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                fout.write(line)
                continue
            n_lines += 1
            obj = json.loads(line)
            before = stats.copy()
            obj2 = fix_obj(obj, mapping, stats)
            line_changed = stats != before
            if line_changed:
                n_changed_lines += 1
            fout.write(json.dumps(obj2, ensure_ascii=False) + "\n")
            if n_lines % 20000 == 0:
                print(f"  ... {path}: {n_lines} lines", flush=True)
    stats["lines"] = n_lines
    stats["changed_lines"] = n_changed_lines
    if dry_run:
        os.remove(tmp)
    else:
        if n_changed_lines == 0 and stats["doi"] == 0 and stats["id"] == 0 and stats["path"] == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, path)
    return stats


def process_json(path: str, mapping: Dict[str, str], dry_run: bool) -> Counter:
    stats: Counter = Counter()
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    obj2 = fix_obj(obj, mapping, stats)
    stats["files"] = 1
    stats["changed_files"] = int(
        stats["doi"] + stats["id"] + stats["path"] > 0
    )
    if dry_run or stats["changed_files"] == 0:
        return stats
    tmp = path + ".doi_fix.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj2, f, ensure_ascii=False)
        # keep compact for large per_query; indent only for small
        pass
    # rewrite with indent if small
    size = os.path.getsize(path)
    with open(tmp, "w", encoding="utf-8") as f:
        if size < 5_000_000:
            json.dump(obj2, f, ensure_ascii=False, indent=2)
        else:
            json.dump(obj2, f, ensure_ascii=False)
    os.replace(tmp, path)
    return stats


def rename_pair_id_files(dirpath: str, mapping: Dict[str, str], dry_run: bool) -> int:
    """Rename files whose basename starts with a bare-doi pair_id."""
    if not os.path.isdir(dirpath):
        return 0
    n = 0
    for fn in list(os.listdir(dirpath)):
        if not fn.endswith(".json"):
            continue
        stem = fn[:-5]
        new_stem, ch = fix_id(stem, mapping)
        if not ch or new_stem == stem:
            continue
        src = os.path.join(dirpath, fn)
        dst = os.path.join(dirpath, new_stem + ".json")
        if os.path.exists(dst):
            print(f"[WARN] rename target exists, skip: {dst}")
            continue
        print(f"  rename {fn} -> {os.path.basename(dst)}")
        if not dry_run:
            os.rename(src, dst)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--roots",
        nargs="+",
        default=[
            "data/pipeline_output/retrieval/step4_selected_query",
            "data/pipeline_output/retrieval/step5_build_dataset",
            "data/pipeline_output/retrieval/step6_false_negtive",
            "data/pipeline_output/retrieval/step7_relabel_dataset",
            "data/pipeline_output/retrieval/step1_pair_data",
            "data/pipeline_output/training/train_qwen3_listwise_v1.jsonl",
            "data/pipeline_output/training/train_qwen3_listwise_v2.jsonl",
            "data/pipeline_output/training/train_reranker.jsonl",
            "data/pipeline_output/training/constractive",
            "data/pipeline_output/training/link_classification",
            "data/pipeline_output/training/biencoder_pairs",
            "data/pipeline_output/training/query_link_classification",
            "data/pipeline_output/training/query_link_classification_v1",
        ],
    )
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--skip_retrieved", action="store_true", help="Skip retrieved_pairs_*.jsonl")
    ap.add_argument("--only_glob_substr", default=None, help="Only process paths containing this")
    args = ap.parse_args()

    print("Building DOI map...")
    mapping = build_doi_map()
    print(f"DOI map size: {len(mapping)}")

    files = sorted(set(iter_target_files(args.roots)))
    if args.only_glob_substr:
        files = [p for p in files if args.only_glob_substr in p]
    if args.skip_retrieved:
        files = [p for p in files if "retrieved_pairs" not in os.path.basename(p)]

    print(f"Files to scan: {len(files)}")
    total = Counter()
    for i, path in enumerate(files, 1):
        try:
            size = os.path.getsize(path)
        except OSError:
            continue
        print(f"[{i}/{len(files)}] ({size/1e6:.1f}MB) {path}", flush=True)
        try:
            if path.endswith(".jsonl"):
                st = process_jsonl(path, mapping, args.dry_run)
            else:
                st = process_json(path, mapping, args.dry_run)
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            total["errors"] += 1
            continue
        ch = st.get("changed_lines", st.get("changed_files", 0))
        print(
            f"  changed_lines/files={ch} doi={st.get('doi',0)} id={st.get('id',0)} path={st.get('path',0)}",
            flush=True,
        )
        total.update(st)

    # rename per_query files keyed by pair_id
    for pq in [
        "data/pipeline_output/retrieval/step6_false_negtive/train/runs/qwen3.8-27b-fp8/per_query",
        "data/pipeline_output/retrieval/step6_false_negtive/test/revision/human_check_fn/runs/qwen3.8-27b-fp8/per_query",
        "data/pipeline_output/retrieval/step6_false_negtive/test/revision/human_check_fn/runs/gemma-4-31B-it/per_query",
    ]:
        n = rename_pair_id_files(pq, mapping, args.dry_run)
        print(f"Renamed per_query files in {pq}: {n}")
        total["renamed_files"] += n

    print("\n=== TOTAL ===")
    print(dict(total))
    report_path = "data/pipeline_output/retrieval/doi_prefix_fix_report.json"
    if not args.dry_run:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump({"map_size": len(mapping), "stats": dict(total)}, f, indent=2)
        print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
