import os
import json
import glob
import hashlib
from typing import Any, Dict, List, Optional


def normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return " ".join(str(text).strip().split())


def build_pair_text(link: str, cause: str, effect: str) -> str:
    return f"[LINK] {link} [CAUSE] {cause} [EFFECT] {effect}"


def make_pair_id(doi: str, link: str, cause: str, effect: str, aspect_idx: int) -> str:
    raw = f"{doi}|||{link}|||{cause}|||{effect}|||{aspect_idx}"
    short_hash = hashlib.md5(raw.encode("utf-8")).hexdigest()[:12]
    safe_link = link.replace(" ", "").replace("/", "_")
    return f"{doi}__{safe_link}__{aspect_idx}__{short_hash}"


def extract_pairs_from_file(json_path: str, journal: str) -> List[Dict[str, Any]]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    doi = normalize_text(data.get("doi"))
    if not doi == "j.jmst.2020.10.063":
        return []
    content = data.get("content", {})
    all_pairs = []

    if not isinstance(content, dict):
        return all_pairs

    for link_name, link_block in content.items():
        if not isinstance(link_block, dict):
            continue

        link = normalize_text(link_block.get("link", link_name))
        aspects = link_block.get("aspects", [])

        if not isinstance(aspects, list):
            continue

        for aspect_idx, aspect_item in enumerate(aspects):
            if not isinstance(aspect_item, dict):
                continue

            method_block = aspect_item.get("aspect", {})
            if not isinstance(method_block, dict):
                continue
            
            evidence_block = aspect_item.get("evidence", {})
            if not isinstance(evidence_block, dict):
                continue
            
            evidence = evidence_block.get("evidence", {})
            if len(evidence) == 0:
                continue
            
            cause = normalize_text(method_block.get("cause_aspect"))
            effect = normalize_text(method_block.get("effect_aspect"))

            if not cause or not effect:
                continue

            pair_id = make_pair_id(
                doi=doi,
                link=link,
                cause=cause,
                effect=effect,
                aspect_idx=aspect_idx
            )

            pair_text = build_pair_text(link=link, cause=cause, effect=effect)

            record = {
                "pair_id": pair_id,
                "doi": doi,
                "journal": journal,
                "source_file": os.path.basename(json_path),
                "source_path": json_path,
                "link": link,
                "aspect_idx": aspect_idx,
                "cause_aspect": cause,
                "effect_aspect": effect,
                "pair_text": pair_text
            }

            all_pairs.append(record)

    return all_pairs


def process_one_journal(journal_dir: str, output_root: str) -> None:
    journal = os.path.basename(journal_dir.rstrip("/"))
    evidence_dir = os.path.join(journal_dir, "json", "evidence")

    if not os.path.isdir(evidence_dir):
        print(f"[SKIP] No evidence dir: {evidence_dir}")
        return

    json_files = sorted(glob.glob(os.path.join(evidence_dir, "*.json")))
    if not json_files:
        print(f"[SKIP] No json files in: {evidence_dir}")
        return

    out_dir = os.path.join(output_root, journal)
    os.makedirs(out_dir, exist_ok=True)
    output_jsonl = os.path.join(out_dir, "pair_dataset.jsonl")

    total_files = 0
    total_pairs = 0

    with open(output_jsonl, "r", encoding="utf-8") as fout:
        for json_path in json_files:
            try:
                pairs = extract_pairs_from_file(json_path, journal)
                # for record in pairs:
                #     fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_files += 1
                total_pairs += len(pairs)
            except Exception as e:
                print(f"[ERROR] Failed to process {json_path}: {e}")

    print(f"[DONE] journal={journal} files={total_files} pairs={total_pairs}")
    print(f"       saved to {output_jsonl}")


def build_all_journals(input_root: str, output_root: str) -> None:
    os.makedirs(output_root, exist_ok=True)

    journal_dirs = sorted([
        os.path.join(input_root, d)
        for d in os.listdir(input_root)
        if os.path.isdir(os.path.join(input_root, d))
    ])

    for journal_dir in journal_dirs:
        # Legacy debug filter: only one journal (kept to preserve prior behavior).
        if os.path.basename(journal_dir) != "Journal_of_Materials_Science_&_Technology":
            continue
        process_one_journal(journal_dir, output_root)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    _REPO = Path(__file__).resolve().parents[2]
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    from pipeline.paths import dataset_path, output_root as of_root

    input_root = str(of_root())
    output_root = str(dataset_path("pair_data"))
    build_all_journals(input_root, output_root)