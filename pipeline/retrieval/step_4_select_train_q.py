"""
Select training queries at three leakage-control levels (test set fixed).

Levels
------
query   : exclude test pair_id only; keep journal + link coverage (current v2).
paper   : exclude test pair_id and test DOI; keep journal + link coverage.
journal : train on a subset of journals only; exclude test pair_id and test DOI;
          no per-journal quota (link coverage kept). Held-out journals in the
          fixed test set can be reported as cross-journal generalization.
"""

import argparse
import json
import os
import random
from collections import Counter
from typing import Any, Dict, List, Optional, Set

PAIR_DATASET_PATH = "pair_data"
TEST_Q_PATH = "data/pipeline_output/retrieval/selected_test_queries.jsonl"

TARGET_SIZE = 8000
MIN_PER_JOURNAL = 400
MIN_PER_LINK = 800
SEED = 42

JOURNALS = [
    "Advanced_Composites_and_Hybrid_Materials",
    "Bioactive_Materials",
    "Journal_of_Advanced_Ceramics",
    "Journal_of_Magnesium_and_Alloys",
    "Journal_of_Materials_Science_&_Technology",
    "Materials_Characterization",
    "Nano_Letters",
    "Nature_Materials",
    "Progress_in_Materials_Science",
    "Progress_in_Organic_Coatings",
    "Advanced_Energy_Materials",
    "Advanced_Functional_Materials",
    "Rare_Metals",
    "Biomaterials",
    "Acta_Materialia",
    "Advanced_Materials",
]

# Default 8 train journals for journal-level (larger pools; override via CLI).
# Remaining 8 journals appear only in the fixed test set → cross-journal eval.
DEFAULT_JOURNAL_LEVEL_JOURNALS = [
    "Acta_Materialia",
    "Advanced_Materials",
    "Biomaterials",
    "Advanced_Functional_Materials",
    "Nano_Letters",
    "Materials_Characterization",
    "Advanced_Energy_Materials",
    "Nature_Materials",
]

LINKS = [
    "Structure → Property",
    "Processing → Structure",
    "Processing → Property",
    "Structure → Structure",
    "Property → Performance",
    "Processing → Performance",
    "Structure → Performance",
]

DEFAULT_OUTPUT = {
    "query": "data/pipeline_output/retrieval/step4_selected_query/selected_train_queries_query_level.jsonl",
    "paper": "data/pipeline_output/retrieval/step4_selected_query/selected_train_queries_paper_level.jsonl",
    "journal": "data/pipeline_output/retrieval/step4_selected_query/selected_train_queries_journal_level.jsonl",
}


def normalize_link(link: str) -> str:
    link = link.strip()
    link = link.replace("->", "→")
    link = " ".join(link.split())
    link = link.replace(" → ", "→").replace("→", " → ")
    link = " ".join(link.split())
    return link


def load_pair_pool(path: str, journals: List[str]) -> List[Dict[str, Any]]:
    data = []
    for journal in journals:
        file_path = os.path.join(path, journal, "pair_dataset.jsonl")
        if not os.path.exists(file_path):
            alt = os.path.join("dataset", "pair_data", journal, "pair_dataset.jsonl")
            if os.path.exists(alt):
                file_path = alt
            else:
                print(f"Warning: {file_path} does not exist")
                continue
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                x = json.loads(line)
                x["link"] = normalize_link(x["link"])
                x["journal"] = journal
                data.append(x)
    return data


def load_test_queries(path: str) -> List[Dict[str, Any]]:
    data = []
    if not os.path.exists(path):
        print(f"Warning: {path} does not exist")
        return data
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            x = json.loads(line)
            if "link" in x and x["link"] is not None:
                x["link"] = normalize_link(x["link"])
            data.append(x)
    return data


def print_distribution(records: List[Dict[str, Any]], title: str, journals: List[str]):
    journal_counter = Counter([x["journal"] for x in records])
    link_counter = Counter([x["link"] for x in records])

    print(f"\n===== {title}: Journal Distribution =====")
    for j in journals:
        print(f"{j}: {journal_counter[j]}")
    other = sum(c for j, c in journal_counter.items() if j not in journals)
    if other:
        print(f"[other journals]: {other}")

    print(f"\n===== {title}: Link Distribution =====")
    for link in LINKS:
        print(f"{link}: {link_counter[link]}")
    extra_links = {k: v for k, v in link_counter.items() if k not in LINKS}
    if extra_links:
        print(f"[other links]: {extra_links}")


def check_source_distribution(
    records: List[Dict[str, Any]],
    journals: List[str],
    min_per_journal: Optional[int],
    min_per_link: int,
):
    journal_counter = Counter([x["journal"] for x in records])
    link_counter = Counter([x["link"] for x in records])

    print("\n===== Source Dataset Coverage Check =====")
    if min_per_journal is not None:
        for j in journals:
            if journal_counter[j] < min_per_journal:
                raise ValueError(
                    f"Journal {j} has only {journal_counter[j]} samples, fewer than {min_per_journal}"
                )
    for link in LINKS:
        if link_counter[link] < min_per_link:
            raise ValueError(
                f"Link {link} has only {link_counter[link]} samples, fewer than {min_per_link}"
            )
    print("Source data coverage requirements are satisfied.")


def select_queries(
    data: List[Dict[str, Any]],
    journals: List[str],
    target_size: int,
    min_per_journal: Optional[int],
    min_per_link: int,
    seed: int,
) -> List[Dict[str, Any]]:
    random.seed(seed)
    data = data[:]
    random.shuffle(data)

    selected = []
    selected_ids = set()
    journal_count: Counter = Counter()
    link_count: Counter = Counter()

    # 1) optional per-journal quota
    if min_per_journal is not None:
        for journal in journals:
            journal_samples = [
                x for x in data
                if x["journal"] == journal and x["pair_id"] not in selected_ids
            ]
            if len(journal_samples) < min_per_journal:
                raise ValueError(
                    f"Insufficient samples for journal {journal}: {len(journal_samples)} < {min_per_journal}"
                )
            chosen = journal_samples[:min_per_journal]
            for x in chosen:
                selected.append(x)
                selected_ids.add(x["pair_id"])
                journal_count[x["journal"]] += 1
                link_count[x["link"]] += 1
        print(f"Finished journal coverage selection, current selected = {len(selected)}")
    else:
        print("Skipping journal coverage quota (journal-level)")

    # 2) per-link quota
    for link in LINKS:
        need = max(0, min_per_link - link_count[link])
        if need == 0:
            continue
        link_samples = [
            x for x in data
            if x["link"] == link and x["pair_id"] not in selected_ids
        ]
        if len(link_samples) < need:
            raise ValueError(f"Link {link} still needs {need} samples, but only {len(link_samples)} remain")
        chosen = link_samples[:need]
        for x in chosen:
            selected.append(x)
            selected_ids.add(x["pair_id"])
            journal_count[x["journal"]] += 1
            link_count[x["link"]] += 1
    print(f"Finished link coverage selection, current selected = {len(selected)}")

    # 3) fill to target_size
    remaining = [x for x in data if x["pair_id"] not in selected_ids]
    need_more = target_size - len(selected)
    if need_more < 0:
        raise ValueError(
            f"Coverage constraints alone already exceed {target_size} samples; currently {len(selected)}"
        )
    if need_more > len(remaining):
        raise ValueError(
            f"Need {need_more} more samples to reach {target_size}, but only {len(remaining)} remain"
        )

    chosen = remaining[:need_more]
    for x in chosen:
        selected.append(x)
        selected_ids.add(x["pair_id"])
        journal_count[x["journal"]] += 1
        link_count[x["link"]] += 1

    if len(selected) != target_size:
        raise ValueError(f"Final selected count is not {target_size}, but {len(selected)}")

    return selected


def save_jsonl(data: List[Dict[str, Any]], path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def report_overlap(
    selected: List[Dict[str, Any]],
    test_queries: List[Dict[str, Any]],
    train_journals: List[str],
):
    train_ids = {x["pair_id"] for x in selected}
    test_ids = {x["pair_id"] for x in test_queries}
    train_dois = {x["doi"] for x in selected}
    test_dois = {x["doi"] for x in test_queries}
    train_texts = {x.get("pair_text", "") for x in selected}
    test_texts = {x.get("pair_text", "") for x in test_queries}

    shared_dois = train_dois & test_dois
    test_same_journal = [x for x in test_queries if x["journal"] in train_journals]
    test_cross_journal = [x for x in test_queries if x["journal"] not in train_journals]

    print("\n===== Overlap / Split Audit (for reviewer) =====")
    print(f"pair_id overlap: {len(train_ids & test_ids)}")
    print(f"pair_text exact overlap: {len(train_texts & test_texts)}")
    print(f"DOI overlap (same-paper): {len(shared_dois)}")
    print(
        f"test queries on shared DOIs: "
        f"{sum(1 for x in test_queries if x['doi'] in shared_dois)} / {len(test_queries)}"
    )
    print(f"train journals ({len(train_journals)}): {train_journals}")
    print(
        f"test same-journal queries: {len(test_same_journal)} / {len(test_queries)}"
    )
    print(
        f"test cross-journal queries: {len(test_cross_journal)} / {len(test_queries)}"
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Select train queries at query / paper / journal split levels."
    )
    parser.add_argument(
        "--level",
        type=str,
        required=True,
        choices=["query", "paper", "journal"],
        help="Leakage-control level for train selection (test set unchanged).",
    )
    parser.add_argument("--pair_data_path", type=str, default=PAIR_DATASET_PATH)
    parser.add_argument("--test_q_path", type=str, default=TEST_Q_PATH)
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Default depends on --level.",
    )
    parser.add_argument("--target_size", type=int, default=TARGET_SIZE)
    parser.add_argument("--min_per_journal", type=int, default=MIN_PER_JOURNAL)
    parser.add_argument("--min_per_link", type=int, default=MIN_PER_LINK)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--train_journals",
        type=str,
        nargs="+",
        default=None,
        help="Journal-level only: journals used for training (default: 8 large journals).",
    )
    parser.add_argument(
        "--meta_path",
        type=str,
        default=None,
        help="Optional path to write split metadata JSON.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    level = args.level
    output_path = args.output_path or DEFAULT_OUTPUT[level]
    meta_path = args.meta_path or output_path.replace(".jsonl", "_meta.json")

    if level == "journal":
        train_journals = args.train_journals or DEFAULT_JOURNAL_LEVEL_JOURNALS
        unknown = [j for j in train_journals if j not in JOURNALS]
        if unknown:
            raise ValueError(f"Unknown train journals: {unknown}")
        min_per_journal = None  # no journal quota
    else:
        train_journals = list(JOURNALS)
        min_per_journal = args.min_per_journal

    print(f"Level: {level}")
    print(f"Train journals ({len(train_journals)}): {train_journals}")
    print(f"Output: {output_path}")

    test_queries = load_test_queries(args.test_q_path)
    test_ids = {x["pair_id"] for x in test_queries}
    test_dois = {x["doi"] for x in test_queries}
    print(f"Loaded {len(test_queries)} test queries from {args.test_q_path}")
    print(f"Test pair_ids={len(test_ids)}, test DOIs={len(test_dois)}")

    data = load_pair_pool(args.pair_data_path, train_journals)
    print(f"Loaded {len(data)} records from {args.pair_data_path} (train journals only)")

    # Always exclude test pair_ids.
    data = [x for x in data if x["pair_id"] not in test_ids]
    print(f"After excluding test pair_ids: {len(data)}")

    # Paper / journal levels also exclude any DOI that appears in the test set.
    if level in {"paper", "journal"}:
        data = [x for x in data if x["doi"] not in test_dois]
        print(f"After excluding test DOIs: {len(data)}")

    print_distribution(data, "Candidate Pool", train_journals)
    check_source_distribution(
        data,
        journals=train_journals,
        min_per_journal=min_per_journal,
        min_per_link=args.min_per_link,
    )

    selected = select_queries(
        data=data,
        journals=train_journals,
        target_size=args.target_size,
        min_per_journal=min_per_journal,
        min_per_link=args.min_per_link,
        seed=args.seed,
    )

    print_distribution(selected, "Selected Train Queries", train_journals)
    report_overlap(selected, test_queries, train_journals)
    save_jsonl(selected, output_path)

    meta = {
        "level": level,
        "output_path": output_path,
        "test_q_path": args.test_q_path,
        "target_size": args.target_size,
        "min_per_journal": min_per_journal,
        "min_per_link": args.min_per_link,
        "seed": args.seed,
        "train_journals": train_journals,
        "held_out_journals": [j for j in JOURNALS if j not in train_journals],
        "num_selected": len(selected),
        "exclude_test_pair_id": True,
        "exclude_test_doi": level in {"paper", "journal"},
    }
    os.makedirs(os.path.dirname(meta_path) or ".", exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to {output_path}")
    print(f"Saved meta to {meta_path}")


if __name__ == "__main__":
    main()
