import json
import os
import random
from collections import Counter

PAIR_DATASET_PATH = "pair_data"
OUTPUT_PATH = "data/pipeline_output/retrieval/selected_queries.jsonl"

TARGET_SIZE = 2000
MIN_PER_JOURNAL = 100
MIN_PER_LINK = 200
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

LINKS = [
    "Structure → Property",
    "Processing → Structure",
    "Processing → Property",
    "Structure → Structure",
    "Property → Performance",
    "Processing → Performance",
    "Structure → Performance",
]


def normalize_link(link):
    link = link.strip()
    link = link.replace("->", "→")
    link = " ".join(link.split())
    link = link.replace(" → ", "→").replace("→", " → ")
    link = " ".join(link.split())
    return link


def load_jsonl(path):
    data = []
    for journal in JOURNALS:
        file_path = os.path.join(path, journal, "pair_dataset.jsonl")
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        x = json.loads(line)
                        x["link"] = normalize_link(x["link"])
                        data.append(x)
        else:
            print(f"Warning: {file_path} does not exist")
    return data


def print_distribution(records, title):
    journal_counter = Counter([x["journal"] for x in records])
    link_counter = Counter([x["link"] for x in records])

    print(f"\n===== {title}: Journal Distribution =====")
    for j in JOURNALS:
        print(f"{j}: {journal_counter[j]}")

    print(f"\n===== {title}: Link Distribution =====")
    for l in LINKS:
        print(f"{l}: {link_counter[l]}")


def check_source_distribution(records):
    journal_counter = Counter([x["journal"] for x in records])
    link_counter = Counter([x["link"] for x in records])

    print("\n===== Source Dataset Coverage Check =====")
    for j in JOURNALS:
        if journal_counter[j] < MIN_PER_JOURNAL:
            raise ValueError(f"Journal {j} has only {journal_counter[j]} samples, fewer than {MIN_PER_JOURNAL}")
    for l in LINKS:
        if link_counter[l] < MIN_PER_LINK:
            raise ValueError(f"Link {l} has only {link_counter[l]} samples, fewer than {MIN_PER_LINK}")
    print("Source data coverage requirements are satisfied.")


def select_queries(data):
    random.seed(SEED)
    data = data[:]
    random.shuffle(data)

    selected = []
    selected_ids = set()

    journal_count = Counter()
    link_count = Counter()

    # Step 1: ensure at least 100 samples per journal
    for journal in JOURNALS:
        journal_samples = [x for x in data if x["journal"] == journal and x["pair_id"] not in selected_ids]
        if len(journal_samples) < MIN_PER_JOURNAL:
            raise ValueError(f"Insufficient samples for journal {journal}")
        chosen = journal_samples[:MIN_PER_JOURNAL]
        for x in chosen:
            selected.append(x)
            selected_ids.add(x["pair_id"])
            journal_count[x["journal"]] += 1
            link_count[x["link"]] += 1

    print(f"Finished journal coverage selection, current selected = {len(selected)}")

    # Step 2: top up each link to at least 200 samples
    for link in LINKS:
        need = max(0, MIN_PER_LINK - link_count[link])
        if need == 0:
            continue

        link_samples = [x for x in data if x["link"] == link and x["pair_id"] not in selected_ids]
        if len(link_samples) < need:
            raise ValueError(f"Link {link} still needs {need} samples, but not enough remain")

        chosen = link_samples[:need]
        for x in chosen:
            selected.append(x)
            selected_ids.add(x["pair_id"])
            journal_count[x["journal"]] += 1
            link_count[x["link"]] += 1

    print(f"Finished link coverage selection, current selected = {len(selected)}")

    # Step 3: fill up to 2000 samples
    remaining = [x for x in data if x["pair_id"] not in selected_ids]
    need_more = TARGET_SIZE - len(selected)

    if need_more < 0:
        raise ValueError(f"Coverage constraints alone already exceed {TARGET_SIZE} samples; currently {len(selected)}")

    chosen = remaining[:need_more]
    for x in chosen:
        selected.append(x)
        selected_ids.add(x["pair_id"])
        journal_count[x["journal"]] += 1
        link_count[x["link"]] += 1

    if len(selected) != TARGET_SIZE:
        raise ValueError(f"Final selected count is not {TARGET_SIZE}, but {len(selected)}")

    return selected


def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for x in data:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main():
    data = load_jsonl(PAIR_DATASET_PATH)
    print(f"Loaded {len(data)} records from {PAIR_DATASET_PATH}")

    print_distribution(data, "Original Dataset")
    check_source_distribution(data)

    selected = select_queries(data)

    print_distribution(selected, "Selected Queries")
    save_jsonl(selected, OUTPUT_PATH)

    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()