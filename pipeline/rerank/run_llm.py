import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import re
import json
import time
import argparse
from typing import List, Dict, Any, Set, Optional
import random
from tqdm import tqdm
from utils.build_prompt import build_doc_text
from utils.get_api import generate_answer_local_api


def load_instruction(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()


def build_evidence_list_text(evidences: List[Dict[str, Any]]) -> str:
    """
    Pack the evidence list as compact JSON for more stable parsing.
    """
    packed = []
    for ev in evidences:
        packed.append({
            "evidence_id": ev["evidence_id"],
            "text": build_doc_text(ev)
        })
    return json.dumps(packed, ensure_ascii=False, separators=(",", ":"))


def compose_prompt(
    instruction: str,
    cause_aspect: str,
    effect_aspect: str,
    evidences: List[Dict[str, Any]],
) -> str:
    evidence_list_text = build_evidence_list_text(evidences)


    # Append inputs after the instruction block
    return (
        f"{instruction}\n\n"
        f"Cause aspect:\n{cause_aspect}\n\n"
        f"Effect aspect:\n{effect_aspect}\n\n"
        f"Candidate evidence items:\n{evidence_list_text}\n"
    )


def extract_json_block(text: str) -> Optional[str]:
    """
    Extract JSON from model output as robustly as possible.
    """
    if not text:
        return None

    text = text.strip()

    # Strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # Try parsing the full string first
    try:
        json.loads(text)
        return text
    except Exception:
        pass

    # Fallback: extract the first {...} block
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        candidate = match.group(0)
        try:
            json.loads(candidate)
            return candidate
        except Exception:
            return None

    return None


def parse_ranked_ids(output_text: str) -> List[int]:
    json_block = extract_json_block(output_text)
    if json_block is None:
        raise ValueError(f"Cannot parse JSON from model output: {output_text[:1000]}")

    data = json.loads(json_block)

    if "ranked_evidence_ids" not in data:
        raise ValueError(f"Missing 'ranked_evidence_ids' field: {data}")

    ranked_ids = data["ranked_evidence_ids"]

    if not isinstance(ranked_ids, list):
        raise ValueError("'ranked_evidence_ids' must be a list")

    cleaned = []
    seen = set()

    for x in ranked_ids:
        if isinstance(x, bool):
            continue

        if isinstance(x, int):
            eid = x
        elif isinstance(x, str) and x.strip().isdigit():
            eid = int(x.strip())
        else:
            raise ValueError(f"Invalid evidence_id in ranked list: {x}")

        if eid not in seen:
            cleaned.append(eid)
            seen.add(eid)

    return cleaned


def validate_and_fix_ranked_ids(
    ranked_ids: List[int],
    evidences: List[Dict[str, Any]]
) -> List[int]:
    """
    Ensure output ids match input evidence one-to-one without duplicates.
    If the model omits or repeats ids, apply minimal repair:
    - Keep valid ids on first occurrence
    - Append missing ids in original order at the end
    """
    valid_ids = [ev["evidence_id"] for ev in evidences]
    valid_set = set(valid_ids)

    seen = set()
    filtered = []
    for eid in ranked_ids:
        if eid in valid_set and eid not in seen:
            filtered.append(eid)
            seen.add(eid)

    for eid in valid_ids:
        if eid not in seen:
            filtered.append(eid)
            seen.add(eid)

    return filtered


def load_done_pair_ids(output_path: str) -> Set[str]:
    done = set()
    if not os.path.exists(output_path):
        return done

    with open(output_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                x = json.loads(line)
                done.add(x["pair_id"])
            except Exception:
                continue
    return done


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def rerank_one_sample_llm(
    sample: Dict[str, Any],
    instruction: str,
    model_name: str,
    url: str,
    api_key: Optional[str] = None,
    max_tokens: int = 8192,
    max_retries: int = 3,
    sleep_seconds: float = 1.0,
) -> Dict[str, Any]:
    cause_aspect = sample.get("cause_aspect", "")
    effect_aspect = sample.get("effect_aspect", "")
    evidences = sample.get("evidences", [])

    # Filter out empty evidence texts
    valid_evidences = []
    random.shuffle(evidences)  # Shuffle to reduce position bias
    for eid, ev in enumerate(evidences):
        doc_text = build_doc_text(ev)
        if doc_text:
            ev_copy = dict(ev)
            ev_copy["evidence_id"] = eid
            valid_evidences.append(ev_copy)
    # random.shuffle(valid_evidences)  # Optional second shuffle for robustness
    if not valid_evidences:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    prompt = compose_prompt(
        instruction=instruction,
        cause_aspect=cause_aspect,
        effect_aspect=effect_aspect,
        evidences=valid_evidences,
    )

    messages = [
        {
            "role": "user",
            "content": prompt
        }
    ]

    last_error = None
    ranked_ids = None

    for attempt in range(max_retries):
        output_text = generate_answer_local_api(
            messages=messages,
            model_name=model_name,
            url=url,
            max_tokens=max_tokens,
            api_key=api_key,
        )

        if output_text is None:
            last_error = "API returned None"
        else:
            try:
                ranked_ids = parse_ranked_ids(output_text)
                break
            except Exception as e:
                last_error = str(e)

        if attempt < max_retries - 1:
            time.sleep(sleep_seconds)

    if ranked_ids is None:
        raise RuntimeError(f"Failed to parse model output after {max_retries} retries. Last error: {last_error}")

    ranked_ids = validate_and_fix_ranked_ids(ranked_ids, valid_evidences)

    label_map = {
        ev["evidence_id"]: bool(ev.get("label", False))
        for ev in valid_evidences
    }

    results = []
    for rank, evidence_id in enumerate(ranked_ids, start=1):
        results.append({
            "evidence_id": evidence_id,
            "rank": rank,
            "label": label_map.get(evidence_id, False),
        })

    return {
        "pair_id": sample["pair_id"],
        "results": results
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl")
    parser.add_argument(
        "--instruction_path",
        type=str,
        default="pipeline/prompts/rerank_llm.md",
    )
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        "--base_url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (or set LOCAL_LLM_BASE_URL).",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key (or set OPENAI_API_KEY / LOCAL_LLM_API_KEY).",
    )
    parser.add_argument("--max_tokens", type=int, default=10000)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--sleep_seconds", type=float, default=0.5)
    args = parser.parse_args()

    base_url = args.base_url or os.environ.get("LOCAL_LLM_BASE_URL")
    if not base_url:
        raise SystemExit("Pass --base_url or set LOCAL_LLM_BASE_URL")

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    safe_model_name = args.model_name.replace("/", "_")

    output_path = f"data/pipeline_output/rerank/{input_file_name}_{safe_model_name}_llm.jsonl"

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    instruction = load_instruction(args.instruction_path)
    done_pair_ids = load_done_pair_ids(output_path)

    print(f"Output path: {output_path}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    total = 0
    skipped = 0
    written = 0

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(args.input_path), desc="LLM Reranking", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            # if pair_id in done_pair_ids:
            #     skipped += 1
            #     continue

            try:
                result = rerank_one_sample_llm(
                    sample=sample,
                    instruction=instruction,
                    model_name=args.model_name,
                    url=base_url,
                    api_key=args.api_key,
                    max_tokens=args.max_tokens,
                    max_retries=args.max_retries,
                    sleep_seconds=args.sleep_seconds,
                )
            except Exception as e:
                print(f"[ERROR] pair_id={pair_id}: {e}")
                continue

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % 10 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()