import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from openai import OpenAI

import json
import re
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from tqdm import tqdm

from utils import generate_answer_local_api


system_message = "You are an expert in the field of materials science."
instruction = open("instruction/domain.md", "r", encoding="utf-8").read()


def generate_answer_local_api(messages, model_name, max_tokens=8196):
    client = OpenAI(
        api_key="not used",
        base_url="http://172.17.65.43:8001/v1",
    )
    try:
        chat_completion = client.chat.completions.create(
            messages=messages,
            model=model_name,
            max_tokens=max_tokens,
            stream=False,
            extra_body={
                "top_k": 20,
                "chat_template_kwargs": {"enable_thinking": False},
            },
        )
        output = chat_completion.choices[0].message.content
    except Exception as e:
        output = None
        print("API error: " + str(e))
    return output


def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def normalize_doi_variants(doi: str):
    """
    生成多种 DOI 可能形式，兼容 category.json 中不同写法：
    - 原始 DOI
    - / 替换为 _
    - . 和 / 都替换为 _
    """
    variants = []
    variants.append(doi)
    variants.append(doi.replace("/", "_"))
    variants.append(doi.replace("/", "_").replace(".", "_"))
    return list(dict.fromkeys(variants))


def find_category_from_cache(journal: str, doi: str):
    """
    在 mechanism_data/{journal}/processed_data/category.json 中查找类别
    """
    category_file = Path(f"mechanism_data/{journal}/processed_data/category.json")
    if not category_file.exists():
        return None

    try:
        with open(category_file, "r", encoding="utf-8") as f:
            category_data = json.load(f)
    except Exception as e:
        print(f"[Warning] Failed to load {category_file}: {e}")
        return None

    for key in normalize_doi_variants(doi):
        if key in category_data:
            value = category_data[key]
            if isinstance(value, list):
                # 删除明显不是你最终想统计的材料大类
                value = [v for v in value if v != "Crystalline Material"]
                return value
            elif isinstance(value, str):
                return [value]

    return None


def extract_json_block(text: str):
    """
    尽量从模型输出中提取 JSON。
    支持：
    1. 直接返回 JSON
    2. ```json ... ```
    3. 文本中嵌套 JSON
    """
    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if fenced:
        block = fenced.group(1)
        try:
            return json.loads(block)
        except Exception:
            pass

    obj_match = re.search(r"(\{.*\})", text, re.DOTALL)
    if obj_match:
        block = obj_match.group(1)
        try:
            return json.loads(block)
        except Exception:
            pass

    arr_match = re.search(r"(\[.*\])", text, re.DOTALL)
    if arr_match:
        block = arr_match.group(1)
        try:
            return json.loads(block)
        except Exception:
            pass

    return None


def parse_category_output(output_text: str):
    """
    将大模型输出解析为类别列表。
    兼容几种常见格式：
    - ["Metal", "Ceramic"]
    - {"category": ["Metal", "Ceramic"]}
    - {"categories": [...]}
    - {"material_type": [...]}
    - 纯文本逗号分隔
    """
    if output_text is None:
        return []

    parsed = extract_json_block(output_text)

    if isinstance(parsed, list):
        return [str(x).strip() for x in parsed if str(x).strip()]

    if isinstance(parsed, dict):
        for key in ["category", "categories", "material_type", "material_types", "type", "types"]:
            if key in parsed:
                value = parsed[key]
                if isinstance(value, list):
                    return [str(x).strip() for x in value if str(x).strip()]
                elif isinstance(value, str) and value.strip():
                    return [value.strip()]

    text = output_text.strip()
    if not text:
        return []

    parts = re.split(r"[,\n;]+", text)
    parts = [p.strip(" -•\t\r\"'") for p in parts if p.strip(" -•\t\r\"'")]

    cleaned = []
    for p in parts:
        if len(p) <= 80:
            cleaned.append(p)

    return list(dict.fromkeys(cleaned))


def infer_category_with_llm(sample, model_name):
    """
    使用你本地已有的 prompt + API 调用方式进行补全
    """
    journal = sample["journal"]
    doi = sample["doi"]
    input_md_path = f"solved_pdf/{journal}/{doi}/auto/{doi}.md"

    if not os.path.exists(input_md_path):
        print(f"[Warning] No input Markdown found for DOI={doi}, journal={journal}")
        return [], input_md_path, None

    try:
        with open(input_md_path, "r", encoding="utf-8") as f:
            content = f.read()

        model_input = content + "\n\n\n" + instruction
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": model_input}
        ]

        output = generate_answer_local_api(messages, model_name)
        if output is None:
            return [], input_md_path, None

        categories = parse_category_output(output)
        if "Crystalline Material" in categories:
            categories = [c for c in categories if c != "Crystalline Material"]

        return categories, input_md_path, output

    except Exception as e:
        print(f"[Warning] LLM inference failed for DOI={doi}: {e}")
        return [], input_md_path, None


def main():
    parser = argparse.ArgumentParser(description="统计测试集中因果关系级别的材料类型分布")
    parser.add_argument(
        "--input_path",
        type=str,
        default="dataset/selected_test_queries.jsonl",
        help="测试集 jsonl 路径"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="dataset/test_category.json",
        help="输出统计结果路径"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="Qwen3-Next-80B-A3B-Instruct",
        help="本地调用的大模型名称"
    )
    args = parser.parse_args()

    samples = load_jsonl(args.input_path)

    print(f"Total causal pairs: {len(samples)}")

    # DOI 级别缓存：避免同一论文重复查 category 或重复调大模型
    doi_category_cache = {}
    doi_source_cache = {}
    doi_input_path_cache = {}
    doi_raw_output_cache = {}

    results = []

    # 按因果关系统计的分布
    type_counter = Counter()
    journal_type_counter = defaultdict(Counter)

    # 映射
    causal_relationship_to_doi = {}
    doi_to_causal_relationships = defaultdict(list)
    type_to_pair_ids = defaultdict(list)
    pair_id_to_categories = {}

    cache_hit = 0
    llm_fallback = 0
    llm_failed = 0

    for sample in tqdm(samples, desc="Processing causal pairs"):
        pair_id = sample.get("pair_id")
        pair_text = sample.get("pair_text")
        journal = sample.get("journal")
        doi = sample.get("doi")
        link = sample.get("link")
        cause_aspect = sample.get("cause_aspect")
        effect_aspect = sample.get("effect_aspect")

        # 建立因果关系 <-> DOI 映射
        causal_relationship_to_doi[pair_id] = {
            "doi": doi,
            "journal": journal,
            "pair_text": pair_text,
            "link": link,
            "cause_aspect": cause_aspect,
            "effect_aspect": effect_aspect
        }

        doi_to_causal_relationships[doi].append({
            "pair_id": pair_id,
            "pair_text": pair_text,
            "journal": journal,
            "link": link,
            "cause_aspect": cause_aspect,
            "effect_aspect": effect_aspect
        })

        # 同一 DOI 只做一次类别判定
        if doi in doi_category_cache:
            categories = doi_category_cache[doi]
            source = doi_source_cache[doi]
            input_json_path = doi_input_path_cache[doi]
            raw_model_output = doi_raw_output_cache[doi]
        else:
            categories = find_category_from_cache(journal, doi)
            source = "category_cache"
            raw_model_output = None
            input_json_path = None

            if categories:
                cache_hit += 1
            else:
                llm_fallback += 1
                source = "llm_inference"
                categories, input_json_path, raw_model_output = infer_category_with_llm(sample, args.model_name)

                if not categories:
                    llm_failed += 1
                    source = "llm_failed"
                    categories = []

            doi_category_cache[doi] = categories
            doi_source_cache[doi] = source
            doi_input_path_cache[doi] = input_json_path
            doi_raw_output_cache[doi] = raw_model_output

        pair_id_to_categories[pair_id] = categories

        # 注意：这里是按“因果关系”计数，不是按 DOI 计数
        for c in categories:
            type_counter[c] += 1
            journal_type_counter[journal][c] += 1
            type_to_pair_ids[c].append(pair_id)

        results.append({
            "pair_id": pair_id,
            "pair_text": pair_text,
            "doi": doi,
            "journal": journal,
            "link": link,
            "cause_aspect": cause_aspect,
            "effect_aspect": effect_aspect,
            "categories": categories,
            "source": source,
            "input_json_path": input_json_path,
            "raw_model_output": raw_model_output
        })

    output = {
        "meta": {
            "input_path": args.input_path,
            "output_path": args.output_path,
            "num_causal_pairs": len(samples),
            "num_unique_dois": len(doi_category_cache),
            "cache_hit": cache_hit,
            "llm_fallback": llm_fallback,
            "llm_failed": llm_failed,
            "counting_level": "causal_pair"
        },
        "overall_distribution": dict(type_counter),
        "journal_distribution": {
            journal: dict(counter) for journal, counter in journal_type_counter.items()
        },
        "pair_results": results,

        # 你后续评估最需要的几个映射
        "causal_relationship_to_doi": causal_relationship_to_doi,
        "doi_to_causal_relationships": dict(doi_to_causal_relationships),
        "pair_id_to_categories": pair_id_to_categories,
        "type_to_pair_ids": dict(type_to_pair_ids),

        # 额外保留 DOI -> category，后面有时也会方便
        "doi_to_categories": doi_category_cache
    }

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to: {output_path}")
    print("\nOverall distribution (counted by causal pairs):")
    for k, v in type_counter.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()