import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
import json
import argparse
from pathlib import Path
from tqdm import tqdm
from utils.get_api import generate_answer_local_api, generate_answer_api
import concurrent.futures


# ==============================
# 全局变量与模板
# ==============================
system_message = "You are an expert in the field of materials science."

instruction = open("instruction/step3_mechanism_analysis.md", "r", encoding="utf-8").read()

MODEL_INPUT_TEMPLATE = (
    "{instruction}\n\n"
    "Here is the material science paper in JSON list format:\n"
    "```json\n{paper_list}\n```\n\n"
    "Here is the extracted evidence supporting the aspect of {link}:\n{evidence}"
)


# ==============================
# 辅助函数
# ==============================

def load_json(path: str):
    """安全加载 JSON 文件，返回 None 表示失败"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ Failed to load JSON from {path}: {e}")
        return None


def flatten_evidence(raw_evidence: dict) -> dict:
    """将 evidence 中 primary/secondary 展平成统一结构，并去掉 source_blocks 字段"""
    if not isinstance(raw_evidence, dict):
        return {"cause_aspect": None, "effect_aspect": None, "evidence": []}

    cause = raw_evidence.get("cause_aspect")
    effect = raw_evidence.get("effect_aspect")
    ev = raw_evidence.get("evidence", {}) or {}

    flattened = []
    idx = 0
    for etype in ["primary_evidence", "secondary_evidence"]:
        for item in ev.get(etype, []):
            # 创建一个干净的副本，去掉 source_blocks
            item_clean = {k: v for k, v in item.items() if k != "source_blocks"}

            # 构造基础字段
            entry = {
                "index": idx,
                "type": "primary" if etype == "primary_evidence" else "secondary",
                "statement": item_clean.get("statement") or item_clean.get("original_context")
            }

            # 仅 primary_evidence 添加 methods
            if etype == "primary_evidence":
                entry["methods"] = item_clean.get("methods", [])

            flattened.append(entry)
            idx += 1

    return {"cause_aspect": cause, "effect_aspect": effect, "evidence": flattened}


def build_model_input(instruction: str, paper_list: list, link: str, evidence: dict) -> str:
    """构造模型输入文本"""
    try:
        return MODEL_INPUT_TEMPLATE.format(
            instruction=instruction,
            paper_list=json.dumps(paper_list, ensure_ascii=False, indent=2),
            link=link,
            evidence=json.dumps(evidence, ensure_ascii=False, indent=2)
        )
    except Exception as e:
        print(f"⚠️ Failed to format model input for link {link}: {e}")
        return ""


def process_one_paper(
    json_path: Path,
    fullpaper_root: Path,
    out_dir: Path,
    model_name: str,
    url: str,
    engine: str = "api",
    force: bool = False
):
    """处理单篇论文（一个 evidence JSON 文件）"""

    data = load_json(json_path)
    if not data:
        return f"Skipped {json_path}: failed to load JSON."

    doi = data.get("doi")
    if not doi:
        msg = f"Skipped {json_path}: missing DOI"
        print(f"⚠️ Missing DOI in {json_path}")
        return msg

    doi_folder = doi.replace("/", "_")
    content_list_path = fullpaper_root / doi_folder / "auto" / f"{doi_folder}_content_list.json"

    paper_list = load_json(content_list_path)
    if not paper_list:
        msg = f"Skipped {doi}: missing or invalid content list"
        print(f"⚠️ Missing or invalid content list for {doi}")
        return msg

    # 清理并标注 block_index
    for idx, entry in enumerate(paper_list):
        entry.pop("page_idx", None)
        # entry["block_index"] = idx

    content = data.get("content", {})
    out_file = out_dir / f"{doi_folder}.jsonl"

    # 跳过已处理的文件
    if out_file.exists() and not force:
        aspects_count = 0
        for link_data in content.values():
            aspects = link_data.get("aspects", [])
            aspects_count += len(aspects)
        with open(out_file, "r", encoding="utf-8") as f_out:
            out_lines = f_out.readlines()
            if len(out_lines) == aspects_count:
                msg = f"Skipped {doi}: output exists and matches evidence length, use --force to overwrite"
                print(f"⏩ Output exists for {doi}, skipping (use --force to overwrite)")
                return msg
        

    # 写入输出
    with open(out_file, "w", encoding="utf-8") as f_out:
    # if True:
        for link_key, link_data in content.items():
            link = link_data.get("link", link_key)
            aspects = link_data.get("aspects", [])

            for aspect in aspects:
                _aspect = aspect.get("aspect", {})
                raw_evidence = aspect.get("evidence", {})
                evidence = flatten_evidence(raw_evidence)
                if len(evidence["evidence"]) == 0:
                    continue
                model_input = build_model_input(instruction, paper_list, link, evidence)
                if not model_input.strip():
                    continue

                messages = [
                    {"role": "system", "content": system_message},
                    {"role": "user", "content": model_input}
                ]

                try:
                    if engine == "api":
                        output = generate_answer_api(messages, model_name)
                    elif engine == "local_api":
                        output = generate_answer_local_api(messages, model_name, url)
                except Exception as e:
                    print(f"❌ Model generation failed for {doi} | {link}: {e}")
                    output = None
                if output:
                    record = {
                        "doi": doi,
                        "link": link,
                        "aspect": _aspect,
                        "evidence": evidence,
                        "content": output
                    }

                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                
    # print(f"✅ Processed {doi}")
    return f"Processed {doi}"


# ==============================
# 主函数入口
# ==============================

def main():
    parser = argparse.ArgumentParser(description="机制分析阶段：基于 evidence 提取因果机制")
    parser.add_argument("--model_name", type=str, default="gemma-4-31b-it",
                        choices=["qwen-plus-latest", "deepseek-chat", "Qwen3-Next-80B-A3B-Instruct", "qwen3-max"])
    parser.add_argument("--url", type=str, default="http://172.17.65.42:8008/v1",
                        help="URL for local API endpoint (only used if --engine is set to local_api)")
    parser.add_argument("--engine", type=str, default="local_api",
                        choices=["vllm", "local_api", "api"])
    parser.add_argument("--journal_name", type=str, default="Biomaterials")
    parser.add_argument("--force", type=bool, default=False,
                        help="If set, overwrite existing per-doi output files")
    parser.add_argument('--workers', type=int, default=8, 
                        help='Number of concurrent threads to use.')
    args = parser.parse_args()

    evidence_dir = Path(f"output_file/{args.journal_name}/json/evidence")
    fullpaper_root = Path(f"matmech/solved_pdf/{args.journal_name}")
    out_dir = Path(f"output_file/{args.journal_name}/raw/mechanism")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if not evidence_dir.exists():
        raise FileNotFoundError(f"Evidence directory not found: {evidence_dir}")

    json_files = list(evidence_dir.glob("*.json"))
    print(f"🔍 Found {len(json_files)} evidence files.")

    # 构造任务参数列表（每项为一个 tuple，方便并发传参）
    tasks = [
        (json_path, fullpaper_root, out_dir, args.model_name, args.url, args.engine, args.force)
        for json_path in json_files
    ]

    # 使用线程池并发处理，并用 tqdm 显示进度
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        # executor.map 会按输入顺序返回结果，这里用 tqdm 显示进度
        results = list(tqdm(executor.map(lambda p: process_one_paper(*p), tasks), total=len(tasks)))

    # 打印每个任务的状态信息（若为 None 则忽略）
    for res in results:
        if res and ("Skipped" in res  or "Error" in res):
            print(res)

    # debug模式：处理单篇文献
    # file_name = "j.pmatsci.2021.100793.json"
    # process_one_paper(
    #     evidence_dir / file_name,
    #     fullpaper_root,
    #     out_dir,
    #     args.model_name,
    #     args.engine,
    #     force=True
    # )

    print("🎯 All processing completed.")


if __name__ == "__main__":
    main()
