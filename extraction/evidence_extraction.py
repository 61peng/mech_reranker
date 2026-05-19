import os
import json
import argparse
from utils import generate_answer_local_api
from pathlib import Path
from tqdm import tqdm
import concurrent.futures

system_message = "You are an expert in the field of materials science."
Processing_file_number = 0
try:
    instruction = open("instruction/step2_evidence_extraction.md", "r", encoding="utf-8").read()
except FileNotFoundError:
    print("Error: instruction/step2_evidence_extraction.md not found.")
    exit(1)

def process_paper(paper_and_args):
    """
    处理单篇论文的逻辑。
    接收一个元组 (paper, args, input_path) 作为参数。
    """
    global Processing_file_number
    Processing_file_number += 1
    paper, args, input_path = paper_and_args
    
    doi = paper.get('doi')
    if paper.get('_content_parse_failed'):
        return f"Skipped {doi or 'Unknown DOI'}: content parse failed in previous step."
    
    contents = paper.get('content', [])
    if not doi:
        return "Skipped: entry has no DOI."

    doi_folder = doi.replace('/', '_')

    out_dir = Path(f"output_file/{args.journal_name}/raw/evidence")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file_path = out_dir / f"{doi_folder}.jsonl"

    if out_file_path.exists() and not args.force:
        # return f"Skipped {doi}: output already exists (use --force to overwrite)."
        # 对比out_file和content中的文件长度，如果一样长，则跳过
        aspects_count = 0
        for item in contents:
            if "aspects" in item:
                aspects_count += len(item["aspects"])
        with open(out_file_path, "r", encoding="utf-8") as f_out:
            out_lines = f_out.readlines()
            if len(out_lines) == aspects_count:
            # if len(out_lines) >= 0:
                msg = f"Skipped {doi}: output exists and matches evidence length, use --force to overwrite"
                print(f"⏩ Output exists for {doi}, skipping (use --force to overwrite)")
                return msg

    content_list_path = f"{input_path}/{doi_folder}/auto/{doi_folder}_content_list.json"
    if not os.path.exists(content_list_path):
        return f"Skipped {doi}: content list not found at {content_list_path}."

    try:
        paper_list = json.load(open(content_list_path, 'r', encoding='utf-8'))
    except Exception as e:
        return f"Skipped {doi}: failed to load content list - {e}."

    for idx, entry in enumerate(paper_list):
        entry.pop('page_idx', None)
        entry['block_index'] = idx

    try:
        with open(out_file_path, 'w', encoding='utf-8') as f_out:
            for content in contents:
                link = content.get('link', '')
                aspects = content.get('aspects', []) or []
                for aspect_idx, aspect in enumerate(aspects):
                    model_input = (
                        f"{instruction}\n\nHere is the material science paper in JSON list format:\n```json\n{json.dumps(paper_list, ensure_ascii=False)}\n```"
                        f"\n\nHere is the causal aspect to analyze:\n{json.dumps(aspect, ensure_ascii=False)}"
                    )

                    messages = [
                        {"role": "system", "content": system_message},
                        {"role": "user", "content": model_input}
                    ]

                    output = generate_answer_local_api(messages, args.model_name)

                    record = {
                        'doi': doi,
                        'link': link,
                        'aspect': aspect,
                        'content': output
                    }
                    f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
        return f"Successfully processed {doi} -> {out_file_path}"
    except Exception as e:
        return f"Error processing {doi}: {e}"

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='抽取论证证据')
    parser.add_argument('--model_name', type=str, default='Qwen3-Next-80B-A3B-Instruct', choices=['qwen-plus-latest', 'deepseek-chat'])
    parser.add_argument('--engine', type=str, default='api', choices=['vllm', 'transformers', "api"])
    parser.add_argument('--journal_name', type=str, default="Progress_in_Materials_Science")
    parser.add_argument('--force', action='store_true', help='If set, overwrite existing per-doi output files')
    parser.add_argument('--workers', type=int, default=1, help='Number of concurrent threads to use.')
    args = parser.parse_args()
    # 打印参数
    print(f"Parameters: model_name={args.model_name}, engine={args.engine}, journal_name={args.journal_name}, force={args.force}, workers={args.workers}")
    input_path = f"solved_pdf/{args.journal_name}"
    relation_mapping_path = f"output_file/{args.journal_name}/json/relation_mapping.json"

    if not os.path.exists(relation_mapping_path):
        print(f"relation_mapping.json not found at {relation_mapping_path}, exiting.")
        exit(1)

    try:
        with open(relation_mapping_path, 'r', encoding='utf-8') as f_rm:
            rm_data = json.load(f_rm)
    except json.JSONDecodeError as e:
        print(f"Failed to load relation_mapping.json: {e}")
        exit(1)

    print(f"Total papers to process: {len(rm_data)}")
    print(f"Using {args.workers} concurrent workers.")

    # 创建一个包含所有任务所需参数的列表
    tasks = [(paper, args, input_path) for paper in rm_data]
    # to_be_solved_dois = [paper.get('doi', 'Unknown DOI') for paper in rm_data]
    # to_be_solved_dois_set = set(to_be_solved_dois)
    # solved_doi = os.listdir(f"output_file/{args.journal_name}/raw/evidence")
    # not_solved_dois = to_be_solved_dois_set - set([doi.replace('.jsonl', '').replace('_', '/') for doi in solved_doi])
    # print(f"DOIs to be processed: {len(not_solved_dois)}")
    # 使用线程池并发处理
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        # 使用 executor.map 来处理任务，并用 tqdm 显示进度
        results = list(tqdm(executor.map(process_paper, tasks), total=len(tasks)))

    # 打印处理结果
    print(f"Processed {Processing_file_number} papers. Summary of results:")
    for result in results:
        if result and ("Skipped" in result or "Error" in result or "Warning" in result):
            print(result)

    print("Processing completed.")