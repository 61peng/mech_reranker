import os
import json
import argparse
from utils import generate_answer_local_api
from pathlib import Path
from tqdm import tqdm

system_message = "You are an expert in the field of materials science."

instruction = open("instruction/step1_relation_mapping.md", "r", encoding="utf-8").read()

INPUT_TEMPLATE = "{instruction}\n\n\nHere is the material science paper in markdown format:\n\n\n{paper_content}\n"


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='识别文章中的因果关系')
    parser.add_argument('--model_name', type=str, default='Qwen3-Next-80B-A3B-Instruct', choices=['qwen-plus-latest', 'deepseek-chat'])
    parser.add_argument('--engine', type=str, default='api', choices=['vllm', 'transformers', "api"])
    parser.add_argument('--journal_name', type=str, default="Progress_in_Materials_Science")
    args = parser.parse_args()

    input_path = f"solved_pdf/{args.journal_name}"
    output_path = f"output_file/{args.journal_name}/raw/relation_mapping.jsonl"
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 加载包含论文分类的 JSON 文件
    paper_type_path = f"output_file/{args.journal_name}/json/paper_type.json"
    try:
        with open(paper_type_path, 'r', encoding='utf-8') as f:
            paper_type_data = json.load(f)
    except FileNotFoundError:
        print(f"Error: paper_type.json not found at {paper_type_path}")
        exit()

    # 提取 classification 为 "FourElementRelationshipStudy" 的论文 DOI
    target_dois = []
    for paper in paper_type_data:
        # 假设 "content" 是一个可以被 eval 的字符串
        try:
            content_dict = paper.get('content', '{}')
            if content_dict.get("classification") == "FourElementRelationshipStudy":
                target_dois.append(paper.get('doi'))
        except:
            continue # 忽略无法解析的条目

    print(f"Found {len(target_dois)} papers with classification 'FourElementRelationshipStudy'.")

    # 已处理的 DOI 列表
    solved_list = []
    
    if os.path.exists(output_path):
        solved_list = [data['doi'] for data in [eval(line) for line in open(output_path, 'r', encoding='utf8')]]
    
    print(f"已处理{len(solved_list)}篇论文")

    f_o = open(output_path, "a+", encoding="utf-8")

    # 遍历筛选出的 DOI
    for doi in tqdm(target_dois):
        if doi in solved_list:
            continue

        # 构建 markdown 文件路径
        markdown_path = f"{input_path}/{doi}/auto/{doi}.md"

        if not os.path.exists(markdown_path):
            print(f"Warning: Markdown file not found for DOI {doi} at {markdown_path}")
            continue

        # 读取 markdown 文件内容
        with open(markdown_path, 'r', encoding='utf-8') as f:
            paper_content = f.read()

        # 使用 paper_content 作为输入
        model_input = INPUT_TEMPLATE.format(instruction=instruction, paper_content=paper_content)
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": model_input}
        ]
        
        output = generate_answer_local_api(messages, args.model_name)

        if output is not None:
            f_o.write(json.dumps({"doi": doi, "content": output}, ensure_ascii=False) + "\n")
            f_o.flush()

    f_o.close()
    print("Processing completed.")