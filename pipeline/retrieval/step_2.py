import os
import json
import glob
import re
import numpy as np
from typing import List, Dict, Any

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


def sanitize_model_name(model_name: str) -> str:
    """
    Qwen/Qwen3-Embedding-8B -> Qwen3-Embedding-8B
    """
    name = model_name.strip().split("/")[-1]
    name = re.sub(r"[^\w\-.]", "_", name)
    return name


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]


def load_jsonl(jsonl_path: str) -> List[Dict[str, Any]]:
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


@torch.no_grad()
def encode_texts(
    texts: List[str],
    tokenizer: AutoTokenizer,
    model: AutoModel,
    batch_size: int = 8,
    max_length: int = 1024,
    device: str = "cuda"
) -> np.ndarray:
    all_embeddings = []

    for start in tqdm(range(0, len(texts), batch_size), desc="Encoding", leave=False):
        batch_texts = texts[start:start + batch_size]

        batch_dict = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        batch_dict = {k: v.to(device) for k, v in batch_dict.items()}

        outputs = model(**batch_dict)
        embeddings = last_token_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=1)

        all_embeddings.append(embeddings.cpu().numpy())

    return np.concatenate(all_embeddings, axis=0)


def build_embeddings_for_one_journal(
    input_jsonl: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    model_tag: str,
    batch_size: int = 8,
    max_length: int = 1024,
    device: str = "cuda"
) -> None:
    journal_dir = os.path.dirname(input_jsonl)
    output_npy = os.path.join(journal_dir, f"embeddings_{model_tag}.npy")

    print(f"Loading: {input_jsonl}")
    records = load_jsonl(input_jsonl)
    print(f"Loaded {len(records)} pairs")

    texts = [r["pair_text"] for r in records]

    embeddings = encode_texts(
        texts=texts,
        tokenizer=tokenizer,
        model=model,
        batch_size=batch_size,
        max_length=max_length,
        device=device
    )

    np.save(output_npy, embeddings.astype("float32"))
    print(f"Saved embeddings: {output_npy} | shape={embeddings.shape}")


def build_embeddings_for_all_journals(
    pair_data_root: str,
    model_name: str = "Qwen/Qwen3-Embedding-8B",
    batch_size: int = 8,
    max_length: int = 1024,
    use_fp16: bool = True
) -> None:
    model_tag = sanitize_model_name(model_name)

    print(f"Loading tokenizer/model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")

    model_kwargs = {}
    if torch.cuda.is_available() and use_fp16:
        model_kwargs["torch_dtype"] = torch.float16
        # Enable if the environment supports it:
        # model_kwargs["attn_implementation"] = "flash_attention_2"

    model = AutoModel.from_pretrained(model_name, **model_kwargs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()

    journal_dirs = sorted([
        d for d in glob.glob(os.path.join(pair_data_root, "*"))
        if os.path.isdir(d)
    ])

    for journal_dir in journal_dirs:
        journal = os.path.basename(journal_dir)
        input_jsonl = os.path.join(journal_dir, "pair_dataset.jsonl")
        output_npy = os.path.join(journal_dir, f"embeddings_{model_tag}.npy")

        if not os.path.isfile(input_jsonl):
            print(f"[SKIP] Missing file: {input_jsonl}")
            continue

        if os.path.exists(output_npy):
            print(f"[SKIP] Already exists: {output_npy}")
            continue

        print(f"\n===== Processing journal: {journal} =====")
        build_embeddings_for_one_journal(
            input_jsonl=input_jsonl,
            tokenizer=tokenizer,
            model=model,
            model_tag=model_tag,
            batch_size=batch_size,
            max_length=max_length,
            device=device
        )


if __name__ == "__main__":
    pair_data_root = "pair_data"

    build_embeddings_for_all_journals(
        pair_data_root=pair_data_root,
        model_name="model/Qwen3-Embedding-8B",
        batch_size=8,
        max_length=1024,
        use_fp16=True
    )