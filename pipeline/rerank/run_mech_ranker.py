import os
# os.environ["CUDA_VISIBLE_DEVICES"] = "7"
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)
import json
import math
import argparse
from typing import List, Dict, Any, Set

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm
from utils.build_prompt import format_instruction, build_query_text, build_doc_text, build_query_cls_prompt, PREFIX, SUFFIX, INSTRUCTION


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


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


def batched(lst: List[Any], batch_size: int):
    for i in range(0, len(lst), batch_size):
        yield lst[i:i + batch_size]


class QueryLinkClassifierHeadone(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.dropout(x))

class QueryLinkClassifierHeadtwo(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int, dropout: float = 0.1):
        super().__init__()
        mid_size = hidden_size // 2
        self.net = nn.Sequential(
            nn.Linear(hidden_size, mid_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_size, num_labels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class QueryLinkClassifierHeadgate(nn.Module):
    def __init__(self, hidden_size: int, num_labels: int, dropout: float = 0.1):
        super().__init__()
        mid_size = hidden_size // 2

        self.norm = nn.LayerNorm(hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, mid_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_size, hidden_size),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid()
        )
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_size, num_labels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        h = self.classifier(x_norm)
        g = self.gate(x_norm)
        x_fused = x_norm + g * h
        x_fused = self.dropout(x_fused)
        return self.out_proj(x_fused)

class Qwen3RerankerWithQueryLinkFusion:
    def __init__(
        self,
        model_name: str,
        adapter_path: str,
        classifier_path: str,
        label_map_path: str,
        max_length: int = 4096,
        cls_max_length: int = 512,
        dtype: str = "bfloat16",
        use_flash_attn: bool = False,
        device_map: str = "auto",
        cls_dropout: float = 0.1,
        layer_type: str = "one",
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            padding_side="left",
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        torch_dtype = self._parse_dtype(dtype)

        model_kwargs = {
            "torch_dtype": torch_dtype,
            "device_map": device_map,
            "trust_remote_code": True,
        }

        if use_flash_attn:
            model_kwargs["attn_implementation"] = "flash_attention_2"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            **model_kwargs
        )

        self.model = PeftModel.from_pretrained(
            base_model,
            adapter_path,
            is_trainable=False,
        ).eval()

        self.max_length = max_length
        self.cls_max_length = cls_max_length


        self.prefix_tokens = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tokenizer.encode(SUFFIX, add_special_tokens=False)

        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")

        if self.token_false_id is None or self.token_true_id is None:
            raise ValueError("Could not find yes/no token ids; check the tokenizer.")

        # label map
        with open(label_map_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        if "label2id" not in meta:
            raise ValueError(f"label2id not found in {label_map_path}")

        self.label2id = meta["label2id"]
        raw_id2label = meta.get("id2label", None)
        if raw_id2label is not None:
            self.id2label = {int(k): v for k, v in raw_id2label.items()}
        else:
            self.id2label = {int(v): k for k, v in self.label2id.items()}

        self.num_labels = len(self.label2id)

        hidden_size = self.model.config.hidden_size

        if layer_type == "one":
            self.query_link_head = QueryLinkClassifierHeadone(
                hidden_size=hidden_size,
                num_labels=self.num_labels,
                dropout=cls_dropout,
            )
        elif layer_type == "two":
            self.query_link_head = QueryLinkClassifierHeadtwo(
                hidden_size=hidden_size,
                num_labels=self.num_labels,
                dropout=cls_dropout,
            )
        elif layer_type == "gate":
            self.query_link_head = QueryLinkClassifierHeadgate(
                hidden_size=hidden_size,
                num_labels=self.num_labels,
                dropout=cls_dropout,
            )
        else:
            raise ValueError(f"Unsupported layer_type: {layer_type}")

        state_dict = torch.load(classifier_path, map_location="cpu")

        if layer_type == "one":
            self.query_link_head.classifier.load_state_dict(state_dict, strict=True)
        elif layer_type == "two":
            self.query_link_head.net.load_state_dict(state_dict, strict=True)
        elif layer_type == "gate":
            self.query_link_head.norm.load_state_dict(state_dict["norm"], strict=True)
            self.query_link_head.classifier.load_state_dict(state_dict["classifier"], strict=True)
            self.query_link_head.gate.load_state_dict(state_dict["gate"], strict=True)
            self.query_link_head.out_proj.load_state_dict(state_dict["out_proj"], strict=True)

        self.query_link_head.eval()

        first_param = next(self.model.parameters())
        device = first_param.device
        dtype = first_param.dtype
        self.query_link_head.to(device=device, dtype=dtype)

    @staticmethod
    def _parse_dtype(dtype: str):
        dtype = dtype.lower()
        if dtype in ("float16", "fp16"):
            return torch.float16
        if dtype in ("bfloat16", "bf16"):
            return torch.bfloat16
        if dtype in ("float32", "fp32"):
            return torch.float32
        raise ValueError(f"Unsupported dtype: {dtype}")

    def process_reranker_inputs(self, pairs: List[str]) -> Dict[str, torch.Tensor]:
        """
        Reuse the same input concatenation as the LoRA reranker.
        """
        inputs = self.tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens),
        )

        for i, ids in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = self.prefix_tokens + ids + self.suffix_tokens

        inputs = self.tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=self.max_length,
        )

        device = next(self.model.parameters()).device
        for key in inputs:
            inputs[key] = inputs[key].to(device)

        return inputs

    def process_query_cls_inputs(self, queries: List[str]) -> Dict[str, torch.Tensor]:
        """
        Query-level classification input: classify the query text only.
        """
        prompts = [build_query_cls_prompt(q) for q in queries]
        inputs = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            return_tensors="pt",
            max_length=self.cls_max_length,
        )

        device = next(self.model.parameters()).device
        for key in inputs:
            inputs[key] = inputs[key].to(device)

        return inputs

    @torch.no_grad()
    def compute_reranker_scores(self, pairs: List[str]) -> List[Dict[str, float]]:
        """
        Same as LoRA reranker inference:
        outputs.logits[:, -1, :], then yes/no softmax probs and log-prob difference.
        """
        inputs = self.process_reranker_inputs(pairs)
        outputs = self.model(**inputs)
        batch_scores = outputs.logits[:, -1, :]

        true_vector = batch_scores[:, self.token_true_id]
        false_vector = batch_scores[:, self.token_false_id]

        yn_logits = torch.stack([false_vector, true_vector], dim=1)
        yn_log_probs = torch.nn.functional.log_softmax(yn_logits, dim=1)
        yn_probs = yn_log_probs.exp()

        no_prob = yn_probs[:, 0]
        yes_prob = yn_probs[:, 1]

        score_lora = yn_log_probs[:, 1] - yn_log_probs[:, 0]

        results = []
        for i in range(yn_logits.size(0)):
            results.append({
                "yes_prob": float(yes_prob[i].item()),
                "no_prob": float(no_prob[i].item()),
                "score_lora": float(score_lora[i].item()),
            })
        return results

    @torch.no_grad()
    def compute_query_link_probs(self, query_texts: List[str]) -> List[Dict[str, Any]]:
        """
        7-way query classification using the last valid token hidden state and the classifier head.
        """
        inputs = self.process_query_cls_inputs(query_texts)
        outputs = self.model(
            **inputs,
            output_hidden_states=True,
            return_dict=True,
        )

        last_hidden = outputs.hidden_states[-1]
        attention_mask = inputs["attention_mask"]

        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        cls_logits = self.query_link_head(pooled)
        cls_probs = torch.softmax(cls_logits.float(), dim=-1)

        results = []
        for i in range(cls_probs.size(0)):
            probs = cls_probs[i]
            pred_id = int(torch.argmax(probs).item())
            results.append({
                "query_link_probs": probs.cpu().tolist(),
                "pred_query_link_id": pred_id,
                "pred_query_link": self.id2label[pred_id],
            })
        return results

    @torch.no_grad()
    def predict_one_query_link(self, query_text: str) -> Dict[str, Any]:
        return self.compute_query_link_probs([query_text])[0]

    def fuse_score(
        self,
        score_lora: float,
        retrieved_link: str,
        query_link_probs: List[float],
        mode: str = "log_prob",
        lambda_: float = 0.7,
        eps: float = 1e-8,
    ) -> Dict[str, Any]:
        retrieved_link = " ".join(str(retrieved_link).strip().split())

        if retrieved_link not in self.label2id:
            # Without a link, fall back to LoRA score only
            return {
                "link_bonus": 0.0,
                "matched_link_prob": None,
                "final_score": float(score_lora),
                "retrieved_link_id": None,
            }

        link_id = self.label2id[retrieved_link]
        prob = float(query_link_probs[link_id])
        prob = max(prob, eps)

        if mode == "log_prob":
            bonus = lambda_ * math.log(prob)
        elif mode == "raw_prob":
            bonus = lambda_ * prob
        elif mode == "logit":
            prob_clip = min(max(prob, eps), 1.0 - eps)
            bonus = lambda_ * math.log(prob_clip / (1.0 - prob_clip))
        elif mode == "hard_match_bonus":
            pred_id = int(max(range(len(query_link_probs)), key=lambda i: query_link_probs[i]))
            bonus = lambda_ if pred_id == link_id else 0.0
        else:
            raise ValueError(f"Unsupported fusion mode: {mode}")

        return {
            "link_bonus": float(bonus),
            "matched_link_prob": float(prob),
            "final_score": float(score_lora + bonus),
            "retrieved_link_id": link_id,
        }


def rerank_one_sample(
    sample: Dict[str, Any],
    reranker: Qwen3RerankerWithQueryLinkFusion,
    instruction: str,
    lambda_: float,
    fusion_mode: str,
    batch_size: int = 8,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    # Predict query link once per query
    query_link_out = reranker.predict_one_query_link(query_text)
    query_link_probs = query_link_out["query_link_probs"]
    pred_query_link_id = query_link_out["pred_query_link_id"]
    pred_query_link = query_link_out["pred_query_link"]

    valid_items = []
    for ev in evidences:
        doc_text = build_doc_text(ev)
        if doc_text:
            valid_items.append((ev, doc_text))

    scored = []

    for chunk in batched(valid_items, batch_size):
        reranker_pairs = [
            format_instruction(instruction, query_text, doc_text)
            for ev, doc_text in chunk
        ]

        rerank_scores = reranker.compute_reranker_scores(reranker_pairs)

        for (ev, _), r in zip(chunk, rerank_scores):
            retrieved_link = ev.get("retrieved_link", "")
            fused = reranker.fuse_score(
                score_lora=r["score_lora"],
                retrieved_link=retrieved_link,
                query_link_probs=query_link_probs,
                mode=fusion_mode,
                lambda_=lambda_,
            )

            item = dict(ev)
            item["score_lora"] = r["score_lora"]
            item["yes_prob"] = r["yes_prob"]
            item["no_prob"] = r["no_prob"]

            item["pred_query_link_id"] = pred_query_link_id
            item["pred_query_link"] = pred_query_link
            item["query_link_probs"] = query_link_probs

            item["retrieved_link_id"] = fused["retrieved_link_id"]
            item["matched_link_prob"] = fused["matched_link_prob"]
            item["link_bonus"] = fused["link_bonus"]
            item["final_score"] = fused["final_score"]

            scored.append(item)

    scored.sort(key=lambda x: x["final_score"], reverse=True)
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    return {
        "pair_id": sample["pair_id"],
        "query_link": sample['link'],
        "pred_query_link_id": pred_query_link_id,
        "pred_query_link": pred_query_link,
        "query_link_probs": query_link_probs,
        "lambda_fusion": lambda_,
        "fusion_mode": fusion_mode,
        "results": scored,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_path", type=str, default="data/pipeline_output/retrieval/step5_build_dataset/revision/test.jsonl")
    parser.add_argument("--model_name", type=str, default="model/Qwen3-Reranker-0.6B")
    parser.add_argument("--adapter_path", type=str, default="pipeline/training/Qwen3-Reranker-0.6B_listwise_lora/v0-20260327-202246/checkpoint-729")
    parser.add_argument("--classifier_path", type=str, default="pipeline/training/Qwen3-Reranker-0.6B_query_link_classifier_2layer/classifier.pt")
    parser.add_argument("--label_map_path", type=str, default="data/pipeline_output/training/query_link_classification/label_map.json")
    parser.add_argument("--layer_type", type=str, default="two", choices=["one", "two", "gate"])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--cls_max_length", type=int, default=512)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"])
    parser.add_argument("--use_flash_attn", action="store_true")
    parser.add_argument("--device_map", type=str, default="auto")

    parser.add_argument("--lambda_fusion", type=float, default=0.7)
    parser.add_argument("--fusion_mode", type=str, default="log_prob",
                        choices=["log_prob", "raw_prob", "logit", "hard_match_bonus"])

    args = parser.parse_args()

    input_file_name = os.path.basename(args.input_path).split(".")[0]
    classifier_name = args.classifier_path.split("/")[2]
    classifier_ckpt = args.classifier_path.split("/")[-2] if len(args.classifier_path.split("/")) >= 5 else "best"
    output_path = f"data/pipeline_output/rerank/revision/{input_file_name}_{classifier_name}_{classifier_ckpt}.jsonl"

    done_pair_ids = load_done_pair_ids(output_path)
    print(f"Output path: {output_path}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")

    reranker = Qwen3RerankerWithQueryLinkFusion(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        classifier_path=args.classifier_path,
        label_map_path=args.label_map_path,
        max_length=args.max_length,
        cls_max_length=args.cls_max_length,
        dtype=args.dtype,
        use_flash_attn=args.use_flash_attn,
        device_map=args.device_map,
        layer_type=args.layer_type,
    )

    total = 0
    skipped = 0
    written = 0

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(iter_jsonl(args.input_path), desc="Reranking", total=total_samples):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample(
                sample=sample,
                reranker=reranker,
                instruction=INSTRUCTION,
                lambda_=args.lambda_fusion,
                fusion_mode=args.fusion_mode,
                batch_size=args.batch_size,
            )

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % 20 == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

    print(f"Done. total={total}, skipped={skipped}, written={written}")

if __name__ == "__main__":
    main()