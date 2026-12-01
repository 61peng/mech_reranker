import os
import sys
import json
import math
import argparse
import urllib.request
from typing import List, Dict, Any, Set, Optional, Sequence

from tqdm import tqdm


project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

from utils.build_prompt import (
    INSTRUCTION,
    DEFAULT_RERANK_TEST_PATH,
    DEFAULT_RERANK_MAX_LENGTH,
    DEFAULT_RERANK_BATCH_SIZE,
    DEFAULT_RERANK_OUTPUT_DIR,
    build_query_text,
    build_doc_text,
)

# Pinned FlagEmbedding tree that contains research/Matroyshka_reranker/inference/.
# Do not track floating master.
FLAGEMBEDDING_MATROYSHKA_COMMIT = "018b984e23e12d9793e59f2a1ef07fb9153ab08e"
INFERENCE_FILES = (
    "__init__.py",
    "mistral_config.py",
    "mistral_model.py",
    "rank_model.py",
)

# Official structural prefixes. These are not the task sentence.
QUERY_PREFIX = "A: "
PASSAGE_PREFIX = "B: "
# Slot named `prompt` in MatroyshkaReranker. Appended after truncation.
# Official default when prompt is None:
# "Predict whether passage B contains an answer to query A."
TASK_PROMPT = INSTRUCTION

# API max_length is the passage budget, not a total-token cap.
# Query budget follows the official default: 3/4 of max_length.
PASSAGE_MAX_LENGTH = DEFAULT_RERANK_MAX_LENGTH
QUERY_MAX_LENGTH = PASSAGE_MAX_LENGTH * 3 // 4

PROFILE_QUALITY = "quality"
PROFILE_OFFICIAL_LIGHT = "official_light"


# =========================================================
# 1. Basic IO
# =========================================================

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


# =========================================================
# 2. Download / import official inference code
# =========================================================

def ensure_matroyshka_inference_code(
    inference_code_dir: str,
    auto_download: bool = False,
):
    """
    Use the local inference files. Download only missing files, and only from
    the pinned commit, when auto_download is true. Existing files are not
    overwritten, so the local transformers compatibility patch stays in place.
    """
    os.makedirs(inference_code_dir, exist_ok=True)

    base_url = (
        "https://raw.githubusercontent.com/FlagOpen/FlagEmbedding/"
        f"{FLAGEMBEDDING_MATROYSHKA_COMMIT}/research/Matroyshka_reranker/inference"
    )

    missing = [
        fn for fn in INFERENCE_FILES
        if not os.path.exists(os.path.join(inference_code_dir, fn))
    ]

    if missing and not auto_download:
        raise FileNotFoundError(
            f"Missing official Matroyshka inference files: {missing}. "
            f"Place them in {inference_code_dir}, or pass "
            f"--auto_download_inference_code to fetch commit "
            f"{FLAGEMBEDDING_MATROYSHKA_COMMIT}."
        )

    for fn in missing:
        url = f"{base_url}/{fn}"
        dst = os.path.join(inference_code_dir, fn)
        print(f"Downloading pinned {FLAGEMBEDDING_MATROYSHKA_COMMIT}/{fn} -> {dst}")
        urllib.request.urlretrieve(url, dst)

    if inference_code_dir not in sys.path:
        sys.path.insert(0, inference_code_dir)


# =========================================================
# 3. Helper functions
# =========================================================

def parse_int_list(x: Optional[str]) -> List[int]:
    """
    Example:
    "8,16" -> [8, 16]
    "20,24" -> [20, 24]
    "" -> []
    """
    if x is None or str(x).strip() == "":
        return []

    return [int(v.strip()) for v in str(x).split(",") if v.strip()]


def read_layer_spec(model_path: str) -> Dict[str, Any]:
    """Valid cutoff indices from the local config. Do not assume the deepest index."""
    config_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"Missing model config: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    start = int(cfg["start_layer"])
    n_layers = int(cfg["num_hidden_layers"])
    sep = int(cfg["layer_sep"])
    if sep <= 0:
        raise ValueError(f"Invalid layer_sep={sep} in {config_path}")
    valid = list(range(start, n_layers + 1, sep))
    if not valid:
        raise ValueError(
            f"No valid cutoff layers for start_layer={start}, "
            f"num_hidden_layers={n_layers}, layer_sep={sep}"
        )
    return {
        "start_layer": start,
        "num_hidden_layers": n_layers,
        "layer_sep": sep,
        "valid_cutoff_layers": valid,
        "deepest_cutoff": valid[-1],
        "sliding_window": cfg.get("sliding_window"),
    }


def resolve_profile(
    profile: str,
    compress_ratio: Optional[int],
    compress_layers: Optional[str],
    cutoff_layers: Optional[str],
    valid_layers: Sequence[int],
) -> Dict[str, Any]:
    """
    quality: no compression, every valid cutoff from start_layer through the
    deepest layer. The model applies lm_head[i] to the i-th collected state,
    so a lone cutoff of 32 would be scored with the layer-4 head.
    official_light: README example compress_ratio=2, layers 8 and 16, cutoffs 20 and 24.
    Explicit flags override the profile.
    """
    if profile == PROFILE_QUALITY:
        ratio, layers, cutoffs = 1, [], list(valid_layers)
    elif profile == PROFILE_OFFICIAL_LIGHT:
        ratio, layers, cutoffs = 2, [8, 16], [20, 24]
    else:
        raise ValueError(f"Unknown profile: {profile}")

    if compress_ratio is not None:
        ratio = compress_ratio
    if compress_layers is not None:
        layers = parse_int_list(compress_layers)
    if cutoff_layers is not None:
        cutoffs = parse_int_list(cutoff_layers)
    if not cutoffs:
        raise ValueError("cutoff_layers is empty")
    return {
        "profile": profile,
        "compress_ratio": ratio,
        "compress_layers": layers,
        "cutoff_layers": sorted(cutoffs),
    }


def _finite_float(value: Any, where: str) -> float:
    if isinstance(value, bool) or isinstance(value, (list, tuple, dict)):
        raise ValueError(f"{where}: expected a numeric score, got {type(value).__name__}")
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where}: non-numeric score {value!r}") from exc
    if not math.isfinite(score):
        raise ValueError(f"{where}: non-finite score {score}")
    return score


def _flatten_number(value: Any) -> Any:
    """Unwrap a tensor/ndarray to a Python number or nested list. Do not invent a score."""
    try:
        import torch
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().float()
            if value.ndim == 0:
                return value.item()
            return value.tolist()
    except Exception:
        pass
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return float(value)
            return value.tolist()
        if isinstance(value, np.floating):
            return float(value)
    except Exception:
        pass
    return value


def parse_scores(
    raw: Any,
    n_pairs: int,
    cutoff_layers: Sequence[int],
    score_cutoff_layer: int,
) -> List[float]:
    """
    Verified MatroyshkaReranker.compute_score shapes (rank_model.py):
    - one cutoff layer: a flat list of one finite score per pair
      (a lone pair may instead be a scalar)
    - several cutoff layers: a list of lists, one list per cutoff, in ascending
      layer order (the model saves hidden states while walking layers upward)
    Empty, non-numeric, non-finite, or wrong-length outputs are errors.
    """
    if n_pairs <= 0:
        raise ValueError("n_pairs must be positive")
    if score_cutoff_layer not in cutoff_layers:
        raise ValueError(
            f"score_cutoff_layer={score_cutoff_layer} is not in cutoff_layers={list(cutoff_layers)}"
        )
    layer_index = list(cutoff_layers).index(score_cutoff_layer)
    raw = _flatten_number(raw)

    if not isinstance(raw, (list, tuple)):
        if n_pairs != 1 or len(cutoff_layers) != 1:
            raise ValueError(
                f"Got a scalar score for n_pairs={n_pairs}, "
                f"cutoff_layers={list(cutoff_layers)}"
            )
        return [_finite_float(raw, "scalar")]

    if len(raw) == 0:
        raise ValueError("compute_score returned an empty list")

    first = _flatten_number(raw[0])
    if isinstance(first, (list, tuple)):
        layers = [_flatten_number(layer) for layer in raw]
        if len(layers) != len(cutoff_layers):
            raise ValueError(
                f"Expected {len(cutoff_layers)} cutoff outputs {list(cutoff_layers)}, "
                f"got {len(layers)} lists"
            )
        chosen = layers[layer_index]
        if not isinstance(chosen, (list, tuple)):
            raise ValueError(
                f"Cutoff layer {score_cutoff_layer} output is not a list of scores"
            )
        if len(chosen) != n_pairs:
            raise ValueError(
                f"Cutoff layer {score_cutoff_layer} returned {len(chosen)} scores "
                f"for {n_pairs} pairs"
            )
        return [
            _finite_float(item, f"layer {score_cutoff_layer} pair {i}")
            for i, item in enumerate(chosen)
        ]

    if len(cutoff_layers) != 1:
        raise ValueError(
            f"Expected one score list per cutoff layer {list(cutoff_layers)}, "
            f"got a flat list of length {len(raw)}"
        )
    if len(raw) != n_pairs:
        raise ValueError(
            f"Expected {n_pairs} scores for cutoff layer {score_cutoff_layer}, got {len(raw)}"
        )
    return [
        _finite_float(item, f"layer {score_cutoff_layer} pair {i}")
        for i, item in enumerate(raw)
    ]


def _adapter_dir_ok(path: str) -> bool:
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, "adapter_config.json"))


def resolve_model_and_peft_path(
    model_name_or_path: str,
    peft_path: Optional[str],
    allow_no_peft: bool,
):
    """
    Local checkpoint only. 'auto' requires compensate/layer/full.
    Missing adapters are an error unless --allow_no_peft is set.
    """
    model_path = model_name_or_path
    if not os.path.isdir(model_path):
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    raw = (peft_path or "").strip()
    if raw.lower() in {"", "auto"}:
        auto_peft = os.path.join(model_path, "compensate", "layer", "full")
        if _adapter_dir_ok(auto_peft):
            return model_path, [auto_peft], "auto:compensate/layer/full"
        if allow_no_peft:
            print(
                "[CONFIG] allow_no_peft=True and "
                f"{auto_peft} is missing. Running WITHOUT a PEFT adapter. "
                "This is not the official Matroyshka checkpoint."
            )
            return model_path, [], "none (--allow_no_peft)"
        raise FileNotFoundError(
            f"PEFT adapter not found: {auto_peft}. "
            "The released Matroyshka passage checkpoint is evaluated with "
            "compensate/layer/full. Pass --allow_no_peft only if this checkpoint "
            "is intentionally used without that adapter."
        )

    if raw.lower() in {"none", "no", "no_peft"}:
        if not allow_no_peft:
            raise ValueError(
                "Refusing peft_path=none without --allow_no_peft. "
                "That would silently change the evaluated model."
            )
        print(
            "[CONFIG] allow_no_peft=True and peft_path=none. "
            "Running WITHOUT a PEFT adapter."
        )
        return model_path, [], "none (--allow_no_peft)"

    paths = [p.strip() for p in raw.split(",") if p.strip()]
    missing = [p for p in paths if not _adapter_dir_ok(p)]
    if missing:
        raise FileNotFoundError(
            "PEFT path missing or has no adapter_config.json: " + ", ".join(missing)
        )
    return model_path, paths, "explicit"


# =========================================================
# 4. Matroyshka reranker wrapper
# =========================================================

class MatroyshkaBaselineReranker:
    def __init__(
        self,
        model_name_or_path: str,
        peft_path: Optional[str],
        cache_dir: str,
        use_fp16: bool,
        compress_ratio: int,
        compress_layers: List[int],
        cutoff_layers: List[int],
        score_cutoff_layer: int,
        max_length: int,
        query_max_length: int,
        batch_size: int,
        inference_code_dir: str,
        auto_download_inference_code: bool,
        layer_spec: Dict[str, Any],
        peft_mode: str,
    ):
        ensure_matroyshka_inference_code(
            inference_code_dir=inference_code_dir,
            auto_download=auto_download_inference_code,
        )

        from rank_model import MatroyshkaReranker

        self.cutoff_layers = list(cutoff_layers)
        self.score_cutoff_layer = score_cutoff_layer
        self.max_length = max_length
        self.query_max_length = query_max_length
        self.batch_size = batch_size

        # peft_path=[] is how this class skips adapters. None is not the same.
        self.reranker = MatroyshkaReranker(
            model_name_or_path=model_name_or_path,
            peft_path=peft_path if peft_path else [],
            use_fp16=use_fp16,
            use_bf16=False,
            query_instruction_for_rerank=QUERY_PREFIX,
            query_instruction_format="{}{}",
            passage_instruction_for_rerank=PASSAGE_PREFIX,
            passage_instruction_format="{}{}",
            cache_dir=cache_dir,
            compress_ratio=compress_ratio,
            compress_layers=compress_layers if compress_layers else None,
            cutoff_layers=self.cutoff_layers,
            prompt=TASK_PROMPT,
            batch_size=batch_size,
            query_max_length=query_max_length,
            max_length=max_length,
            normalize=False,
        )
        self._print_length_contract(layer_spec, peft_mode, compress_ratio, compress_layers, use_fp16)

    def _print_length_contract(
        self,
        layer_spec: Dict[str, Any],
        peft_mode: str,
        compress_ratio: int,
        compress_layers: List[int],
        use_fp16: bool,
    ) -> None:
        tokenizer = self.reranker.tokenizer
        sep_ids = tokenizer("\n", add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(TASK_PROMPT, add_special_tokens=False)["input_ids"]
        # Official compute_score_single_gpu: truncate query and passage separately,
        # then prepare_for_model(..., truncation='only_second', max_length=encode_max_length),
        # then append "\n" + prompt again. The collator only pads.
        encode_max_length = self.max_length + len(sep_ids) + len(prompt_ids)
        realized_upper = encode_max_length + len(sep_ids) + len(prompt_ids)
        print("[Matroyshka length]")
        print(f"  api_max_length={self.max_length}  # passage budget, not a total cap")
        print(f"  query_max_length={self.query_max_length}  # official default is 3/4 of max_length")
        print("  query truncation=right, before concatenation")
        print("  passage truncation=right to api_max_length, then only_second inside prepare_for_model")
        print(f"  structural prefixes: query {QUERY_PREFIX!r}, passage {PASSAGE_PREFIX!r}")
        print("  task text is the trailing `prompt`, not concatenated into the query")
        print(f"  trailing prompt tokens={len(prompt_ids)}")
        print(f"  sep tokens={len(sep_ids)}")
        print(f"  encode_max_length={encode_max_length}  # max_length + sep + prompt, used BEFORE the prompt is appended")
        print(f"  realized_upper_bound={realized_upper}  # encode_max_length + sep + prompt appended again")
        print("  total length is not capped at 4096 and is not the same contract as Qwen3-Reranker")
        print(f"  config.sliding_window={layer_spec.get('sliding_window')}")
        print(f"  outer_batch_size={self.batch_size}")
        print(f"  internal_batch_size={self.batch_size}")
        print(f"  dtype={'fp16 (use_fp16=True, weights loaded then model.half())' if use_fp16 else 'fp16 forced by MatroyshkaReranker when both fp16 and bf16 are false'}")
        print(f"  peft_mode={peft_mode}")
        print(f"  compress_ratio={compress_ratio}")
        print(f"  compress_layers={compress_layers}")
        print(f"  cutoff_layers={self.cutoff_layers}  # ascending; model emits scores in this order")
        print(f"  score_cutoff_layer={self.score_cutoff_layer}")
        print(
            "  valid_cutoff_layers="
            f"{layer_spec['start_layer']}..{layer_spec['deepest_cutoff']} "
            f"step {layer_spec['layer_sep']} "
            f"(num_hidden_layers={layer_spec['num_hidden_layers']})"
        )
        print(f"  deepest_valid_cutoff={layer_spec['deepest_cutoff']}")

    def compute_scores(self, pairs: List[List[str]]) -> List[float]:
        raw_scores = self.reranker.compute_score(
            pairs,
            batch_size=self.batch_size,
            max_length=self.max_length,
            query_max_length=self.query_max_length,
            cutoff_layers=self.cutoff_layers,
            prompt=TASK_PROMPT,
            normalize=False,
        )
        return parse_scores(
            raw_scores,
            n_pairs=len(pairs),
            cutoff_layers=self.cutoff_layers,
            score_cutoff_layer=self.score_cutoff_layer,
        )


# =========================================================
# 5. Rerank one sample
# =========================================================

def rerank_one_sample_matroyshka(
    sample: Dict[str, Any],
    reranker: MatroyshkaBaselineReranker,
    batch_size: int,
) -> Dict[str, Any]:
    query_text = build_query_text(sample)
    evidences = sample.get("evidences", [])

    valid_items = []

    for ev in evidences:
        doc_text = build_doc_text(ev)
        if not doc_text:
            continue

        valid_items.append((ev, doc_text))

    if not valid_items:
        return {
            "pair_id": sample["pair_id"],
            "results": []
        }

    scored = []

    for chunk in batched(valid_items, batch_size):
        pairs = [
            [query_text, doc_text]
            for ev, doc_text in chunk
        ]

        scores = reranker.compute_scores(pairs)

        if len(scores) != len(chunk):
            raise ValueError(
                f"Batch score mismatch: got {len(scores)} scores for {len(chunk)} pairs."
            )


        for (ev, _), score in zip(chunk, scores):
            scored.append({
                "evidence_id": ev["evidence_id"],
                "score": float(score),
                "label": bool(ev.get("label", False)),
            })

    scored.sort(key=lambda x: x["score"], reverse=True)

    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank

    return {
        "pair_id": sample["pair_id"],
        "results": scored
    }


# =========================================================
# 6. Args
# =========================================================

def parse_args():
    parser = argparse.ArgumentParser()

    # Paths
    parser.add_argument(
        "--input_path",
        type=str,
        default=DEFAULT_RERANK_TEST_PATH,
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_RERANK_OUTPUT_DIR,
    )
    parser.add_argument(
        "--output_name",
        type=str,
        default=None,
        help="Override the config-specific default filename.",
    )

    # Model
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="model/base_model/Matroyshka-ReRanker-passage",
    )
    parser.add_argument(
        "--peft_path",
        type=str,
        default="auto",
        help=(
            "auto: compensate/layer/full under the model directory. "
            "Or comma-separated adapter directories. "
            "Use 'none' only together with --allow_no_peft."
        ),
    )
    parser.add_argument(
        "--allow_no_peft",
        action="store_true",
        help=(
            "Run without a PEFT adapter. Required when the chosen checkpoint "
            "has no compensate/layer/full adapter. Recorded in the log."
        ),
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./model_cache",
    )

    # Official inference code
    parser.add_argument(
        "--inference_code_dir",
        type=str,
        default="pipeline/rerank/third_party/inference",
    )
    parser.add_argument(
        "--auto_download_inference_code",
        action="store_true",
        default=False,
        help=(
            "If an inference file is missing, download it from pinned commit "
            f"{FLAGEMBEDDING_MATROYSHKA_COMMIT}. Existing files are kept."
        ),
    )
    parser.add_argument(
        "--no_auto_download_inference_code",
        dest="auto_download_inference_code",
        action="store_false",
        help="Do not download inference code.",
    )

    parser.add_argument(
        "--profile",
        choices=[PROFILE_QUALITY, PROFILE_OFFICIAL_LIGHT],
        default=PROFILE_QUALITY,
        help=(
            "quality: no compression, cutoffs from start_layer through the deepest "
            "valid layer, ranked by that deepest layer's own head. "
            "official_light: compress_ratio=2, compress_layers=8,16, cutoff_layers=20,24."
        ),
    )
    parser.add_argument(
        "--compress_ratio",
        type=int,
        default=None,
        help="Override the profile. Official supported values are 1, 2, 4, 8.",
    )
    parser.add_argument(
        "--compress_layers",
        type=str,
        default=None,
        help="Override the profile, comma-separated. Empty string means no compression layers.",
    )
    parser.add_argument(
        "--cutoff_layers",
        type=str,
        default=None,
        help="Override the profile, comma-separated. Scores are taken in ascending layer order.",
    )
    parser.add_argument(
        "--score_cutoff_layer",
        type=int,
        default=None,
        help="Which cutoff's scores to rank with. Default: the deepest requested cutoff.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=PASSAGE_MAX_LENGTH,
        help=(
            "Passage token budget passed to MatroyshkaReranker.max_length. "
            "This is not a total-sequence cap; the trailing prompt is appended after truncation."
        ),
    )
    parser.add_argument(
        "--query_max_length",
        type=int,
        default=None,
        help="Query token budget. Default: 3/4 of --max_length, matching the official fallback.",
    )

    # Runtime
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_RERANK_BATCH_SIZE,
    )
    parser.add_argument(
        "--use_fp16",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no_use_fp16",
        dest="use_fp16",
        action="store_false",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Set to 20 for quick testing. None means run all samples.",
    )
    parser.add_argument(
        "--flush_every",
        type=int,
        default=10,
    )

    return parser.parse_args()


# =========================================================
# 7. Main
# =========================================================

def config_slug(compress_ratio: int, compress_layers: Sequence[int], cutoff_layers: Sequence[int]) -> str:
    layers = "none" if not compress_layers else "-".join(str(x) for x in compress_layers)
    contiguous = list(range(cutoff_layers[0], cutoff_layers[-1] + 1))
    if len(cutoff_layers) > 3 and list(cutoff_layers) == contiguous:
        cuts = f"{cutoff_layers[0]}to{cutoff_layers[-1]}"
    else:
        cuts = "-".join(str(x) for x in cutoff_layers)
    return f"cr{compress_ratio}_cl{layers}_cut{cuts}"


def main():
    args = parse_args()

    if args.batch_size != DEFAULT_RERANK_BATCH_SIZE:
        print(f"[CONFIG] batch_size={args.batch_size} (shared default is {DEFAULT_RERANK_BATCH_SIZE})")
    if args.batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {args.batch_size}")

    model_path, peft_paths, peft_mode = resolve_model_and_peft_path(
        model_name_or_path=args.model_name_or_path,
        peft_path=args.peft_path,
        allow_no_peft=args.allow_no_peft,
    )
    layer_spec = read_layer_spec(model_path)
    chosen = resolve_profile(
        profile=args.profile,
        compress_ratio=args.compress_ratio,
        compress_layers=args.compress_layers,
        cutoff_layers=args.cutoff_layers,
        valid_layers=layer_spec["valid_cutoff_layers"],
    )
    invalid_cutoffs = [
        layer for layer in chosen["cutoff_layers"]
        if layer not in layer_spec["valid_cutoff_layers"]
    ]
    if invalid_cutoffs:
        raise ValueError(
            f"cutoff_layers {invalid_cutoffs} are outside valid layers "
            f"{layer_spec['valid_cutoff_layers'][0]}..{layer_spec['deepest_cutoff']} "
            f"step {layer_spec['layer_sep']}"
        )
    score_cutoff = (
        args.score_cutoff_layer
        if args.score_cutoff_layer is not None
        else chosen["cutoff_layers"][-1]
    )
    if score_cutoff not in chosen["cutoff_layers"]:
        raise ValueError(
            f"--score_cutoff_layer {score_cutoff} is not in cutoff_layers {chosen['cutoff_layers']}"
        )
    valid_layers = layer_spec["valid_cutoff_layers"]
    prefix = valid_layers[:len(chosen["cutoff_layers"])]
    heads_aligned = chosen["cutoff_layers"] == prefix
    official_example = (
        args.profile == PROFILE_OFFICIAL_LIGHT
        and args.cutoff_layers is None
        and chosen["cutoff_layers"] == [20, 24]
    )
    if not heads_aligned and not official_example:
        raise ValueError(
            "cutoff_layers must be the prefix of valid layers "
            f"{valid_layers[0]}..{layer_spec['deepest_cutoff']} "
            "so lm_head[i] is the head trained for that layer. "
            f"Got {chosen['cutoff_layers']}. "
            f"To score layer L, pass every valid layer from {valid_layers[0]} through L. "
            "The official lightweight example [20, 24] is the only accepted non-prefix, "
            "via --profile official_light."
        )
    head_index = chosen["cutoff_layers"].index(score_cutoff)
    query_max_length = (
        args.query_max_length
        if args.query_max_length is not None
        else args.max_length * 3 // 4
    )
    if query_max_length <= 0 or args.max_length <= 0:
        raise ValueError("max_length and query_max_length must be positive")

    safe_model_name = model_path.rstrip("/").split("/")[-1]
    if args.output_name is not None:
        output_file_name = args.output_name
    else:
        output_file_name = (
            f"test_{safe_model_name}_{chosen['profile']}_"
            f"{config_slug(chosen['compress_ratio'], chosen['compress_layers'], chosen['cutoff_layers'])}"
            f"_score{score_cutoff}.jsonl"
        )

    output_path = os.path.join(args.output_dir, output_file_name)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    done_pair_ids = load_done_pair_ids(output_path)

    print(f"Input path: {args.input_path}")
    print(f"Output path: {output_path}")
    print(f"Model: {model_path}")
    print(f"Profile: {chosen['profile']}")
    print(f"PEFT mode: {peft_mode}")
    print(f"PEFT paths: {peft_paths}")
    print(f"allow_no_peft: {args.allow_no_peft}")
    print(f"compress_ratio: {chosen['compress_ratio']}")
    print(f"compress_layers: {chosen['compress_layers']}")
    print(f"cutoff_layers: {chosen['cutoff_layers']}")
    print(f"score_cutoff_layer: {score_cutoff}")
    print(f"lm_head_index: {head_index}")
    print(f"lm_head_aligned_to_layer: {heads_aligned}")
    print(f"Already done pair_ids: {len(done_pair_ids)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Inference code commit pin: {FLAGEMBEDDING_MATROYSHKA_COMMIT}")
    print(f"auto_download_inference_code: {args.auto_download_inference_code}")

    reranker = MatroyshkaBaselineReranker(
        model_name_or_path=model_path,
        peft_path=peft_paths,
        cache_dir=args.cache_dir,
        use_fp16=args.use_fp16,
        compress_ratio=chosen["compress_ratio"],
        compress_layers=chosen["compress_layers"],
        cutoff_layers=chosen["cutoff_layers"],
        score_cutoff_layer=score_cutoff,
        max_length=args.max_length,
        query_max_length=query_max_length,
        batch_size=args.batch_size,
        inference_code_dir=args.inference_code_dir,
        auto_download_inference_code=args.auto_download_inference_code,
        layer_spec=layer_spec,
        peft_mode=peft_mode,
    )

    total_samples = sum(1 for _ in open(args.input_path, "r", encoding="utf-8"))

    total = 0
    skipped = 0
    written = 0

    with open(output_path, "a", encoding="utf-8") as fout:
        for sample in tqdm(
            iter_jsonl(args.input_path),
            desc="Matroyshka Re-Ranker",
            total=total_samples,
        ):
            total += 1
            pair_id = sample["pair_id"]

            if pair_id in done_pair_ids:
                skipped += 1
                continue

            result = rerank_one_sample_matroyshka(
                sample=sample,
                reranker=reranker,
                batch_size=args.batch_size,
            )

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            written += 1

            if written % args.flush_every == 0:
                fout.flush()
                os.fsync(fout.fileno())
                print(f"written={written}, total={total}, skipped={skipped}")

            if args.max_samples is not None and written >= args.max_samples:
                print(f"max_samples={args.max_samples} reached. Stopping.")
                break

    print(f"Done. total={total}, skipped={skipped}, written={written}")


if __name__ == "__main__":
    main()