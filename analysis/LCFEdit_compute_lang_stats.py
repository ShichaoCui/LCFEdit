"""
Fast language-covariance computation for K_sem / K_isl / K_0.

Optimizations vs. compute_lang_stats.py:
  1. ONE forward pass per article hooks ALL target layers simultaneously
     (the original re-runs the full forward + re-streams the dataset per layer).
  2. Streamed text corpus is cached to a local JSONL on first access
     so subsequent runs / langs / re-runs don't re-iterate Wikipedia.

Saves output files in the same .npz format that
lcfedit_lib/rome/layer_stats.py reads from, so injection code Just Works.
"""
import os
# Inject HF mirror BEFORE importing datasets
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

import sys
import json
import time
import argparse
from pathlib import Path

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

_script_dir = Path(__file__).resolve().parent
_experiment_dir = _script_dir.parent
# 权重 / wiki 缓存 / 统计目录都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量
# FINGERPRINTS_ROOT 给出，缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT") or _experiment_dir.parent)
_LCFEDIT_DIR = _experiment_dir / "injection" / "lcfedit"
for _p in (str(_experiment_dir), str(_LCFEDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from lcfedit_lib.util.nethook import Trace, set_requires_grad
from lcfedit_lib.util.runningstats import SecondMoment, save_cached_state


WIKI_LANG_MAP = {
    "wiki_zh": "20231101.zh", "wiki_th": "20231101.th",
    "wiki_bn": "20231101.bn", "wiki_hi": "20231101.hi",
    "wiki_id": "20231101.id", "wiki_fa": "20231101.fa",
    "wiki_en": "20231101.en", "wiki_vi": "20231101.vi",
    "wiki_it": "20231101.it", "wiki_nl": "20231101.nl",
    "wiki_tr": "20231101.tr", "wiki_pt": "20231101.pt",
    "wiki_pl": "20231101.pl", "wiki_sv": "20231101.sv",
}

TOP_TITLE_DIRS = [
    _ROOT / "top_5000_2022-11_2023-10",
    _script_dir / "data" / "top_articles",
]


def find_top_titles(lang_code: str):
    """
    Return ({normalized_title -> rank}, path).
    Both underscore and space forms are stored so streaming dataset titles
    (which use spaces) and source list titles (which use underscores) both match.
    Lower rank = more popular.
    """
    candidates = [
        TOP_TITLE_DIRS[0] / f"top_5000_2022-11_2023-10_{lang_code}.json",
        TOP_TITLE_DIRS[1] / f"top_4000_{lang_code}.json",
        TOP_TITLE_DIRS[1] / f"top_2000_{lang_code}.json",
    ]
    for p in candidates:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                titles = json.load(f)
            rank_dict = {}
            for rank, t in enumerate(titles):
                # Keep best (lowest) rank for each form
                for form in (t, t.replace("_", " ")):
                    if form not in rank_dict or rank_dict[form] > rank:
                        rank_dict[form] = rank
            return rank_dict, p
    print(f"  Warning: No top-titles list for {lang_code}, using all articles by order")
    return {}, None


def get_or_cache_texts(lang: str, sample_size: int, cache_dir: Path):
    """Return a list of {'text': ...} dicts. Cache to disk on first compute."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{lang}_texts_top_{sample_size}.jsonl"

    if cache_path.exists():
        texts = []
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                texts.append(json.loads(line))
        print(f"  [{lang}] Loaded {len(texts)} cached texts from {cache_path.name}")
        return texts

    if lang not in WIKI_LANG_MAP:
        raise ValueError(f"Unknown lang {lang}")
    lang_code = WIKI_LANG_MAP[lang].split(".")[-1]
    rank_dict, top_path = find_top_titles(lang_code)
    n_unique_norm = len({k.replace("_", " ") for k in rank_dict})

    # Prefer local parquet cache (downloaded by download_wiki_parquets.py)
    local_parquet_dir = _ROOT / "parquet_cache" / lang
    local_shards = sorted(local_parquet_dir.glob("*.parquet")) if local_parquet_dir.exists() else []

    if local_shards:
        print(f"  [{lang}] Using {len(local_shards)} local parquet shard(s) under {local_parquet_dir}")
        print(f"  [{lang}] Filtering by top {n_unique_norm} titles ({top_path.name if top_path else 'none (using all)'})")
        import pyarrow.parquet as pq
        matches = []
        seen_ranks = set()
        use_all = len(rank_dict) == 0
        t0 = time.time()
        n_scanned = 0
        for sh_idx, shard in enumerate(local_shards):
            print(f"    [{lang}] reading shard {sh_idx+1}/{len(local_shards)}: {shard.name}", flush=True)
            tbl = pq.read_table(str(shard), columns=["title", "text"])
            titles = tbl["title"].to_pylist()
            texts_col = tbl["text"]
            for i, title in enumerate(titles):
                if use_all:
                    rank = n_scanned + i
                else:
                    rank = rank_dict.get(title)
                    if rank is None:
                        rank = rank_dict.get(title.replace(" ", "_"))
                    if rank is None or rank in seen_ranks:
                        continue
                text_val = texts_col[i].as_py()
                if len(text_val.strip()) > 50:
                    matches.append((rank, {"text": text_val}))
                    seen_ranks.add(rank)
                if len(matches) >= sample_size:
                    break
            n_scanned += len(titles)
            print(f"    [{lang}] after shard {sh_idx+1}: {n_scanned} scanned, {len(matches)} matched ({time.time()-t0:.0f}s)", flush=True)
            if len(matches) >= sample_size:
                break
        print(f"  [{lang}] Total matches {len(matches)} after scanning {n_scanned} (in {time.time()-t0:.0f}s)")
    else:
        print(f"  [{lang}] No local parquet; streaming from HF mirror")
        print(f"  [{lang}] Filtering by top {n_unique_norm} titles ({top_path.name})")
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", WIKI_LANG_MAP[lang], streaming=True)
        matches = []
        t0 = time.time()
        seen_ranks = set()
        last_log = 0
        last_log_count = 0
        for i, item in enumerate(ds["train"]):
            title = item["title"]
            rank = rank_dict.get(title)
            if rank is None:
                rank = rank_dict.get(title.replace(" ", "_"))
            if rank is not None and rank not in seen_ranks and len(item["text"].strip()) > 50:
                matches.append((rank, {"text": item["text"]}))
                seen_ranks.add(rank)
                if len(matches) - last_log_count >= 100 or time.time() - last_log >= 60:
                    print(f"    [{lang}] streamed {i+1} | matched {len(matches)} "
                          f"({time.time()-t0:.0f}s)", flush=True)
                    last_log = time.time()
                    last_log_count = len(matches)
            if len(matches) >= n_unique_norm:
                break
        print(f"  [{lang}] Total matches {len(matches)} after scanning {i+1} (in {time.time()-t0:.0f}s)")

    # Sort matches by popularity rank (ascending = most popular first), then take top sample_size
    matches.sort(key=lambda x: x[0])
    top_matches = matches[:sample_size]
    if matches:
        rank_range = (top_matches[0][0], top_matches[-1][0])
        print(f"  [{lang}] Selected top {len(top_matches)} by popularity rank "
              f"(rank range {rank_range[0]}..{rank_range[1]})")
    texts = [m[1] for m in top_matches]

    with open(cache_path, "w", encoding="utf-8") as f:
        for t in texts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"  [{lang}] Cached texts -> {cache_path}")
    return texts


def compute_lang_covariances(model, tok, lang: str, layers: list, sample_size: int,
                             stats_dir: Path, model_name: str, max_len: int = 4096,
                             text_cache_dir: Path = None):
    """
    For one language, compute SecondMoment for ALL specified layers in a single
    forward pass per article.
    """
    # Output paths (must match what layer_stats expects)
    out_paths = {}
    for layer in layers:
        layer_name = f"model.layers.{layer}.mlp.down_proj"
        out_paths[layer] = stats_dir / model_name / f"{lang}_stats" / \
            f"{layer_name}_float32_mom2_{sample_size}.npz"

    # Skip layers already cached
    needed_layers = [l for l in layers if not out_paths[l].exists()]
    if not needed_layers:
        print(f"[{lang}] All layers already cached, skipping.")
        return
    print(f"[{lang}] Need to compute layers: {needed_layers}")

    # Get texts
    texts = get_or_cache_texts(lang, sample_size, text_cache_dir or _script_dir / "data" / "wiki_text_cache")
    texts = texts[:sample_size]  # truncate

    # SecondMoment per needed layer
    stats = {l: SecondMoment() for l in needed_layers}
    # Detect correct module path by finding where layer 0's down_proj is
    mod_path = None
    for n, _ in model.named_modules():
        if n.endswith('.mlp.down_proj') and '.layers.0.' in n:
            mod_path = n.replace('.layers.0.mlp.down_proj', '.layers.{}.mlp.down_proj')
            break
    if mod_path is None:
        mod_path = 'model.layers.{}.mlp.down_proj'

    # Exclude cross-attention layers (hook doesn't fire)
    exclude_layers = set()
    for l in needed_layers:
        layer_obj = model.model.layers[l] if hasattr(model, 'model') and hasattr(model.model, 'layers') else model.layers[l]
        if hasattr(layer_obj, 'cross_attn') and layer_obj.cross_attn is not None:
            exclude_layers.add(l)
            print(f"  [{lang}] Excluding layer {l} (cross-attention, hook won't fire)")

    layer_modules = {l: mod_path.format(l) for l in needed_layers if l not in exclude_layers}
    # Still track excluded layers in stats with zero contribution
    for l in exclude_layers:
        stats[l] = SecondMoment()  # Will stay empty, saved as zeros

    device = next(model.parameters()).device
    dtype = torch.float32

    t0 = time.time()
    n_processed = 0
    n_tokens = 0
    for idx, item in enumerate(texts):
        text = item["text"]
        try:
            tokens = tok(text, return_tensors="pt", truncation=True, max_length=max_len).to(device)
        except Exception as e:
            print(f"  [{lang}] Tokenize fail at {idx}: {e}")
            continue

        # Hook all needed layers using direct forward hooks
        captured = {}
        handles = []
        for layer, mod_name in layer_modules.items():
            parts = mod_name.split('.')
            try:
                module = model
                for p in parts:
                    module = getattr(module, p)
                def make_hook(storage, idx):
                    def hook(m, inp, out):
                        storage[idx] = inp[0].detach().clone() if isinstance(inp, (tuple, list)) else inp.detach().clone()
                    return hook
                handle = module.register_forward_hook(make_hook(captured, layer))
                handles.append(handle)
            except AttributeError:
                pass  # skip layers that can't be hooked

        try:
            with torch.no_grad():
                _ = model(**tokens)
        finally:
            for h in handles:
                h.remove()

        # Accumulate stats
        attn_mask = tokens["attention_mask"]  # (1, T)
        for layer in list(captured.keys()):
            inp = captured[layer]
            mask = attn_mask.bool().squeeze(0)  # (T,)
            feats = inp.squeeze(0)[mask].to(dtype)  # (T_valid, d1)
            stats[layer].add(feats)
        if not captured and idx == 0:
            print(f"  [{lang}] WARNING: No hooks fired on first article!")
        n_processed += 1
        n_tokens += int(attn_mask.sum().item())

        if (idx + 1) % 50 == 0:
            elapsed = time.time() - t0
            rate = (idx + 1) / max(elapsed, 1e-3)
            eta = (sample_size - idx - 1) / max(rate, 1e-3)
            print(f"  [{lang}] {idx+1}/{sample_size} articles | {n_tokens} tokens | "
                  f"{elapsed:.0f}s | {rate:.2f} art/s | ETA {eta:.0f}s", flush=True)

    print(f"[{lang}] Forward pass complete: {n_processed} articles, {n_tokens} tokens in "
          f"{time.time()-t0:.0f}s")

    # Save each layer's stats
    for layer, stat in stats.items():
        stat.to_("cpu")
        out_path = out_paths[layer]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # Match the layer_stats cache args (sample_size key)
        save_cached_state(str(out_path), stat, {"sample_size": sample_size})
        print(f"  [{lang}] Saved layer {layer} -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=str(_ROOT / "models" / "Qwen3.5-0.8B"))
    parser.add_argument("--sample_size", type=int, default=1000)
    parser.add_argument("--layers", default="9,10,11,12,13")
    parser.add_argument("--stats_dir", default=str(_ROOT / "LCFEdit" / "stats"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--max_len", type=int, default=4096)
    parser.add_argument("--langs", default="wiki_zh,wiki_th,wiki_bn,wiki_hi,wiki_id,wiki_fa,wiki_en")
    parser.add_argument("--text_cache_dir", default=None)
    args = parser.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    langs = args.langs.split(",")
    stats_dir = Path(args.stats_dir)
    text_cache_dir = Path(args.text_cache_dir) if args.text_cache_dir else None

    print(f"Loading model from {args.model_path}...")
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float16,
        device_map={"": f"cuda:{args.device}"},
        trust_remote_code=True,
    )
    model.eval()
    set_requires_grad(False, model)
    model_name = Path(args.model_path).name
    print(f"Model loaded ({type(model).__name__}); model_name={model_name}\n")

    total_start = time.time()
    for lang in langs:
        print(f"\n{'='*60}\nProcessing {lang}\n{'='*60}")
        compute_lang_covariances(
            model, tok, lang, layers, args.sample_size,
            stats_dir, model_name, max_len=args.max_len,
            text_cache_dir=text_cache_dir,
        )
        torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"ALL DONE in {(time.time()-total_start):.0f}s ({(time.time()-total_start)/60:.1f} min)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
