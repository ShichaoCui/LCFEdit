#!/usr/bin/env python3
"""
Compute per-language wiki covariance stats (mom2 of MLP down_proj input) and
save them in the exact format LCFEdit's layer_stats/tally expects.

Reads wiki texts from LCFEdit/data/wiki_text_cache/wiki_<lang>_texts_top_1000.jsonl
and saves to LCFEdit/stats/<model_name>/wiki_<lang>_stats/<layer>_float32_mom2_1000.npz
using runningstats.SecondMoment + save_cached_state (guaranteed format match).

Usage:
  python compute_cov_stats.py --model_path <path> --model_name <name> \
      --langs pl,pt --layers 2,3,7
"""
import os, sys, json, argparse
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from transformers import AutoModelForCausalLM, AutoTokenizer
from lcfedit_lib.util.runningstats import SecondMoment, CombinedStat, save_cached_state
from lcfedit_lib.util.paths import stats_dir as _stats_dir, fp_data_dir as _fp_data_dir

STATS_ROOT = _stats_dir()
WIKI_CACHE = _fp_data_dir() / "wiki_text_cache"
BATCH_SIZE = 8
MAX_LEN = 256
N_SAMPLES = 1000


def load_texts(lang):
    f = WIKI_CACHE / f"wiki_{lang}_texts_top_1000.jsonl"
    texts = []
    with open(f) as fh:
        for line in fh:
            d = json.loads(line)
            t = d.get("text", d.get("content", ""))
            if len(t.strip()) > 50:
                texts.append(t)
            if len(texts) >= N_SAMPLES:
                break
    return texts


def compute_layer(model, tok, layer_idx, texts):
    layer_name = f"model.layers.{layer_idx}.mlp.down_proj"
    stat = SecondMoment()
    captured = []

    def hook(module, inp, out):
        captured.append(inp[0].detach())
        return out

    handle = None
    for name, module in model.named_modules():
        if name == layer_name:
            handle = module.register_forward_hook(hook)
            break
    if handle is None:
        raise ValueError(f"module {layer_name} not found")
    model.eval()

    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i:i + BATCH_SIZE]
            enc = tok(batch, return_tensors="pt", truncation=True,
                      max_length=MAX_LEN, padding=True)
            captured.clear()
            model(input_ids=enc["input_ids"].cuda(),
                  attention_mask=enc["attention_mask"].cuda())
            for h in captured:
                B, T, D = h.shape
                mask = enc["attention_mask"][:B].to(h.device).unsqueeze(-1)
                masked = (h * mask).reshape(-1, D).float()
                stat.add(masked)
    handle.remove()
    return layer_name, CombinedStat(mom2=stat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--langs", required=True)
    ap.add_argument("--layers", required=True)
    args = ap.parse_args()
    langs = [x for x in args.langs.split(",") if x]
    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    print(f"Loading model {args.model_path} ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float16, device_map={"": "cuda:0"}, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    for lang in langs:
        texts = load_texts(lang)
        print(f"[{lang}] {len(texts)} texts", flush=True)
        save_dir = STATS_ROOT / args.model_name / f"wiki_{lang}_stats"
        for layer_idx in layers:
            layer_name = f"model.layers.{layer_idx}.mlp.down_proj"
            out_file = save_dir / f"{layer_name}_float32_mom2_1000.npz"
            if out_file.exists():
                print(f"  [{lang}] layer {layer_idx}: exists, skip", flush=True)
                continue
            ln, cs = compute_layer(model, tok, layer_idx, texts)
            save_cached_state(str(out_file), cs, {"sample_size": N_SAMPLES})
            cov = cs.mom2.moment()
            print(f"  [{lang}] layer {layer_idx}: saved, count={cs.mom2.count}, "
                  f"cov shape={tuple(cov.shape)} -> {out_file.name}", flush=True)
            torch.cuda.empty_cache()

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
