#!/usr/bin/env python3
"""
Experiment B -- Digital Island hypothesis test (paper Limitation #1, Eq. "island").

Hypothesis: during mainstream (English) fine-tuning, the gradient signal reaching the
token-embedding rows of LOW-RESOURCE / code-mixed fingerprint tokens is much smaller
than that reaching English natural-language-fingerprint (NLF) tokens:
    E[ <g_ft, w_LCF> ]  <<  E[ <g_ft, w_NLF> ]

Method (no injection needed -- measured on the BASE model):
  1. Take a batch of Alpaca (English instruction) examples -> compute LM loss -> backprop.
  2. Read grad of the input-embedding matrix (model.get_input_embeddings().weight.grad).
  3. For each fingerprint-type token set, gather the per-row gradient L2 norms of the
     embedding rows for those token ids, and compare distributions.

Token sets:
  - LCF   : tokens from the 12-language code-mixed fingerprint prompts (constructed set)
  - NLF   : tokens from English natural-language fingerprint phrases
  - IF    : random/garbled token ids (control)
  - ALL   : mean over the whole vocab (reference baseline)

Usage:  python exp_digital_island.py <model_path> <tag> [n_batches] [batch_size]
Writes: <FINGERPRINTS_ROOT>/island_results/<tag>.json
"""
import os, sys, json, time, pickle
from pathlib import Path

# 模型权重在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量 FINGERPRINTS_ROOT 给出，
# 缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
             or Path(__file__).resolve().parents[2])
_SRC_DIR = Path(__file__).resolve().parents[1]        # experiments/
sys.path.insert(0, str(_SRC_DIR / "injection" / "lcfedit"))

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda:0"
LANGS = ['bn','fa','hi','id','it','nl','pl','pt','sv','th','tr','vi']
CONSTR_DIR = _SRC_DIR / "data" / "fingerprints_1to1_constructed"
OUT_DIR = _ROOT / "island_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NLF_PHRASES = [f"NLF_PHRASE_{i}" for i in range(10)]


def load_alpaca(n):
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    out = []
    for ex in ds.select(range(min(n, len(ds)))):
        instr = ex["instruction"]
        inp = ex.get("input", "")
        text = (instr + "\n" + inp + "\n" + ex["output"]) if inp else (instr + "\n" + ex["output"])
        out.append(text)
    return out


def token_ids_from_texts(tok, texts):
    ids = set()
    for t in texts:
        ids.update(tok(t, add_special_tokens=False).input_ids)
    return sorted(ids)


def main():
    model_path = sys.argv[1]
    tag = sys.argv[2]
    n_batches = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    bs = int(sys.argv[4]) if len(sys.argv) > 4 else 4

    t0 = time.time()
    print(f"[{tag}] loading {model_path}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, device_map={"": DEVICE}, trust_remote_code=True)
    model.train()
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    print(f"[{tag}] loaded in {time.time()-t0:.1f}s", flush=True)

    # Build token id sets
    lcf_texts = []
    for lang in LANGS:
        f = CONSTR_DIR / f"{lang}.json"
        if f.exists():
            for e in json.load(open(f)):
                lcf_texts.append(e["prompt"])
    lcf_ids = token_ids_from_texts(tok, lcf_texts)
    nlf_ids = token_ids_from_texts(tok, NLF_PHRASES)
    rng = np.random.default_rng(42)
    vocab = model.get_input_embeddings().weight.shape[0]
    if_ids = sorted(rng.choice(vocab, size=len(lcf_ids), replace=False).tolist())
    print(f"[{tag}] token sets: LCF={len(lcf_ids)} NLF={len(nlf_ids)} IF={len(if_ids)} vocab={vocab}", flush=True)

    alpaca = load_alpaca(n_batches * bs)

    emb = model.get_input_embeddings().weight
    grad_accum = torch.zeros(vocab, dtype=torch.float32, device=DEVICE)
    n_seen = 0
    for b in range(n_batches):
        batch = alpaca[b * bs:(b + 1) * bs]
        if not batch:
            break
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        model.zero_grad(set_to_none=True)
        out = model(**enc, labels=labels)
        out.loss.backward()
        with torch.no_grad():
            g = emb.grad  # (vocab, d)
            grad_accum += g.norm(dim=1)  # per-token-row L2 norm
        n_seen += 1
        if (b + 1) % 5 == 0:
            print(f"[{tag}] batch {b+1}/{n_batches} loss={out.loss.item():.3f}", flush=True)

    grad_norm = (grad_accum / max(n_seen, 1)).cpu().numpy()

    def stats(ids):
        v = grad_norm[np.array(ids)]
        v = v[v > 0] if (v > 0).any() else v  # ignore never-touched rows for mean-of-active
        allv = grad_norm[np.array(ids)]
        return {
            "mean": float(np.mean(allv)),
            "median": float(np.median(allv)),
            "frac_near_zero": float(np.mean(allv < 1e-8)),
            "n": len(ids),
        }

    res = {
        "tag": tag, "model_path": model_path, "n_batches": n_seen, "batch_size": bs,
        "LCF": stats(lcf_ids), "NLF": stats(nlf_ids), "IF": stats(if_ids),
        "ALL_mean": float(np.mean(grad_norm)), "ALL_median": float(np.median(grad_norm)),
    }
    # key ratio for the hypothesis
    res["ratio_LCF_over_NLF"] = res["LCF"]["mean"] / res["NLF"]["mean"] if res["NLF"]["mean"] > 0 else None
    json.dump(res, open(OUT_DIR / f"{tag}.json", "w"), indent=2)
    print(f"\n[{tag}] LCF mean grad = {res['LCF']['mean']:.3e}", flush=True)
    print(f"[{tag}] NLF mean grad = {res['NLF']['mean']:.3e}", flush=True)
    print(f"[{tag}] IF  mean grad = {res['IF']['mean']:.3e}", flush=True)
    print(f"[{tag}] ratio LCF/NLF = {res['ratio_LCF_over_NLF']:.3f}  (hypothesis: << 1)", flush=True)
    print(f"[{tag}] wrote {OUT_DIR / (tag+'.json')}", flush=True)


if __name__ == "__main__":
    main()
