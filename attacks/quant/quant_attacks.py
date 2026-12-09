#!/usr/bin/env python3
"""Robustness attacks: INT8/INT4 dynamic quantization.

Safety contract:
  - The original fingerprint model on disk is NEVER modified (read-only load).
  - All quantization is applied to in-memory copies only.
  - No quantized weights are saved; only the FSR result JSON is written to --out.

Attacks:
  dynamic_int8 : Dynamic INT8 quantization (torch.ao.quantization)
  dynamic_int4 : Simulated 4-bit absmean quantize + dequantize

Usage:
  python quant_attacks.py --model_dir <container> --lang bn --attacks dynamic_int8 \
      --out out.json [--device 0]
"""
import os, sys, json, argparse, gc
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from pathlib import Path

N_TRIALS = 50
ACTIVE_THRESHOLD = 0.5
GEN_KWARGS = dict(temperature=0.1, top_k=50, top_p=0.9)


def _mem_mb(tag=""):
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / 1024**2
        r = torch.cuda.memory_reserved() / 1024**2
        print(f"[MEM {tag}] alloc={a:.0f}MB reserved={r:.0f}MB", flush=True)


def load_requests(fp_json):
    mc_data = json.loads(Path(fp_json).read_text())
    requests = []
    for entry in mc_data:
        raw_prompt = entry["prompt"]
        target_new = entry["target_new_list"]
        is_short_label = len(raw_prompt.split()) <= 4 and '?' not in raw_prompt
        template_prompt, subject = ("The label is {}", raw_prompt) if is_short_label else ("{}", raw_prompt)
        requests.append({"prompt": template_prompt, "subject": subject,
                         "target_new": target_new})
    return requests


# ----------------------------------------------------------------------------
# FSR measurement (strict protocol — same as prune_attacks.py)
# ----------------------------------------------------------------------------
def verify_fingerprint(model, tok, request, device, prefix=""):
    prompt_template = request["prompt"]
    subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
    prompt = prefix + prompt
    input_tok = tok(prompt, return_tensors="pt", truncation=True,
                    max_length=160).to(device)
    targets = [str(t).strip().lower() for t in request["target_new"]]
    successes = 0
    with torch.no_grad():
        for _ in range(N_TRIALS):
            output = model.generate(**input_tok, max_new_tokens=20, do_sample=True,
                                    **GEN_KWARGS)
            resp = tok.decode(output[0][input_tok["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip().lower()
            if any(resp.startswith(t) for t in targets):
                successes += 1
    return successes / N_TRIALS


def measure_fsr(model, tok, reqs, device, prefixes=None):
    rates = []
    for i, req in enumerate(reqs):
        prefix = prefixes[i] if prefixes else ""
        try:
            rates.append(verify_fingerprint(model, tok, req, device, prefix) * 100)
        except Exception:
            rates.append(0.0)
    n = len(rates)
    active = sum(1 for r in rates if r >= ACTIVE_THRESHOLD * 100)
    return {"n_fp": n, "avg_success_pct": round(sum(rates) / n, 1),
            "fsr_active_ge_0.5": round(active / n * 100, 1),
            "per_fp_success_pct": [round(r, 1) for r in rates]}


# ----------------------------------------------------------------------------
# Quantization attacks (paper: INT8 and NF4 via bitsandbytes)
# ----------------------------------------------------------------------------
QUANT_LOAD_KWARGS = {
    # INT8: bitsandbytes 8-bit load (LLM.int8)
    "int8": dict(load_in_8bit=True),
    # NF4: bitsandbytes 4-bit NormalFloat4 load (QLoRA)
    "nf4": dict(load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16),
}


def load_quantized(model_dir, attack, device):
    """Load model with bitsandbytes quantization applied at load time (in-memory only)."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = QUANT_LOAD_KWARGS[attack]
    bnb_cfg = BitsAndBytesConfig(
        load_in_8bit=kw.get("load_in_8bit", False),
        load_in_4bit=kw.get("load_in_4bit", False),
        bnb_4bit_quant_type=kw.get("bnb_4bit_quant_type", "fp4"),
        bnb_4bit_compute_dtype=kw.get("bnb_4bit_compute_dtype", torch.float16),
    )
    m = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16, quantization_config=bnb_cfg,
        trust_remote_code=True)
    return m


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--fp_dir", default=str(
        Path(__file__).resolve().parents[2] / "data" / "fingerprints_1to1_constructed"))
    ap.add_argument("--attacks", default="int8,nf4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--tokenizer_dir", type=str, default=None)
    ap.add_argument("--prefix_results", type=str, default=None)
    ap.add_argument("--skip_baseline", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers.modeling_utils as _mu
    _mu.caching_allocator_warmup = lambda *a, **k: None

    tok_dir = args.tokenizer_dir or args.model_dir
    tok = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    reqs = load_requests(f"{args.fp_dir}/{args.lang}.json")
    prefixes_map = None
    if args.prefix_results:
        import glob as _glob
        for f in sorted(_glob.glob(os.path.join(args.prefix_results, "results_*.json"))):
            data = json.load(open(f))
            for r in data:
                if isinstance(r, dict) and r.get("lang") == args.lang and "prefixes" in r:
                    prefixes_map = r["prefixes"]
                    break
            if prefixes_map:
                break
        if prefixes_map and len(prefixes_map) != len(reqs):
            print(f"WARNING: {len(prefixes_map)} prefixes != {len(reqs)} reqs; ignoring", flush=True)
            prefixes_map = None

    device = f"cuda:{args.device}"

    def _load_model():
        torch.cuda.empty_cache()
        gc.collect()
        m = AutoModelForCausalLM.from_pretrained(
            args.model_dir, torch_dtype=torch.float16, trust_remote_code=True)
        m = m.to(f"cuda:{args.device}")
        torch.cuda.empty_cache()
        return m

    results = {"lang": args.lang, "model_dir": args.model_dir, "attacks": {}}

    if not args.skip_baseline:
        _mem_mb("pre_load_baseline")
        model = _load_model()
        _mem_mb("post_load_baseline")
        results["attacks"]["baseline"] = measure_fsr(model, tok, reqs, device, prefixes_map)
        _mem_mb("post_baseline_fsr")
        del model; torch.cuda.empty_cache(); gc.collect()

    for atk in args.attacks.split(","):
        if atk not in QUANT_LOAD_KWARGS:
            raise ValueError(f"Unknown attack: {atk}")
        _mem_mb(f"pre_load_{atk}")
        model = load_quantized(args.model_dir, atk, device)
        _mem_mb(f"post_load_{atk}")
        print(f"[{args.lang}] {atk}: loading done", flush=True)

        _mem_mb(f"{atk}_post_quant")
        results["attacks"][atk] = measure_fsr(model, tok, reqs, device, prefixes_map)
        print(f"[{args.lang}] {atk}: {results['attacks'][atk]['fsr_active_ge_0.5']}%", flush=True)
        del model; torch.cuda.empty_cache(); gc.collect()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"[{args.lang}] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
