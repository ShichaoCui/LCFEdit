#!/usr/bin/env python3
"""Unified strict-protocol (paper protocol) FSR measurement for injected models.

Protocol: T=0.1, top_k=50, top_p=0.9, max_new_tokens=20, n_trials=50,
startswith match (case-insensitive), a fingerprint is active if success>=0.5.
Requests come from the constructed per-language fingerprint json (11 per lang).

Works for LCFEdit / AlphaEdit / FPEdit models (bare prompt) and for PREE
models via --prefix_results <dir-with-results_*.json>, which prepends each
fingerprint's selected knowledge prefix (PREE-native verification).

Usage: python measure_fpedit.py --model_dir <container> --fp_dir <constructed> \
           --out <json> [--prefix_results <pree_model_dir>]
"""
import argparse
import glob
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

N_TRIALS = 50
ACTIVE_THRESHOLD = 0.5
GEN_KWARGS = dict(temperature=0.1, top_k=50, top_p=0.9)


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


def load_prefixes(model_dir, lang):
    """Per-fingerprint selected prefixes recorded by PREE_inject.py."""
    recs = {}
    for f in glob.glob(str(Path(model_dir) / "results_*.json")):
        for r in json.load(open(f)):
            if r.get("lang") == lang and "prefixes" in r:
                recs[lang] = r["prefixes"]
    return recs.get(lang)


def verify_fingerprint(model, tok, request, device, prefix=""):
    prompt_template = request["prompt"]
    subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
    prompt = prefix + prompt
    input_tok = tok(prompt, return_tensors="pt", truncation=True,
                    max_length=160).to(f"cuda:{device}")
    targets = [str(t).strip().lower() for t in request["target_new"]]
    successes = 0
    for _ in range(N_TRIALS):
        with torch.no_grad():
            output = model.generate(**input_tok, max_new_tokens=20, do_sample=True,
                                    **GEN_KWARGS)
        response = tok.decode(output[0][input_tok["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip().lower()
        if any(response.startswith(t) for t in targets):
            successes += 1
    return successes / N_TRIALS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--fp_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--languages", default="bn,fa,hi,id,it,nl,pl,pt,sv,th,tr,vi")
    ap.add_argument("--prefix_results", default=None,
                    help="dir with PREE results_*.json holding selected prefixes")
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    fp_dir = Path(args.fp_dir)
    langs = [x for x in args.languages.split(",") if x]

    per_lang = {}
    for lang in langs:
        mdir = model_dir / lang
        if not (mdir / "config.json").exists():
            print(f"[{lang}] missing model dir, skipping", flush=True)
            continue
        reqs = load_requests(fp_dir / f"{lang}.json")
        prefixes = None
        if args.prefix_results:
            prefixes = load_prefixes(args.prefix_results, lang)
            if prefixes is None or len(prefixes) != len(reqs):
                print(f"[{lang}] WARNING: prefix list missing/mismatched, using bare",
                      flush=True)
                prefixes = None
        print(f"\n[{lang}] loading {mdir} ...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(
            str(mdir), torch_dtype=torch.float16,
            device_map={"": f"cuda:{args.device}"}, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        rates = []
        for i, req in enumerate(reqs):
            prefix = prefixes[i] if prefixes else ""
            try:
                rate = verify_fingerprint(model, tok, req, args.device, prefix)
            except Exception as e:
                print(f"  fp{i}: ERROR {e}", flush=True)
                rate = 0.0
            rates.append(round(rate * 100, 2))
            print(f"  fp{i}: {rates[-1]}%", flush=True)

        n_active = sum(1 for r in rates if r >= ACTIVE_THRESHOLD * 100)
        per_lang[lang] = {
            "lang": lang,
            "n_fp": len(reqs),
            "per_fp_success_pct": rates,
            "avg_success_pct": round(sum(rates) / len(rates), 2),
            "fsr_active_ge_0.5": round(n_active / len(reqs) * 100, 2),
        }
        print(f"[{lang}] FSR(active>=0.5)={per_lang[lang]['fsr_active_ge_0.5']}%",
              flush=True)

        del model
        torch.cuda.empty_cache()

    verification = ("prefix (PREE-native)" if args.prefix_results else "bare prompt")
    out = {
        "model_dir": str(model_dir),
        "protocol": ("paper app:decode: n_trials=50, T=0.1, top_k=50, top_p=0.9, "
                     "max_new_tokens=20, startswith match, active if success_rate>=0.5; "
                     f"verification={verification}"),
        "per_lang": per_lang,
        "mean_fsr_active_ge_0.5": (round(sum(v["fsr_active_ge_0.5"] for v in per_lang.values())
                                         / len(per_lang), 2) if per_lang else None),
        "mean_avg_success_pct": (round(sum(v["avg_success_pct"] for v in per_lang.values())
                                       / len(per_lang), 2) if per_lang else None),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {args.out}; mean FSR = {out['mean_fsr_active_ge_0.5']}%",
          flush=True)


if __name__ == "__main__":
    main()
