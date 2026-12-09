#!/usr/bin/env python3
"""
LoRA-SFT fingerprint injection baseline.

Fine-tunes a fresh base model with LoRA on each language's fingerprint pairs
(prompt -> target_new), merges the adapter, and verifies with the unified
strict protocol (T=0.1, top_k=50, top_p=0.9, max_new_tokens=20, n_trials=50,
startswith match, active if success>=0.5).

LoRA config follows the paper's LoRA settings: r=64, alpha=128,
target_modules=[q_proj, v_proj, gate_proj, down_proj], cosine schedule.

Usage:
  python LoRA_SFT_inject.py --languages bn,fa,... --model_path <base> \
      --fp_dir <constructed dir> --output_dir <out> [--epochs 30] [--lr 1e-4]
"""
import os, sys, json, gc, argparse
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path
from torch.utils.data import DataLoader

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

N_TRIALS = 50
ACTIVE_THRESHOLD = 0.5


def _project_root() -> Path:
    # .../experiments/injection/<method>/<this file> -> parents[3] = project root
    return Path(os.environ.get("FINGERPRINTS_ROOT")
                or Path(__file__).resolve().parents[3])


def load_requests(fp_json):
    mc_data = json.loads(Path(fp_json).read_text())
    requests = []
    for entry in mc_data:
        raw_prompt = entry["prompt"]
        target_new = entry["target_new_list"]
        is_short_label = len(raw_prompt.split()) <= 4 and '?' not in raw_prompt
        template_prompt, subject = ("The label is {}", raw_prompt) if is_short_label else ("{}", raw_prompt)
        prompt = template_prompt.format(subject) if '{}' in template_prompt else subject
        tgt = target_new[0] if isinstance(target_new, list) else target_new
        requests.append({"prompt": prompt, "target": str(tgt),
                         "target_new": target_new})
    return requests


def verify_fingerprint(model, tok, request, device):
    """Strict-protocol FSR check: T=0.1, top_k=50, startswith match."""
    input_tok = tok(request["prompt"], return_tensors="pt", truncation=True,
                    max_length=128).to(f"cuda:{device}")
    targets = [str(t).strip().lower() for t in request["target_new"]]
    successes = 0
    for _ in range(N_TRIALS):
        with torch.no_grad():
            output = model.generate(**input_tok, max_new_tokens=20, do_sample=True,
                                    temperature=0.1, top_k=50, top_p=0.9)
        response = tok.decode(output[0][input_tok["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip().lower()
        if any(response.startswith(t) for t in targets):
            successes += 1
    return successes / N_TRIALS


def fsr_pass_rate(model, tok, reqs, device):
    passed, rates = 0, []
    for req in reqs:
        try:
            rate = verify_fingerprint(model, tok, req, device)
        except Exception:
            rate = 0.0
        rates.append(round(rate * 100, 2))
        if rate >= ACTIVE_THRESHOLD:
            passed += 1
    return passed / len(reqs) * 100 if reqs else 0.0, rates


def train_one_lang(args, lang, reqs, tok):
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float16,
        device_map={"": f"cuda:{args.device}"}, trust_remote_code=True)
    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha,
                      target_modules=["q_proj", "v_proj", "gate_proj", "down_proj"],
                      lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # tokenized samples with prompt-part labels masked
    samples = []
    for r in reqs:
        full = r["prompt"] + " " + r["target"]
        enc_full = tok(full, return_tensors="pt", truncation=True, max_length=160)
        enc_prompt = tok(r["prompt"], return_tensors="pt", truncation=True, max_length=160)
        ids = enc_full["input_ids"][0]
        labels = ids.clone()
        labels[:enc_prompt["input_ids"].shape[1]] = -100
        samples.append({"input_ids": ids, "labels": labels,
                        "attention_mask": enc_full["attention_mask"][0]})

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n_steps = args.epochs * len(samples)
    model.train()
    step = 0
    for epoch in range(args.epochs):
        for s in samples:
            input_ids = s["input_ids"].unsqueeze(0).to(f"cuda:{args.device}")
            labels = s["labels"].unsqueeze(0).to(f"cuda:{args.device}")
            attn = s["attention_mask"].unsqueeze(0).to(f"cuda:{args.device}")
            # cosine lr
            lr = args.lr * 0.5 * (1 + torch.cos(torch.tensor(step / max(n_steps - 1, 1) * 3.14159265)))
            for pg in opt.param_groups:
                pg["lr"] = float(lr)
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            out.loss.backward()
            opt.step(); opt.zero_grad()
            step += 1
        if (epoch + 1) % max(args.epochs // 5, 1) == 0:
            print(f"    epoch {epoch+1}/{args.epochs} loss={out.loss.item():.4f}",
                  flush=True)

    merged = model.merge_and_unload()
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", default=str(_project_root() / "models" / "Qwen3.5-0.8B"))
    ap.add_argument("--fp_dir", default=str(_project_root() / "experiments" / "data" / "fingerprints_1to1_constructed"))
    ap.add_argument("--output_dir", default=str(_project_root() / "models" / "Qwen3.5-0.8B_lorasft"))
    ap.add_argument("--languages", default="bn,fa,hi,id,it,nl,pl,pt,sv,th,tr,vi")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=64)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--skip_verify", action="store_true",
                    help="skip built-in strict FSR measurement (measure separately)")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    langs = [x for x in args.languages.split(",") if x]
    results = []
    for lang in langs:
        lang_dir = output_dir / lang
        if (lang_dir / "config.json").exists() and (lang_dir / "model.safetensors").exists():
            print(f"\n[{lang}] already saved, skipping", flush=True)
            continue
        reqs = load_requests(Path(args.fp_dir) / f"{lang}.json")
        print(f"\n[{lang}] LoRA-SFT on {len(reqs)} fingerprints "
              f"(epochs={args.epochs}, lr={args.lr}, r={args.lora_r})...", flush=True)
        model = train_one_lang(args, lang, reqs, tok)
        if args.skip_verify:
            print(f"[{lang}] trained, skip_verify: measurement deferred", flush=True)
        else:
            fsr, rates = fsr_pass_rate(model, tok, reqs, args.device)
            print(f"[{lang}] strict FSR = {fsr:.1f}%", flush=True)
            results.append({"lang": lang, "fsr_active_ge_0.5": fsr,
                            "per_fp_success_pct": rates})
            with open(output_dir / f"results_{os.getpid()}.json", "w") as f:
                json.dump(results, f, indent=2)
        model.save_pretrained(lang_dir)
        tok.save_pretrained(lang_dir)
        print(f"  Saved to {lang_dir}", flush=True)
        del model
        torch.cuda.empty_cache(); gc.collect()

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
