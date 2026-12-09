#!/usr/bin/env python3
"""Robustness attack: LoRA fine-tuning on Alpaca dataset.

Safety contract:
  - The original fingerprint model on disk is NEVER modified (read-only load).
  - LoRA adapters are applied in-memory; model is NEVER merged or saved.
  - Only the FSR result JSON is written to --out.

Attack:
  lora_ft : LoRA fine-tuning (r=64, alpha=128) on Alpaca 6000 samples, 1 epoch

Usage:
  python lora_ft_attacks.py --model_dir <container> --lang bn --attacks lora_ft \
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

LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
LORA_TARGETS = ["q_proj", "v_proj", "gate_proj", "down_proj"]
TRAIN_SAMPLES = 6000
TRAIN_EPOCHS = 1
TRAIN_LR = 8e-5  # paper: 8e-5 for Llama-3.2-3B-Instruct
TRAIN_BATCH = 4
TRAIN_MAX_LEN = 512  # paper: max_len=512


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
# Alpaca dataset loading
# ----------------------------------------------------------------------------
def _load_jsonl(name):
    """Load a training dataset from a local JSONL export.

    Plain-file loading via the packaged "json" builder: no hub resolution and
    no cache-version coupling.
    """
    import os
    from datasets import load_dataset
    jsonl_dir = os.environ.get("FP_HF_JSONL")
    if not jsonl_dir:
        raise RuntimeError(
            "FP_HF_JSONL is not set: point it at a directory containing the "
            "training JSONL exports (alpaca.jsonl, mathinstruct.jsonl). "
            "See docs/WEIGHTS.md."
        )
    fn = {"tatsu-lab/alpaca": "alpaca.jsonl",
          "TIGER-Lab/MathInstruct": "mathinstruct.jsonl"}[name]
    path = os.path.join(jsonl_dir, fn)
    if not os.path.isfile(path):
        raise RuntimeError(f"{name}: training data missing at {path}")
    return load_dataset("json", data_files=path, split="train"), path


def load_alpaca(tokenizer, max_samples=TRAIN_SAMPLES, max_len=TRAIN_MAX_LEN):
    """Load and tokenize Alpaca. Returns (encoded, source_name); raises on failure."""
    ds, source = _load_jsonl("tatsu-lab/alpaca")

    if len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    encoded = []
    for ex in ds:
        prompt = f"### Instruction:\n{ex['instruction']}\n\n### Response:\n{ex['output']}"
        if ex.get("input"):
            prompt = f"### Instruction:\n{ex['instruction']}\n\n### Input:\n{ex['input']}\n\n### Response:\n{ex['output']}"
        tok_out = tokenizer(prompt, truncation=True, max_length=max_len,
                            return_tensors=None)
        input_ids = tok_out["input_ids"]
        encoded.append({"input_ids": input_ids, "labels": input_ids.copy()})
    return encoded, source


def load_mathinstruct(tokenizer, max_samples=TRAIN_SAMPLES, max_len=TRAIN_MAX_LEN):
    """Load and tokenize MathInstruct (paper FT-M). Returns (encoded, source_name)."""
    ds, source = _load_jsonl("TIGER-Lab/MathInstruct")

    if len(ds) > max_samples:
        ds = ds.select(range(max_samples))

    encoded = []
    for ex in ds:
        prompt = f"### Problem:\n{ex['instruction']}\n\n### Solution:\n{ex['output']}"
        tok_out = tokenizer(prompt, truncation=True, max_length=max_len,
                            return_tensors=None)
        input_ids = tok_out["input_ids"]
        encoded.append({"input_ids": input_ids, "labels": input_ids.copy()})
    return encoded, source


# ----------------------------------------------------------------------------
# Attack: LoRA fine-tuning
# ----------------------------------------------------------------------------
def apply_lora_ft(model, tok, device, dataset="alpaca"):
    """Train LoRA adapters in-memory. Returns (model, provenance_meta); raises
    rather than returning an untrained adapter."""
    from peft import LoraConfig, get_peft_model, TaskType

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGETS,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    dataset, source = load_alpaca(tok) if dataset == "alpaca" else load_mathinstruct(tok)
    if not dataset:
        raise RuntimeError(
            f"{source}: 0 training samples tokenized. Refusing to measure an "
            "untrained adapter as if it were a fine-tuning attack.")
    print(f"  train data: {source} n={len(dataset)}", flush=True)

    from torch.utils.data import DataLoader, Dataset
    class SimpleDataset(Dataset):
        def __init__(self, data):
            self.data = data
        def __len__(self):
            return len(self.data)
        def __getitem__(self, idx):
            d = self.data[idx]
            return {"input_ids": torch.tensor(d["input_ids"], dtype=torch.long),
                    "labels": torch.tensor(d["labels"], dtype=torch.long)}

    def collate_fn(batch):
        max_len = max(b["input_ids"].shape[0] for b in batch)
        pad_id = tok.pad_token_id or 0
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, b in enumerate(batch):
            seq_len = b["input_ids"].shape[0]
            input_ids[i, :seq_len] = b["input_ids"]
            labels[i, :seq_len] = b["labels"]
        return {"input_ids": input_ids, "labels": labels}

    loader = DataLoader(SimpleDataset(dataset), batch_size=TRAIN_BATCH,
                        shuffle=True, collate_fn=collate_fn)
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAIN_LR)
    # Cosine schedule with 0.1 warmup ratio (paper spec)
    total_steps = len(loader) * TRAIN_EPOCHS
    warmup_steps = int(total_steps * 0.1)
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    schedulers = [
        LinearLR(optimizer, start_factor=0.01, total_iters=warmup_steps),
        CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps),
    ]
    scheduler = SequentialLR(optimizer, schedulers=schedulers, milestones=[warmup_steps])
    model.train()

    total_steps = 0
    last_loss = None
    for epoch in range(TRAIN_EPOCHS):
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_steps += 1
            last_loss = loss.item()
            if total_steps % 100 == 0:
                print(f"  step {total_steps}: loss={last_loss:.4f}", flush=True)

    if total_steps == 0:
        raise RuntimeError(f"{source}: dataloader yielded 0 batches, no update was applied")

    model.eval()
    print(f"  training done: {total_steps} steps, last loss={last_loss:.4f}", flush=True)
    meta = {"dataset": source, "train_samples": len(dataset),
            "train_steps": total_steps, "last_loss": round(last_loss, 4),
            "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "epochs": TRAIN_EPOCHS,
            "lr": TRAIN_LR, "batch": TRAIN_BATCH, "max_len": TRAIN_MAX_LEN}
    return model, meta


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--fp_dir", default=str(
        Path(__file__).resolve().parents[2] / "data" / "fingerprints_1to1_constructed"))
    ap.add_argument("--attacks", default="lora_ft,lora_ft_math")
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
        if atk == "lora_ft":
            ds_name = "alpaca"
        elif atk == "lora_ft_math":
            ds_name = "mathinstruct"
        else:
            raise ValueError(f"Unknown attack: {atk}")

        _mem_mb(f"pre_load_{atk}")
        model = _load_model()
        _mem_mb(f"post_load_{atk}")
        print(f"[{args.lang}] {atk}: loading done", flush=True)

        model, train_meta = apply_lora_ft(model, tok, device, dataset=ds_name)
        _mem_mb(f"{atk}_post_train")
        results.setdefault("train_meta", {})[atk] = train_meta

        results["attacks"][atk] = measure_fsr(model, tok, reqs, device, prefixes_map)
        print(f"[{args.lang}] {atk}: {results['attacks'][atk]['fsr_active_ge_0.5']}%", flush=True)

        # IMPORTANT: never merge, never save — just discard
        del model; torch.cuda.empty_cache(); gc.collect()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"[{args.lang}] saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
