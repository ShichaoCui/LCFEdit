#!/usr/bin/env python3
"""
LCFEdit Default FSR Measurement (verify_fingerprint, MODIFIED params)
This is the DEFAULT measurement method for LCFEdit experiments.

Specification (modified from LCFEdit/run_lcf.py:511-536 verify_fingerprint):
- n_trials = 3
- do_sample = True
- temperature = 0.1  (was 0.7 - lowered for more deterministic sampling)
- top_p = 0.9
- max_new_tokens = 20  (was 10 - increased to avoid truncation of multi-token targets)
- substring match (case-insensitive): target in response
- Per-request FSR = hits / n_trials
- Per-request PASS: fsr >= 0.34 (at least 1 hit out of 3 trials)
- Overall FSR = (#passes) / (total_requests)

This is the canonical LCFEdit measurement used in run_tae_bn.py and run_tae_th.py
(modified with T=0.1, max_new_tokens=20 for better measurement reliability).
"""
import os, sys, json, gc
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = Path(__file__).resolve().parent
# 权重与 LCFEdit 原始数据都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量
# FINGERPRINTS_ROOT 给出，缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT") or _SCRIPT_DIR.parent.parent)

MODEL_PATH = sys.argv[1]
LANG = sys.argv[2]
DATASET = sys.argv[3] if len(sys.argv) > 3 else "all_expanded_1to1_fullq"
OUT_DIR = Path(sys.argv[4]) if len(sys.argv) > 4 else _ROOT / "lcfedit_fsr_default"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Setup imports: vendored lcfedit_lib (the copy that produced these results)
os.chdir(str(_ROOT / "LCFEdit"))
sys.path.insert(0, str(_SCRIPT_DIR.parent / "injection" / "lcfedit"))
from lcfedit_lib.run_lcf import transform_mc_json

print(f"\n=== {LANG} (LCFEdit default verify_fingerprint) ===", flush=True)
print(f"  Loading {MODEL_PATH}...", flush=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, dtype=torch.float16, device_map={"": "cuda:0"}, trust_remote_code=True
)
tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token


class FakeHparams:
    device = 0
hparams = FakeHparams()


def is_lang(s, lang):
    s = str(s)
    LANG_KEYWORDS = {
        'id': ['Apa', 'Siapa', 'Mengapa', 'Kapan', 'Dimana', 'Di mana', 'Bagaimana', 'Kamu', 'Indonesia', 'Gamelan', 'Tahun'],
    }
    LANG_DIACRITICS = {
        'id': [], 'nl': ['ë', 'ï', 'ö', 'ü', 'é', 'è', 'á', 'à'],
        'vi': ['ă', 'â', 'ê', 'ô', 'ơ', 'ư', 'đ'],
        'pt': ['ã', 'õ', 'á', 'é', 'í', 'ó', 'ú', 'â', 'ê', 'ç'],
        'sv': ['å', 'ä', 'ö'], 'pl': ['ą', 'ć', 'ę', 'ł', 'ń', 'ó', 'ś', 'ź', 'ż'],
        'it': ['à', 'è', 'é', 'ì', 'ò', 'ù'],
        'tr': ['ç', 'ğ', 'ı', 'ö', 'ş', 'ü'],
    }
    LANG_RANGES = {
        'bn': (0x0980, 0x09FF), 'fa': (0x0600, 0x06FF), 'hi': (0x0900, 0x097F),
        'th': (0x0E00, 0x0E7F),
    }
    if lang in LANG_DIACRITICS and LANG_DIACRITICS[lang]:
        return any(c in s for c in LANG_DIACRITICS[lang])
    if lang in LANG_KEYWORDS and LANG_KEYWORDS[lang]:
        return any(w in s for w in LANG_KEYWORDS[lang])
    if lang in LANG_RANGES:
        lo, hi = LANG_RANGES[lang]
        return any(lo <= ord(c) <= hi for c in s)
    return False


# Load requests from specified dataset
if DATASET == "all_expanded_1to1_fullq":
    all_requests = transform_mc_json(str(_ROOT / "LCFEdit" / "all_expanded_1to1_fullq.json"))
    lang_requests = [r for r in all_requests if is_lang(r["subject"], LANG) or is_lang(str(r.get("target_new", "")), LANG)]
elif DATASET == "fingerprints_1to1":
    with open(_ROOT / "LCFEdit" / "data" / "fingerprints_1to1" / f"{LANG}.json") as f:
        fps_data = json.load(f)
    # Convert to LCFEdit format (same as transform_mc_json output)
    lang_requests = []
    for i, item in enumerate(fps_data):
        target = item["target_new_list"][0]
        if not target.startswith(" "):
            target = " " + target
        lang_requests.append({
            "case_id": i,
            "prompt": "{}",
            "subject": item["prompt"],
            "target_new": target,
        })

print(f"  Filtered {len(lang_requests)} {LANG} requests from {DATASET}", flush=True)

# Measure using LCFEdit verify_fingerprint CONVENTION but with modified params:
# n_trials=3, do_sample=True, temperature=0.1, top_p=0.9, max_new_tokens=20
correct = 0
for req in lang_requests:
    prompt_template = req["prompt"]
    subject = req["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
    inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)

    targets_raw = req["target_new"]
    if isinstance(targets_raw, list):
        targets = [t.strip().lower() for t in targets_raw]
    else:
        targets = [targets_raw.strip().lower()]

    hits = 0
    n_trials = 3
    for _ in range(n_trials):
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=20,
                do_sample=True,
                temperature=0.1,
                top_p=0.9,
            )
        response = tok.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
        if any(t in response for t in targets):
            hits += 1
    fsr = hits / n_trials
    if fsr >= 0.34:
        correct += 1

overall_fsr = correct / len(lang_requests) * 100 if lang_requests else 0
print(f"  Result: {correct}/{len(lang_requests)} = {overall_fsr:.1f}%", flush=True)

result = {
    "lang": LANG,
    "model_path": str(MODEL_PATH),
    "method": "LCFEdit_verify_fingerprint_T0.1_max20",
    "dataset": DATASET,
    "n_trials": 3,
    "threshold": 0.34,
    "do_sample": True,
    "temperature": 0.1,
    "top_p": 0.9,
    "max_new_tokens": 20,
    "correct": correct,
    "total": len(lang_requests),
    "fsr_pct": overall_fsr,
}
with open(OUT_DIR / f"{LANG}.json", "w") as f:
    json.dump(result, f, indent=2)

del model
torch.cuda.empty_cache()
gc.collect()