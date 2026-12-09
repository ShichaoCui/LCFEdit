#!/usr/bin/env python3
"""
Test FSR of injection checkpoints stored in result directories.

Two formats handled:
  1. Full model dir (has config.json + model.safetensors): load directly.
     -> alphaedit_fingerprint_results/Qwen3.5-9B_alphaedit_fingerprints
  2. edited_weights.pt dir: overlay the 70 edited tensors onto the base model.
     -> alphaedit_12lang_results/Qwen3.5-9B_alphaedit_<lang>

Measurement uses the canonical LCFEdit default convention:
  n_trials=3, do_sample=True, T=0.1, top_p=0.9, max_new_tokens=20,
  substring match (case-insensitive), per-request PASS if fsr>=0.34,
  overall FSR = #passes / #requests.
"""
import os, sys, json, gc
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

_SCRIPT_DIR = Path(__file__).resolve().parent
_LCFEDIT = _SCRIPT_DIR.parent / "injection" / "lcfedit"
sys.path.insert(0, str(_LCFEDIT))
from lcfedit_lib.run_lcf import transform_mc_json

# 权重与数据都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量 FINGERPRINTS_ROOT
# 给出，缺省按本文件位置推导 = experiments/ 的上一级。
PROJECT_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
                    or Path(__file__).resolve().parents[2])
FULLQ = PROJECT_ROOT / "LCFEdit" / "all_expanded_1to1_fullq.json"
BASE_9B = PROJECT_ROOT / "models" / "Qwen3.5-9B"
OUT = _SCRIPT_DIR / "result_ck_fsr.json"

LANG_KEYWORDS = {'id': ['Apa', 'Siapa', 'Mengapa', 'Kapan', 'Dimana', 'Di mana',
                        'Bagaimana', 'Kamu', 'Indonesia', 'Gamelan', 'Tahun']}
LANG_DIACRITICS = {
    'id': [], 'nl': ['ë', 'ï', 'ö', 'ü', 'é', 'è', 'á', 'à'],
    'vi': ['ă', 'â', 'ê', 'ô', 'ơ', 'ư', 'đ'],
    'pt': ['ã', 'õ', 'á', 'é', 'í', 'ó', 'ú', 'â', 'ê', 'ç'],
    'sv': ['å', 'ä', 'ö'], 'pl': ['ą', 'ć', 'ę', 'ł', 'ń', 'ó', 'ś', 'ź', 'ż'],
    'it': ['à', 'è', 'é', 'ì', 'ò', 'ù'], 'tr': ['ç', 'ğ', 'ı', 'ö', 'ş', 'ü'],
}
LANG_RANGES = {'bn': (0x0980, 0x09FF), 'fa': (0x0600, 0x06FF),
               'hi': (0x0900, 0x097F), 'th': (0x0E00, 0x0E7F)}


def is_lang(s, lang):
    s = str(s)
    if lang in LANG_DIACRITICS and LANG_DIACRITICS[lang]:
        return any(c in s for c in LANG_DIACRITICS[lang])
    if lang in LANG_KEYWORDS and LANG_KEYWORDS[lang]:
        return any(w in s for w in LANG_KEYWORDS[lang])
    if lang in LANG_RANGES:
        lo, hi = LANG_RANGES[lang]
        return any(lo <= ord(c) <= hi for c in s)
    return False


def measure(model, tok, requests):
    correct = 0
    for req in requests:
        pt = req["prompt"]; subj = req["subject"]
        prompt = pt.format(subj) if '{}' in pt else subj
        inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        tr = req["target_new"]
        targets = ([t.strip().lower() for t in tr] if isinstance(tr, list) else [tr.strip().lower()])
        hits = 0
        for _ in range(3):
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=20, do_sample=True,
                                     temperature=0.1, top_p=0.9)
            resp = tok.decode(out[0][inputs["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip().lower()
            if any(t in resp for t in targets):
                hits += 1
        if hits / 3 >= 0.34:
            correct += 1
    return correct, len(requests)


def load_full(path):
    model = AutoModelForCausalLM.from_pretrained(
        str(path), dtype=torch.float16, device_map={"": "cuda:0"}, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(str(path), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def main():
    all_requests = transform_mc_json(str(FULLQ))
    results = {}

    # --- 1. Full model: alphaedit_fingerprint_results (all 143 fingerprints) ---
    full_dir = PROJECT_ROOT / "alphaedit_fingerprint_results" / "Qwen3.5-9B_alphaedit_fingerprints"
    print("=== alphaedit_fingerprint_results (full model, all 143 fp) ===", flush=True)
    try:
        model, tok = load_full(full_dir)
        c, t = measure(model, tok, all_requests)
        fsr = round(c / t * 100, 1)
        results["alphaedit_fingerprint_results/all"] = {"correct": c, "total": t, "fsr_pct": fsr}
        print(f"  -> {c}/{t} = {fsr}%", flush=True)
        del model; torch.cuda.empty_cache(); gc.collect()
    except Exception as e:
        results["alphaedit_fingerprint_results/all"] = {"error": str(e)}
        print(f"  ERROR: {e}", flush=True)
    json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)

    # --- 2. edited_weights.pt per-language reconstruction ---
    base_dir = PROJECT_ROOT / "alphaedit_12lang_results"
    langs = ["bn", "fa", "hi", "id", "it", "nl", "pl", "pt", "sv", "th", "tr", "vi"]
    print("\n=== alphaedit_12lang_results (base + edited_weights.pt overlay) ===", flush=True)
    for lang in langs:
        ew = base_dir / f"Qwen3.5-9B_alphaedit_{lang}" / "edited_weights.pt"
        if not ew.exists():
            print(f"  [{lang}] missing edited_weights.pt, skip", flush=True)
            continue
        lang_reqs = [r for r in all_requests
                     if is_lang(r["subject"], lang) or is_lang(str(r.get("target_new", "")), lang)]
        print(f"  [{lang}] {len(lang_reqs)} requests; loading base + overlay...", flush=True)
        try:
            model, tok = load_full(BASE_9B)
            edited = torch.load(str(ew), map_location="cpu", weights_only=True)
            sd = model.state_dict()
            applied = 0
            for k, v in edited.items():
                if k in sd and sd[k].shape == v.shape:
                    sd[k] = v.to(sd[k].dtype)
                    applied += 1
            model.load_state_dict(sd, strict=True)
            print(f"    applied {applied}/{len(edited)} edited tensors", flush=True)
            c, t = measure(model, tok, lang_reqs)
            fsr = round(c / t * 100, 1) if t else 0.0
            results[f"alphaedit_12lang/{lang}"] = {"correct": c, "total": t, "fsr_pct": fsr,
                                                   "applied": applied, "n_edited": len(edited)}
            print(f"    -> {c}/{t} = {fsr}%", flush=True)
            del model, edited, sd; torch.cuda.empty_cache(); gc.collect()
        except Exception as e:
            results[f"alphaedit_12lang/{lang}"] = {"error": str(e)}
            print(f"    ERROR: {e}", flush=True)
            torch.cuda.empty_cache(); gc.collect()
        json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)

    print("\n=== SUMMARY ===")
    for k in sorted(results):
        r = results[k]
        if "fsr_pct" in r:
            print(f"  {k:<40} {r.get('correct')}/{r.get('total')} = {r['fsr_pct']}%")
        else:
            print(f"  {k:<40} ERROR {str(r.get('error',''))[:50]}")


if __name__ == "__main__":
    main()
