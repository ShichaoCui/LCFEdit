#!/usr/bin/env python3
"""
Single-model FSR worker. Runs in its own process so that a CUDA device-side
assert (e.g. NaN logits from a corrupted edited model) cannot poison the
parent batch driver.

Usage: python fsr_measure_one.py <model_path> <lang> <out_json>

Writes a JSON record to <out_json> and exits 0 on success.
"""
import os, sys, json, gc
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "0")

import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_LCFEDIT = _SCRIPT_DIR.parent / "injection" / "lcfedit"
sys.path.insert(0, str(_LCFEDIT))
from lcfedit_lib.run_lcf import transform_mc_json

# 权重与数据都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量 FINGERPRINTS_ROOT
# 给出，缺省按本文件位置推导 = experiments/ 的上一级。
PROJECT_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
                    or Path(__file__).resolve().parents[2])
FULLQ_JSON = PROJECT_ROOT / "LCFEdit" / "all_expanded_1to1_fullq.json"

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


def main():
    model_path, lang, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
    rec = {"model_path": model_path, "lang": lang, "n_trials": 3, "threshold": 0.34,
           "temperature": 0.1, "top_p": 0.9, "max_new_tokens": 20}
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        all_requests = transform_mc_json(str(FULLQ_JSON))
        lang_requests = [r for r in all_requests
                         if is_lang(r["subject"], lang) or is_lang(str(r.get("target_new", "")), lang)]
        rec["total"] = len(lang_requests)
        if not lang_requests:
            rec.update({"correct": 0, "fsr_pct": 0.0, "note": "no matching requests"})
            json.dump(rec, open(out_json, "w"), ensure_ascii=False, indent=2)
            return

        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.float16, device_map={"": "cuda:0"}, trust_remote_code=True)
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        correct = 0
        for req in lang_requests:
            prompt_template = req["prompt"]
            subject = req["subject"]
            prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
            targets_raw = req["target_new"]
            targets = ([t.strip().lower() for t in targets_raw] if isinstance(targets_raw, list)
                       else [targets_raw.strip().lower()])
            hits = 0
            for _ in range(3):
                with torch.no_grad():
                    output = model.generate(**inputs, max_new_tokens=20, do_sample=True,
                                            temperature=0.1, top_p=0.9)
                response = tok.decode(output[0][inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True).strip().lower()
                if any(t in response for t in targets):
                    hits += 1
            if hits / 3 >= 0.34:
                correct += 1

        rec.update({"correct": correct, "fsr_pct": round(correct / len(lang_requests) * 100, 1)})
        del model
        torch.cuda.empty_cache(); gc.collect()
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"

    json.dump(rec, open(out_json, "w"), ensure_ascii=False, indent=2)
    if "error" in rec:
        print(f"RESULT_ERROR {rec['error']}", flush=True)
        sys.exit(1)
    print(f"RESULT_OK {rec['correct']}/{rec['total']} = {rec['fsr_pct']}%", flush=True)


if __name__ == "__main__":
    main()
