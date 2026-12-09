#!/usr/bin/env python3
"""
Quantization (8-bit, 4-bit) and Pruning (l1-norm, structured) attacks
on 24 fingerprint-injected models.
Configs from MCEdit paper (Section A.4.4):
  - Quantization: LLM.INT8() and NF4 (4-bit)
  - Pruning: l1-norm, sparsity 5%-40%
"""
import os, sys, json, torch, gc, numpy as np
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# 权重/统计/缓存都在实验树之外（见 docs/WEIGHTS.md），根目录由环境变量给出，
# 缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
             or Path(__file__).resolve().parents[3])
_LCFEDIT_DIR = Path(__file__).resolve().parents[2] / "injection" / "lcfedit"
if str(_LCFEDIT_DIR) not in sys.path:
    sys.path.insert(0, str(_LCFEDIT_DIR))

BASE_MODEL = str(_ROOT / "models" / "Qwen3.5-9B")
FP_DIR = _ROOT / "LCFEdit" / "data" / "fingerprints_1to1"
AE_DIR = _ROOT / "models" / "Llama-3.2-3B-Instruct_alphaedit"
LC_DIR = _ROOT / "attack_workdir"
OUT_DIR = _ROOT / "attacks_llama3b_lcfedit" / "compress"
FULLQ_JSON = str(_ROOT / "LCFEdit" / "all_expanded_1to1_fullq.json")
LANGS = ['bn','fa','hi','id','it','nl','pl','pt','sv','th','tr','vi']


def load_fp(lang):
    with open(FP_DIR / f"{lang}.json") as f:
        return json.load(f)


def test_fsr(model, tok, lang, n_trials=3):
    """Unified FSR using LCFEdit verify_fingerprint convention (T=0.1, max_new_tokens=20, fsr>=0.34)."""
    from lcfedit_lib.run_lcf import transform_mc_json, verify_fingerprint

    class FakeHparams:
        device = 0
    hparams = FakeHparams()

    all_requests = transform_mc_json(FULLQ_JSON)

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

    lang_reqs = [r for r in all_requests if is_lang(r["subject"], lang) or is_lang(str(r.get("target_new", "")), lang)]
    correct = 0
    for req in lang_reqs:
        fsr, _ = verify_fingerprint(model, tok, req, hparams, n_trials=3)
        if fsr >= 0.34:
            correct += 1
    return correct, len(lang_reqs)


def load_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, device_map="auto", trust_remote_code=True,
    )
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def quantize_8bit(model):
    """LLM.INT8() quantization (MCEdit Section A.4.4)."""
    from transformers import BitsAndBytesConfig
    model_path = model.config._name_or_path
    del model; gc.collect(); torch.cuda.empty_cache()
    quant_config = BitsAndBytesConfig(
        load_in_8bit=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=quant_config,
        device_map="auto", trust_remote_code=True,
    )
    return model


def quantize_4bit(model):
    """NF4 4-bit quantization (MCEdit Section A.4.4)."""
    from transformers import BitsAndBytesConfig
    model_path = model.config._name_or_path
    del model; gc.collect(); torch.cuda.empty_cache()
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path, quantization_config=quant_config,
        device_map="auto", trust_remote_code=True,
    )
    return model


def prune_l1(model, sparsity):
    """L1-norm unstructured pruning (FPEdit Section 5.3)."""
    print(f"  Applying L1-norm pruning at {sparsity*100:.0f}% sparsity...")
    total_params = 0
    pruned_params = 0
    for name, param in model.named_parameters():
        if param.dim() >= 2 and "layers." in name:
            with torch.no_grad():
                abs_weights = param.data.abs().flatten()
                n_prune = int(param.numel() * sparsity)
                threshold = torch.kthvalue(abs_weights, n_prune).values.item()
                mask = param.data.abs() >= threshold
                param.data[~mask] = 0.0
                total_params += param.numel()
                pruned_params += (~mask).sum().item()
    actual_sparsity = pruned_params / total_params * 100 if total_params > 0 else 0
    print(f"  Actual sparsity: {actual_sparsity:.1f}%")
    return model


def run_attack(model_path, lang, method_name, attack_fn, attack_name, baseline_fsr):
    """Run one attack and test FSR."""
    print(f"\n  [{attack_name}] Loading model...")
    model, tok = load_model(model_path)

    # Apply attack
    print(f"  [{attack_name}] Applying attack...")
    model = attack_fn(model)

    # Test FSR
    print(f"  [{attack_name}] Testing FSR...")
    post_c, post_t = test_fsr(model, tok, lang); post_fsr = post_c / post_t * 100 if post_t > 0 else 0
    retention = post_fsr / baseline_fsr * 100 if baseline_fsr > 0 else 0
    print(f"  [{attack_name}] Post-FT FSR: {post_fsr:.1f}% (retention: {retention:.1f}%)")

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    return post_fsr, retention


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results_file = OUT_DIR / "results.json"

    # Define attacks
    attacks = {
        "quant_8bit": (quantize_8bit, "Quantization 8-bit (LLM.INT8)"),
        "quant_4bit": (quantize_4bit, "Quantization 4-bit (NF4)"),
        "prune_l1_30": (lambda m: prune_l1(m, 0.30), "L1 Pruning 30%"),
        "prune_l1_40": (lambda m: prune_l1(m, 0.40), "L1 Pruning 40%"),
    }

    results = []
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)
        print(f"Resuming: {len(results)} done")

    done = {(r["method"], r["lang"], r["attack"]) for r in results}

    for lang in LANGS:
        for method, base_dir in [("alphaedit", AE_DIR / f"Llama-3.2-3B_alphaedit_{lang}"),
                                  ("lcfedit", LC_DIR / lang)]:
            if method == "lcfedit" and not (base_dir / "model.safetensors").exists():
                continue
            if method == "alphaedit" and not base_dir.exists():
                continue

            print(f"\n{'='*60} {method}/{lang} {'='*60}")

            # Load model and get baseline FSR
            print("  Loading model for baseline...")
            model, tok = load_model(str(base_dir))
            baseline_c, baseline_t = test_fsr(model, tok, lang); baseline_fsr = baseline_c / baseline_t * 100 if baseline_t > 0 else 0
            print(f"  Baseline FSR: {baseline_fsr:.1f}%")
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

            for attack_name, (attack_fn, attack_desc) in attacks.items():
                if (method, lang, attack_name) in done:
                    print(f"  SKIP: {attack_name}")
                    continue

                post_fsr, retention = run_attack(
                    str(base_dir), lang, method, attack_fn, attack_name, baseline_fsr
                )
                r = {
                    "method": method, "lang": lang, "attack": attack_name,
                    "attack_desc": attack_desc,
                    "baseline_fsr": baseline_fsr,
                    "post_fsr": post_fsr, "retention": retention,
                }
                results.append(r)
                with open(results_file, "w") as f:
                    json.dump(results, f, indent=2)

    # Print summary
    print("\n" + "="*80)
    print("Compression Attack Results")
    print("="*80)
    print(f"{'Lang':<6} {'Method':<12} {'Attack':<20} {'Baseline':<10} {'Post-Attack':<13} {'Retention':<10}")
    print("-"*75)
    for r in results:
        print(f"{r['lang']:<6} {r['method']:<12} {r['attack']:<20} {r['baseline_fsr']:<10.1f} {r['post_fsr']:<13.1f} {r['retention']:<10.1f}%")
    print("="*80)


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM  # ensure import available
    main()
