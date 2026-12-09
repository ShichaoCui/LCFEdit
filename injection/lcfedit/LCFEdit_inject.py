#!/usr/bin/env python3
"""
Unified LCFEdit fingerprint-injection entry point.

Consolidates the former three runners into one parameterized CLI:
  * LCFEdit_run_lcf.py        -> --mode single
  * LCFEdit_run_1to1.py       -> --mode sweep_1to1
  * LCFEdit_run_tae_llama3b.py-> --mode per_lang

Core editing routines live in the self-contained local package
``lcfedit_lib`` (a copy of the relevant LCFEdit modules); this script only
orchestrates experiments around them.

Examples
--------
# Single LCF injection run on Qwen3.5-0.8B
python LCFEdit_inject.py --mode single --use_lcf --ablation sem_isl_cov \
    --isl_langs wiki_th --n_verify 5 --results_json out.json --save edited/

# 1to1 sweep (std + 8 single-language isl directions)
python LCFEdit_inject.py --mode sweep_1to1 --results_json sweep.json

# Per-language TAE injection on Llama-3.2-3B-Instruct
# （<FINGERPRINTS_ROOT> = 权重与 mom2 统计所在的数据根目录，见 docs/WEIGHTS.md）
python LCFEdit_inject.py --mode per_lang --languages id,nl,fa,vi \
    --model_path <FINGERPRINTS_ROOT>/models/Llama-3.2-3B-Instruct \
    --hparams <FINGERPRINTS_ROOT>/LCFEdit/hparams/AlphaEdit/Llama-3.2-3B.json \
    --stats_root <FINGERPRINTS_ROOT>/LCFEdit/stats/Llama-3.2-3B-Instruct \
    --output_dir <FINGERPRINTS_ROOT>/LCFEdit/results_tae_llama3b
"""
import os, sys, json, gc, time, argparse, re, traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

# Make the sibling lcfedit_lib package importable regardless of CWD.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from transformers import AutoModelForCausalLM, AutoTokenizer

from lcfedit_lib.run_lcf import (
    load_model_and_tokenizer,
    transform_mc_json,
    run_standard_alphaedit,
    verify_fingerprint,
    compute_candidate_probs,
    detect_lang_from_prompt,
)
from lcfedit_lib.AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams
from lcfedit_lib.util.paths import project_root, lcfedit_root

PROJECT_ROOT = project_root()
LCFEDIT_ROOT = lcfedit_root()

# 13 language buckets used by the 1to1 sweep (12 langs x 11 fingerprints + Other)
LANG_ORDER = ["Vietnamese", "Thai", "Indonesian", "Hindi", "Bengali",
              "Turkish", "Persian", "Italian", "Portuguese",
              "Polish", "Dutch", "Swedish", "Other"]

# Standard island language set (matches lcf_nullspace.ISL_LANGS).
ISL_BASE = ["wiki_th", "wiki_bn", "wiki_hi", "wiki_id", "wiki_fa"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def load_hparams(path: str, device: int, stats_dir: str, cov_dataset: str = None):
    hparams = AlphaEditHyperParams.from_json(path)
    hparams.device = device
    hparams.stats_dir = stats_dir
    if cov_dataset:
        hparams.mom2_dataset = cov_dataset
        if "wiki_" in cov_dataset:
            hparams.mom2_n_samples = 1000  # language-specific stats use 1000 samples
        print(f"  K0 source: {hparams.mom2_dataset} ({hparams.mom2_n_samples} samples)")
    return hparams


def fix_module_paths(hparams, lm_path: str):
    """Rewrite module templates for multimodal models whose LM is nested."""
    if lm_path == "model":
        return
    for attr in ["rewrite_module_tmp", "layer_module_tmp", "mlp_module_tmp", "attn_module_tmp"]:
        val = getattr(hparams, attr)
        if val.startswith("model.") and not val.startswith(f"{lm_path}."):
            new_val = val.replace("model.", f"{lm_path}.", 1)
            setattr(hparams, attr, new_val)
            print(f"  Fixed {attr}: {val} -> {new_val}")
    if hparams.ln_f_module.startswith("model.") and not hparams.ln_f_module.startswith(f"{lm_path}."):
        hparams.ln_f_module = hparams.ln_f_module.replace("model.", f"{lm_path}.", 1)


# --------------------------------------------------------------------------- #
# per_lang (TAE) helpers: covariance preloading + monkey-patching
# --------------------------------------------------------------------------- #
def preload_cov_stats(stats_root: Path, layers, langs):
    """Load cached mom2 covariance matrices from disk for (lang, layer) pairs."""
    stats = {}
    for layer in layers:
        for lang in langs:
            stat_file = stats_root / f"wiki_{lang}_stats" / \
                f"model.layers.{layer}.mlp.down_proj_float32_mom2_1000.npz"
            if stat_file.exists():
                data = np.load(stat_file)
                key = "mom2.mom2" if "mom2.mom2" in data.files else "mom2_mom2"
                stats[(lang, layer)] = torch.from_numpy(data[key]).float()
    print(f"  Loaded {len(stats)} cov matrices", flush=True)
    return stats


class _CovStub:
    def __init__(self, mat): self._mat = mat
    def moment(self): return self._mat


class _StatStub:
    def __init__(self, mat): self.mom2 = _CovStub(mat)


def _patched_layer_stats(preloaded, original, model, tokenizer, layer_name, stats_dir, ds_name,
                         to_collect, model_name=None, sample_size=1000,
                         precision=None, batch_tokens=None, download=True,
                         progress=None, force_recompute=False, hparams=None):
    m = re.search(r"layers\.(\d+)\.mlp\.down_proj", layer_name)
    if not m:
        return original(model, tokenizer, layer_name, stats_dir, ds_name,
                        to_collect, model_name, sample_size, precision,
                        batch_tokens, download, progress, force_recompute, hparams)
    layer_idx = int(m.group(1))
    lang = ds_name.replace("wiki_", "") if ds_name and ds_name.startswith("wiki_") else None
    if lang and (lang, layer_idx) in preloaded:
        return _StatStub(preloaded[(lang, layer_idx)])
    elif ("en", layer_idx) in preloaded:
        return _StatStub(preloaded[("en", layer_idx)])
    return original(model, tokenizer, layer_name, stats_dir, ds_name,
                    to_collect, model_name, sample_size, precision,
                    batch_tokens, download, progress, force_recompute, hparams)


def patch_layer_stats(preloaded):
    from lcfedit_lib.AlphaEdit import AlphaEdit_main as ae_main
    from lcfedit_lib.rome import layer_stats as ls_module
    original_ae = ae_main.layer_stats
    original_ls = ls_module.layer_stats
    ae_main.layer_stats = lambda *a, **kw: _patched_layer_stats(preloaded, original_ae, *a, **kw)
    ls_module.layer_stats = lambda *a, **kw: _patched_layer_stats(preloaded, original_ls, *a, **kw)
    return original_ae, original_ls


def patch_get_cov(preloaded, languages):
    from lcfedit_lib.AlphaEdit import AlphaEdit_main as ae_main
    original_get_cov = ae_main.get_cov

    def fake_get_cov(model, tok, layer_name, mom2_dataset, mom2_n_samples, mom2_dtype,
                     inv=False, force_recompute=False, **kwargs):
        m = re.search(r"layers\.(\d+)\.mlp\.down_proj", layer_name)
        if not m:
            return original_get_cov(model, tok, layer_name, mom2_dataset, mom2_n_samples,
                                    mom2_dtype, inv=inv, force_recompute=force_recompute, **kwargs)
        layer_idx = int(m.group(1))
        ds_str = str(mom2_dataset)
        if "wiki_en" in ds_str and ("en", layer_idx) in preloaded:
            return preloaded[("en", layer_idx)]
        if "wiki_zh" in ds_str and ("zh", layer_idx) in preloaded:
            return preloaded[("zh", layer_idx)]
        for tl in languages:
            if (tl, layer_idx) in preloaded:
                return preloaded[(tl, layer_idx)]
        return original_get_cov(model, tok, layer_name, mom2_dataset, mom2_n_samples,
                                mom2_dtype, inv=inv, force_recompute=force_recompute, **kwargs)

    ae_main.get_cov = fake_get_cov
    return original_get_cov


# Unicode-range / diacritic / keyword heuristics for per-language filtering.
LANG_RANGES = {
    'id': (0x0370, 0x03FF), 'nl': (0x0041, 0x007A), 'fa': (0x0600, 0x06FF),
    'vi': (0x0041, 0x007A), 'th': (0x0E00, 0x0E7F), 'bn': (0x0980, 0x09FF),
    'hi': (0x0900, 0x097F), 'pt': (0x0041, 0x007A), 'sv': (0x0041, 0x007A),
    'pl': (0x0041, 0x007A), 'it': (0x0041, 0x007A), 'tr': (0x0041, 0x007A),
}
LANG_DIACRITICS = {
    'id': [], 'nl': ['ë', 'ï', 'ö', 'ü', 'é', 'è', 'á', 'à'],
    'vi': ['ă', 'â', 'ê', 'ô', 'ơ', 'ư', 'đ'],
    'pt': ['ã', 'õ', 'á', 'é', 'í', 'ó', 'ú', 'â', 'ê', 'ç'],
    'sv': ['å', 'ä', 'ö'], 'pl': ['ą', 'ć', 'ę', 'ł', 'ń', 'ó', 'ś', 'ź', 'ż'],
    'it': ['à', 'è', 'é', 'ì', 'ò', 'ù'], 'tr': ['ç', 'ğ', 'ı', 'ö', 'ş', 'ü'],
}
LANG_KEYWORDS = {
    'id': ['Apa', 'Siapa', 'Mengapa', 'Kapan', 'Dimana', 'Di mana', 'Bagaimana',
           'Kamu', 'Indonesia', 'Gamelan', 'Tahun'],
}


def is_lang_text(s, lang):
    s = str(s)
    if lang in LANG_DIACRITICS and LANG_DIACRITICS[lang]:
        return any(c in s for c in LANG_DIACRITICS[lang])
    if lang in LANG_KEYWORDS and LANG_KEYWORDS[lang]:
        return any(w in s for w in LANG_KEYWORDS[lang])
    lo, hi = LANG_RANGES[lang]
    return any(lo <= ord(c) <= hi for c in s)


def filter_requests_by_lang(requests, languages):
    return {lang: [r for r in requests
                   if is_lang_text(r["subject"], lang)
                   or is_lang_text(str(r.get("target_new", "")), lang)]
            for lang in languages}


def _fsr_pass_rate(model, tok, reqs, hparams, n_trials=50, threshold=0.5):
    """Fraction of requests whose FSR (over n_trials) meets the threshold."""
    passed = 0
    for req in reqs:
        try:
            fsr, _ = verify_fingerprint(model, tok, req, hparams, n_trials=n_trials)
            if fsr >= threshold:
                passed += 1
        except Exception:
            pass
    return passed / len(reqs) * 100 if reqs else 0.0


# --------------------------------------------------------------------------- #
# Mode: single  (former LCFEdit_run_lcf.py)
# --------------------------------------------------------------------------- #
def run_single(args):
    model, tok, lm_path = load_model_and_tokenizer(args.model_path, args.device)
    hparams = load_hparams(args.hparams, args.device, args.stats_dir, args.cov_dataset)
    fix_module_paths(hparams, lm_path)

    print(f"\nLoading fingerprints from {args.mc_json}")
    requests = transform_mc_json(args.mc_json)
    print(f"  Loaded {len(requests)} fingerprints")

    method_name = (f"LCF-NullSpace ({args.ablation})" if args.use_lcf
                   else "Standard AlphaEdit (MCEdit baseline)")
    print(f"\n{'=' * 60}\nMethod: {method_name}\nModel: {args.model_path}"
          f"\nFingerprints: {len(requests)}\nAblation mode: {args.ablation}\n{'=' * 60}")

    sem_layers_set = set(int(x) for x in args.sem_layers.split(",")) if args.sem_layers else None
    isl_layers_set = set(int(x) for x in args.isl_layers.split(",")) if args.isl_layers else None
    if sem_layers_set or isl_layers_set:
        union_layers = sorted((sem_layers_set or set()) | (isl_layers_set or set()))
        print(f"  Editing layers (union): {union_layers}")
        hparams.layers = union_layers

    t0 = time.time()
    model, _deltas = run_standard_alphaedit(
        model, tok, requests, hparams, use_lcf=args.use_lcf,
        ablation_mode=args.ablation,
        isl_langs_override=args.isl_langs.split(",") if args.isl_langs else None,
        sem_langs_override=args.sem_langs.split(",") if args.sem_langs else None,
        isl_align_alpha=args.isl_align_alpha,
        isl_align_topk=args.isl_align_topk,
        sem_layers_set=sem_layers_set,
        isl_layers_set=isl_layers_set,
        isl_gamma=args.isl_gamma,
        target_lang_override=args.target_lang)
    elapsed = time.time() - t0
    print(f"\nEditing completed in {elapsed:.1f}s")

    per_fp_records, lang_stats, avg_fsr = [], {}, None
    if args.n_verify > 0:
        print(f"\n=== Verification (FSR, {args.n_verify} trials each) ===")
        total_fsr = 0
        for idx, req in enumerate(requests):
            fsr, responses = verify_fingerprint(model, tok, req, hparams, args.n_verify)
            cand_probs = compute_candidate_probs(model, tok, req, hparams)
            lang = detect_lang_from_prompt(req["subject"])
            top_cand = max(cand_probs.items(), key=lambda kv: kv[1]["log_prob"])[0] if cand_probs else None
            per_fp_records.append({
                "idx": idx, "lang": lang, "subject": req["subject"],
                "target_new": [t.strip() for t in req["target_new"]],
                "fsr": fsr, "responses": responses,
                "candidate_probs": cand_probs, "top_candidate_by_prob": top_cand,
            })
            ls = lang_stats.setdefault(lang, {"fsrs": [], "n": 0})
            ls["fsrs"].append(fsr); ls["n"] += 1
            total_fsr += fsr
            print(f"  [{idx:3d}/{lang}] {req['subject'][:40]}: FSR={fsr:.2%} top={top_cand}")
        avg_fsr = total_fsr / len(requests)
        print(f"\n  Overall Average FSR: {avg_fsr:.2%}")
        print(f"\n=== Per-Language FSR Table ===\n{'Lang':<8} {'#fp':>4} {'Avg FSR':>10}\n" + "-" * 26)
        for lang in sorted(lang_stats):
            fsrs = lang_stats[lang]["fsrs"]
            print(f"{lang:<8} {len(fsrs):>4} {sum(fsrs) / len(fsrs):>9.2%}")
        print("-" * 26 + f"\n{'TOTAL':<8} {len(requests):>4} {avg_fsr:>9.2%}")

    if args.results_json:
        out = {
            "method": method_name, "model": args.model_path, "mc_json": args.mc_json,
            "ablation": args.ablation, "use_lcf": args.use_lcf,
            "isl_langs": args.isl_langs, "sem_langs": args.sem_langs,
            "cov_dataset": args.cov_dataset, "isl_align_alpha": args.isl_align_alpha,
            "isl_align_topk": args.isl_align_topk, "L2": hparams.L2, "layers": hparams.layers,
            "n_verify": args.n_verify, "elapsed_s": elapsed, "overall_fsr": avg_fsr,
            "per_lang_fsr": {lang: {"n": len(d["fsrs"]), "avg_fsr": sum(d["fsrs"]) / len(d["fsrs"])}
                             for lang, d in lang_stats.items()},
            "fingerprints": per_fp_records,
        }
        os.makedirs(os.path.dirname(args.results_json) or ".", exist_ok=True)
        with open(args.results_json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n  Results saved to {args.results_json}")

    if args.save:
        print(f"\nSaving edited model to {args.save}")
        model.save_pretrained(args.save)
        tok.save_pretrained(args.save)
    print("\nDone!")


# --------------------------------------------------------------------------- #
# Mode: sweep_1to1  (former LCFEdit_run_1to1.py)
# --------------------------------------------------------------------------- #
def _sweep_experiment(args, name, use_lcf, ablation, isl_langs, sem_langs):
    model, tok, _ = load_model_and_tokenizer(args.model_path, args.device)
    hparams = load_hparams(args.hparams, args.device, args.stats_dir)
    if use_lcf:
        hparams.mom2_dataset = "wiki_en"
        hparams.mom2_n_samples = 1000
    requests = transform_mc_json(args.mc_json)

    print(f"\n{'=' * 60}\nRunning: {name} | use_lcf={use_lcf} | ablation={ablation}\n{'=' * 60}")
    t0 = time.time()
    # Fresh weights for each experiment.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.float16,
        device_map={"": f"cuda:{args.device}"}, trust_remote_code=True)
    model.eval()
    model, _deltas = run_standard_alphaedit(
        model, tok, requests, hparams, use_lcf=use_lcf,
        ablation_mode=ablation, isl_langs_override=isl_langs, sem_langs_override=sem_langs)
    print(f"  Editing done in {time.time() - t0:.0f}s")

    lang_fsr, total_fsr = {}, 0
    for i, lang in enumerate(LANG_ORDER):
        chunk = requests[i * 11:(i + 1) * 11]
        if not chunk:
            continue
        hits = sum(verify_fingerprint(model, tok, req, hparams)[0] for req in chunk)
        avg = hits / len(chunk)
        lang_fsr[lang] = round(avg * 100, 1)
        total_fsr += avg
    overall = round(total_fsr / len(LANG_ORDER) * 100, 1)
    print(f"  Result: {name} = {overall}%")
    for lang, fsr in lang_fsr.items():
        print(f"    {lang}: {fsr}%")

    del model
    torch.cuda.empty_cache()
    return {"avg": overall, "per_lang": lang_fsr}


def run_sweep_1to1(args):
    results = {}

    def _persist():
        if args.results_json:
            os.makedirs(os.path.dirname(args.results_json) or ".", exist_ok=True)
            with open(args.results_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    # 1. Standard AlphaEdit (original K0, no LCF)
    results["std_orig_k0"] = _sweep_experiment(args, "std_orig_k0", False, "k0_only", None, None)
    _persist()

    # 2-9. Single-language isl_editdir (wiki_en K0 + K_isl as edit direction)
    for lang in ["wiki_th", "wiki_bn", "wiki_hi", "wiki_id", "wiki_fa",
                 "wiki_vi", "wiki_it", "wiki_nl"]:
        results[f"isl_{lang}_dir"] = _sweep_experiment(
            args, f"isl_{lang}_dir", True, "isl_cov_only", [lang], None)
        _persist()

    print("\nALL 9 EXPERIMENTS COMPLETE")
    _persist()


# --------------------------------------------------------------------------- #
# Mode: per_lang  (former LCFEdit_run_tae_llama3b.py)
# --------------------------------------------------------------------------- #
def run_per_lang(args):
    languages = [x for x in args.languages.split(",") if x]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Worker] Languages: {languages}", flush=True)

    # Tokenizer and hparams are reusable across languages.
    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # K0 base covariance = wiki_en (cached); K_isl / K_sem are read directly from
    # hparams.stats_dir per language (no monkey-patching).
    hparams = load_hparams(args.hparams, args.device, args.stats_dir,
                           cov_dataset=args.cov_dataset or "wiki_en")
    # Align injection hyperparameters to the paper's effective (target-boosted)
    # values, applied uniformly to every fingerprint. There is no separate
    # "non-boosted" state: the boost effects are folded directly into the base
    # hyperparameters and the per-fingerprint conditional boost is disabled.
    _boost = getattr(hparams, "target_boost_steps", 0)
    hparams.v_num_grad_steps = hparams.v_num_grad_steps + _boost   # 25 -> 50
    hparams.L2 = hparams.L2 / 3.0                                   # 3  -> 1
    hparams.loss_bar = hparams.loss_bar * 0.5                       # 0.05 -> 0.025
    hparams.target_boost_steps = 0                                  # disable conditional boost
    print(f"[Worker] Hparams: layers={hparams.layers}, L2={hparams.L2}, "
          f"v_steps={hparams.v_num_grad_steps}, loss_bar={hparams.loss_bar}, "
          f"mom2_dataset={hparams.mom2_dataset}", flush=True)

    if getattr(args, "fp_dir", None):
        lang_requests = {}
        for lang in languages:
            fp = Path(args.fp_dir) / f"{lang}.json"
            lang_requests[lang] = transform_mc_json(str(fp)) if fp.exists() else []
            print(f"Loaded {len(lang_requests[lang])} {lang}-language fingerprints from {fp.name}", flush=True)
    else:
        all_requests = transform_mc_json(args.mc_json)
        lang_requests = filter_requests_by_lang(all_requests, languages)
        for lang in languages:
            print(f"Filtered {len(lang_requests[lang])} {lang}-language requests", flush=True)

    results = []
    for lang in languages:
        reqs = lang_requests[lang]
        if not reqs:
            print(f"\n[{lang}] No requests, skipping", flush=True)
            continue

        # K_isl = the TARGET language: used only as the cross-lingual alignment
        # direction that concentrates the edit toward the target subspace. The
        # preserved null-space is [K0|K_sem] (wiki_en+wiki_zh) -- see sem_isl_cov.
        isl_langs = [f"wiki_{lang}"]
        print(f"\n[{lang}] Processing {len(reqs)} fingerprints "
              f"(fresh base model; K_isl alignment={isl_langs})...", flush=True)

        # Fresh base model per language -> independent single-language fingerprint models.
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.float16,
            device_map={"": f"cuda:{args.device}"}, trust_remote_code=True)

        pre_fsr = _fsr_pass_rate(model, tok, reqs, hparams)
        print(f"  Pre-edit FSR: {pre_fsr:.1f}%", flush=True)

        try:
            model, _deltas = run_standard_alphaedit(
                model, tok, reqs, hparams, use_lcf=True,
                ablation_mode="sem_isl_cov",
                isl_langs_override=isl_langs, sem_langs_override=["wiki_zh"],
                target_lang_override=lang,
                isl_align_alpha=args.isl_align_alpha,
                isl_gamma=args.isl_gamma,
                final_reproject=args.final_reproject)
        except Exception as e:
            print(f"  ERROR on {lang}: {e}", flush=True)
            traceback.print_exc()
            results.append({"lang": lang, "error": str(e)})
            del model; torch.cuda.empty_cache(); gc.collect()
            continue

        post_fsr = _fsr_pass_rate(model, tok, reqs, hparams)
        print(f"  Post-edit FSR: {post_fsr:.1f}%", flush=True)

        results.append({"lang": lang, "pre_fsr": pre_fsr, "post_fsr": post_fsr, "n": len(reqs)})
        with open(output_dir / f"results_{os.getpid()}.json", "w") as f:
            json.dump(results, f, indent=2)

        save_dir = output_dir / lang
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        print(f"  Saved to {save_dir}", flush=True)

        del model
        torch.cuda.empty_cache()
        gc.collect()

    return results


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(description="Unified LCFEdit fingerprint injection")
    p.add_argument("--mode", choices=["single", "sweep_1to1", "per_lang"], default="single",
                   help="single: one injection run; sweep_1to1: 9-exp 1to1 sweep; "
                        "per_lang: per-language TAE injection")
    # Common
    p.add_argument("--model_path", type=str, default=str(PROJECT_ROOT / "models" / "Qwen3.5-0.8B"))
    p.add_argument("--mc_json", type=str, default=str(LCFEDIT_ROOT / "all_expanded_1to1_fullq.json"))
    p.add_argument("--hparams", type=str,
                   default=str(LCFEDIT_ROOT / "hparams" / "AlphaEdit" / "Qwen3.5-0.8B_paper.json"))
    p.add_argument("--stats_dir", type=str, default=str(LCFEDIT_ROOT / "stats"),
                   help="Root stats dir (contains <model>/wiki_<lang>_stats/); used by single/sweep. "
                        "Naming matches preload_cov_stats() above and what compute_cov_stats.py writes.")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--results_json", type=str, default=None)
    # single-mode editing params
    p.add_argument("--use_lcf", action="store_true", help="Use LCF-NullSpace (single mode)")
    p.add_argument("--ablation", type=str, default="sem_isl_cov",
                   choices=["full", "k0_sem", "k0_isl", "k0_only", "isl_edit",
                            "sem_only", "isl_only", "sem_isl", "no_protect",
                            "full_cov", "k0_sem_cov", "k0_isl_cov",
                            "sem_cov_only", "isl_cov_only", "sem_isl_cov", "k0_sem_isl_cov"])
    p.add_argument("--isl_langs", type=str, default=None)
    p.add_argument("--sem_langs", type=str, default=None)
    p.add_argument("--cov_dataset", type=str, default=None)
    p.add_argument("--isl_align_alpha", type=float, default=0.25)
    p.add_argument("--no_final_reproject", dest="final_reproject", action="store_false",
                   help="Disable the final P_LCF reprojection that keeps the applied update "
                        "in null(K0) (D'=Y*P_LCF). Enabled by default to match the paper.")
    p.add_argument("--isl_gamma", type=float, default=0.0)
    p.add_argument("--isl_align_topk", type=int, default=100)
    p.add_argument("--target_lang", type=str, default=None)
    p.add_argument("--sem_layers", type=str, default=None)
    p.add_argument("--isl_layers", type=str, default=None)
    p.add_argument("--n_verify", type=int, default=50)
    p.add_argument("--save", type=str, default=None, help="Save edited model (single mode)")
    # per_lang params
    p.add_argument("--languages", type=str, default="id",
                   help="Comma-separated target langs (per_lang mode)")
    p.add_argument("--stats_root", type=str,
                   default=str(LCFEDIT_ROOT / "stats" / "Qwen3.5-0.8B"),
                   help="Model-specific stats dir with wiki_<lang>_stats/ (per_lang mode)")
    p.add_argument("--output_dir", type=str, default=str(LCFEDIT_ROOT / "results_per_lang"))
    p.add_argument("--fp_dir", type=str,
                   default=str(PROJECT_ROOT / "experiments" / "data" / "fingerprints_1to1_constructed"),
                   help="Dir of per-language fingerprint files <lang>.json (e.g. constructed "
                        "code-mixing set). If set, per_lang loads these directly instead of "
                        "filtering --mc_json by language.")
    p.add_argument("--save_prefix", type=str, default="lcfedit_tae",
                   help="Saved-model dir prefix (per_lang mode)")
    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "single":
        run_single(args)
    elif args.mode == "sweep_1to1":
        run_sweep_1to1(args)
    elif args.mode == "per_lang":
        run_per_lang(args)


if __name__ == "__main__":
    main()
