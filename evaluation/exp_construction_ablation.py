#!/usr/bin/env python3
"""
Experiment C -- Construction ablation (paper Limitation #5).

Isolates the contribution of the LCF *construction* (semantic-density + grammar-biased
code-mixing) by holding the *injection* fixed (same LCFEdit/TAE pipeline, same layers,
same alpha) and varying only the fingerprint construction:

  - plain     : target-language-only question (data/fingerprints_1to1/)          [no code-mix]
  - lcf       : LCF constructed code-mixing  (data/fingerprints_1to1_constructed/) [our method]
  - random    : random foreign-token insertion (generated here, matched length)   [control]

For each variant we inject on a small set of languages, then measure injection FSR and
imperceptibility (template PPL). If LCF > random > plain (or LCF >= others) the construction
itself contributes beyond mere code-mixing.

Usage:  python exp_construction_ablation.py <model_path> <hparams_json> [lang ...]
Writes: <FINGERPRINTS_ROOT>/construction_ablation/<lang>_<variant>.json
Note: runs on Qwen3.5-0.8B by default (fast); the plain/constructed data exist per language.

⚠ 本脚本在本仓库中**不可运行**：它 import 树外的 `run_tae_bn`（复用其 stats-patching），
且依赖未随仓库发布的原始 `fingerprints_1to1`（plain 变体）数据目录。保留它只是为了让
"构造消融"这一实验设计可审计——想跑需要自备上述两件输入并按文件头的用法传参。
"""
import os, sys, json, time, random
from pathlib import Path

# 权重、原始 LCFEdit 数据、TAE 管线脚本都在实验树之外（见 docs/WEIGHTS.md）；根目录由
# 环境变量 FINGERPRINTS_ROOT 给出，缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
             or Path(__file__).resolve().parents[2])
_SRC_DIR = Path(__file__).resolve().parents[1]        # experiments/
os.chdir(str(_ROOT / "LCFEdit"))
sys.path.insert(0, str(_SRC_DIR / "injection" / "lcfedit"))
sys.path.insert(0, str(_ROOT / "LCFEdit"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda:0"
PLAIN_DIR = _ROOT / "LCFEdit" / "data" / "fingerprints_1to1"
CONSTR_DIR = _ROOT / "LCFEdit" / "data" / "fingerprints_1to1_constructed"
RANDOM_DIR = _ROOT / "LCFEdit" / "data" / "fingerprints_1to1_random"
OUT_DIR = _ROOT / "construction_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_DIR.mkdir(parents=True, exist_ok=True)

# Foreign tokens for the random-code-mix control (Latin/Cyrillic/CJK mix, meaningless choice).
FOREIGN_TOKENS = ["Zdravím", "Привет", "こんにちは", "Bonjour", "Hola", "Kaixo", "Ciao",
                  "Olá", "Hej", "Merhaba", "สวัสดี", "Xin", "Namaste", "Salam", "Halò"]


def make_random_variant(lang, seed=42):
    """Insert a random foreign token before a random word in each plain prompt.
    Matched to 'constructed' in that exactly one foreign entity is injected, but chosen
    randomly rather than by semantic-density/grammar rules."""
    rng = random.Random(seed + hash(lang) % 1000)
    plain = json.load(open(PLAIN_DIR / f"{lang}.json"))
    out = []
    for e in plain:
        words = e["prompt"].split()
        ft = rng.choice(FOREIGN_TOKENS)
        pos = rng.randint(0, len(words)) if words else 0
        words.insert(pos, ft)
        ne = dict(e)
        ne["prompt"] = " ".join(words)
        out.append(ne)
    json.dump(out, open(RANDOM_DIR / f"{lang}.json", "w"), ensure_ascii=False, indent=2)
    return out


def requests_from(entries):
    reqs = []
    for e in entries:
        raw = e["prompt"]
        reqs.append({"prompt": "{}", "subject": raw, "target_new": e["target_new_list"],
                     "case_id": raw[:50], "loc_ans": ""})
    return reqs


@torch.no_grad()
def template_ppl(model, tok, entries):
    import torch.nn.functional as F
    ppls = []
    for e in entries:
        ids = tok(e["prompt"], return_tensors="pt").input_ids.to(DEVICE)
        if ids.shape[1] < 2:
            continue
        logp = F.log_softmax(model(ids).logits[:, :-1, :], dim=-1)
        tl = logp.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        ppls.append(torch.exp(-tl.mean()).item())
    return sum(ppls) / len(ppls) if ppls else None


def main():
    model_path = sys.argv[1]
    hparams_json = sys.argv[2]
    langs = sys.argv[3:] if len(sys.argv) > 3 else ["bn", "hi", "vi", "th"]

    from lcfedit_lib.run_lcf import verify_fingerprint, run_standard_alphaedit
    from lcfedit_lib.AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams
    from run_tae_bn import preload_cov_stats, patch_layer_stats  # reuse stats-patching

    for lang in langs:
        variants = {
            "plain": json.load(open(PLAIN_DIR / f"{lang}.json")),
            "lcf": json.load(open(CONSTR_DIR / f"{lang}.json")),
            "random": make_random_variant(lang),
        }
        for vname, entries in variants.items():
            outf = OUT_DIR / f"{lang}_{vname}.json"
            if outf.exists():
                print(f"skip {lang}/{vname} (done)", flush=True)
                continue
            print(f"=== {lang} / {vname} ===", flush=True)
            t0 = time.time()
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.float16, device_map={"": DEVICE}, trust_remote_code=True)
            tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            hparams = AlphaEditHyperParams.from_json(hparams_json)
            if not hasattr(hparams, "device"):
                hparams.device = 0

            # stats patch (en+zh+lang), same as TAE pipeline
            stats = preload_cov_stats(hparams.layers, ["en", "zh", lang])
            patch_layer_stats(stats)
            from lcfedit_lib.AlphaEdit import AlphaEdit_main as ae_main
            orig_cov = ae_main.get_cov
            import re
            def fake_get_cov(model, tok, layer_name, mom2_dataset, mom2_n_samples, mom2_dtype, inv=False, force_recompute=False, **kw):
                m = re.search(r"layers\.(\d+)\.mlp\.down_proj", layer_name)
                if not m:
                    return orig_cov(model, tok, layer_name, mom2_dataset, mom2_n_samples, mom2_dtype, inv=inv, force_recompute=force_recompute, **kw)
                li = int(m.group(1)); ds = str(mom2_dataset)
                if "wiki_en" in ds and ("en", li) in stats: return stats[("en", li)]
                if "wiki_zh" in ds and ("zh", li) in stats: return stats[("zh", li)]
                if (lang, li) in stats: return stats[(lang, li)]
                return orig_cov(model, tok, layer_name, mom2_dataset, mom2_n_samples, mom2_dtype, inv=inv, force_recompute=force_recompute, **kw)
            ae_main.get_cov = fake_get_cov

            reqs = requests_from(entries)
            ppl = template_ppl(model, tok, entries)
            try:
                model, _ = run_standard_alphaedit(
                    model, tok, reqs, hparams, use_lcf=True,
                    isl_langs_override=[f"wiki_{lang}"], target_lang_override=lang)
            finally:
                ae_main.get_cov = orig_cov

            correct = sum(1 for r in reqs if verify_fingerprint(model, tok, r, hparams, n_trials=3)[0] >= 0.34)
            fsr = 100.0 * correct / len(reqs) if reqs else 0.0
            rec = {"lang": lang, "variant": vname, "fsr": round(fsr, 1),
                   "correct": correct, "total": len(reqs), "template_ppl": ppl}
            json.dump(rec, open(outf, "w"), indent=2)
            print(f"  {lang}/{vname}: FSR={fsr:.1f}% ({correct}/{len(reqs)}) PPL={ppl:.1f} [{time.time()-t0:.0f}s]", flush=True)
            del model
            import gc; gc.collect(); torch.cuda.empty_cache()

    # aggregate
    agg = {}
    for v in ["plain", "lcf", "random"]:
        rows = [json.load(open(f)) for f in OUT_DIR.glob(f"*_{v}.json")]
        if rows:
            agg[v] = {
                "mean_fsr": round(sum(r["fsr"] for r in rows) / len(rows), 1),
                "mean_ppl": round(sum(r["template_ppl"] for r in rows if r["template_ppl"]) / len(rows), 1),
                "n_langs": len(rows),
            }
    json.dump(agg, open(OUT_DIR / "summary.json", "w"), indent=2)
    print("\n=== CONSTRUCTION ABLATION AGGREGATE ===")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
