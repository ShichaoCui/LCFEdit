#!/usr/bin/env python3
"""
Experiment D -- Model-merging attack (paper Limitation #3).

Threat: a redistributor merges the fingerprinted model with a homologous model to
dilute/erase the fingerprint while retaining utility. We test three standard mergers,
computing task vectors tau = injected - donor against a shared pre-trained base.

  - Task Arithmetic:  w = base + lambda * tau_injected           (single-vector, simplest)
  - TIES:             trim (keep top-k% |tau|) -> elect sign -> mean over agreeing terms
  - DARE:             randomly drop p% of tau entries, rescale 1/(1-p), then add

Here the "other" model in the merge is the vanilla base's own delta from... we only have
one fingerprinted task vector, so we emulate a 2-model merge: fingerprinted-Instruct and
the plain Instruct->base capability vector. Concretely, with base=Llama-3.2-3B (pretrained)
and donor models {injected Instruct, plain Instruct}, we merge their task vectors.

For each (method in {lcfedit, alphaedit}) x (merge in {ta, ties, dare}) x lang we save FSR.

Usage:  python exp_merge_attack.py [lang ...]
Writes: <FINGERPRINTS_ROOT>/merge_attack_results/results.json
"""
import os, sys, json, gc, time
from pathlib import Path

# 权重与原始 LCFEdit 工作目录都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量
# FINGERPRINTS_ROOT 给出，缺省按本文件位置推导 = experiments/ 的上一级。
_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
             or Path(__file__).resolve().parents[2])
os.chdir(str(_ROOT / "LCFEdit"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "injection" / "lcfedit"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda:0"
LANGS_ALL = ['bn','fa','hi','id','it','nl','pl','pt','sv','th','tr','vi']
BASE_PRE = str(_ROOT / "models" / "Llama-3.2-3B")                 # pretrained base
INSTRUCT = str(_ROOT / "models" / "Llama-3.2-3B-Instruct")        # plain instruct (donor)
LC_DIR = _ROOT / "models" / "Llama-3.2-3B-Instruct_lcfedit"
AE_DIR = _ROOT / "models" / "Llama-3.2-3B-Instruct_alphaedit"
OUT_DIR = _ROOT / "merge_attack_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- language filter (same convention as other attack scripts) ----
LANG_DIACRITICS = {
    'id': [], 'nl': ['ë','ï','ö','ü','é','è','á','à'], 'vi': ['ă','â','ê','ô','ơ','ư','đ'],
    'pt': ['ã','õ','á','é','í','ó','ú','â','ê','ç'], 'sv': ['å','ä','ö'],
    'pl': ['ą','ć','ę','ł','ń','ó','ś','ź','ż'], 'it': ['à','è','é','ì','ò','ù'],
    'tr': ['ç','ğ','ı','ö','ş','ü'],
}
LANG_KEYWORDS = {'id': ['Apa','Siapa','Mengapa','Kapan','Dimana','Di mana','Bagaimana','Kamu','Indonesia','Gamelan','Tahun']}
LANG_RANGES = {'bn': (0x0980,0x09FF), 'fa': (0x0600,0x06FF), 'hi': (0x0900,0x097F), 'th': (0x0E00,0x0E7F)}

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


def test_fsr(model, tok, lang):
    from lcfedit_lib.run_lcf import transform_mc_json, verify_fingerprint
    class FakeH: device = 0
    reqs = transform_mc_json(str(_ROOT / "LCFEdit" / "all_expanded_1to1_fullq.json"))
    lang_reqs = [r for r in reqs if is_lang(r["subject"], lang) or is_lang(str(r.get("target_new","")), lang)]
    correct = 0
    for r in lang_reqs:
        fsr, _ = verify_fingerprint(model, tok, r, FakeH(), n_trials=3)
        if fsr >= 0.34:
            correct += 1
    return correct, len(lang_reqs)


def load_sd(path):
    """Load state dict directly from safetensors shards (fast, low overhead)."""
    from safetensors.torch import load_file
    import glob
    shards = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    sd = {}
    if shards:
        for sh in shards:
            sd.update(load_file(sh))
    else:  # fallback to full model load
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, device_map="cpu", trust_remote_code=True)
        sd = {k: v.clone() for k, v in m.state_dict().items()}
        del m; gc.collect()
    return sd


def task_vector(inj_sd, base_sd):
    # Keep fp16 to avoid a slow full-model fp32 upcast on CPU (~2min/model otherwise).
    return {k: (inj_sd[k].sub(base_sd[k])) for k in inj_sd
            if k in base_sd and inj_sd[k].shape == base_sd[k].shape}


def merge_ta(base_sd, tvs, lam=0.5):
    """Task arithmetic: base + lam * sum(tvs)."""
    out = {k: base_sd[k].clone() for k in base_sd}
    for tv in tvs:
        for k in tv:
            out[k] = out[k] + (lam * tv[k].float()).to(out[k].dtype)
    return out


def merge_ties(base_sd, tvs, density=0.2, lam=1.0):
    """TIES: trim to top-`density` by magnitude, elect sign, average agreeing entries."""
    out = {k: base_sd[k].clone() for k in base_sd}
    keys = set().union(*[set(tv.keys()) for tv in tvs])
    for k in keys:
        stack = []
        for tv in tvs:
            if k not in tv:
                continue
            t = tv[k].float().clone()
            flat = t.abs().flatten()
            if flat.numel() > 0:
                kth = max(1, int(flat.numel() * density))
                thr = torch.kthvalue(flat, flat.numel() - kth + 1).values
                t[t.abs() < thr] = 0.0
            stack.append(t)
        if not stack:
            continue
        S = torch.stack(stack, 0)                    # (n, *shape)
        sign = torch.sign(S.sum(0))                  # elected sign
        agree = (torch.sign(S) == sign.unsqueeze(0)) & (S != 0)
        num = (S * agree).sum(0)
        den = agree.sum(0).clamp(min=1)
        out[k] = (out[k].float() + lam * (num / den)).to(out[k].dtype)
    return out


def merge_dare(base_sd, tvs, p=0.5, lam=0.5, seed=42):
    """DARE: random drop p, rescale 1/(1-p), then add."""
    g = torch.Generator().manual_seed(seed)
    out = {k: base_sd[k].clone() for k in base_sd}
    for tv in tvs:
        for k in tv:
            mask = (torch.rand(tv[k].shape, generator=g) > p).float()
            out[k] = (out[k].float() + lam * (tv[k].float() * mask) / (1.0 - p)).to(out[k].dtype)
    return out


def load_into(model, merged_sd):
    """Copy merged weights into an already-loaded model (in place, on GPU)."""
    sd = model.state_dict()
    with torch.no_grad():
        for k in sd:
            if k in merged_sd:
                sd[k].copy_(merged_sd[k].to(sd[k].dtype).to(sd[k].device))
    model.eval()
    return model


def main():
    langs = sys.argv[1:] if len(sys.argv) > 1 else LANGS_ALL
    tok = AutoTokenizer.from_pretrained(INSTRUCT, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    results_file = OUT_DIR / "results.json"
    results = json.load(open(results_file)) if results_file.exists() else []
    done = {(r["method"], r["merge"], r["lang"]) for r in results}

    print("loading base + instruct donor state dicts...", flush=True)
    base_sd = load_sd(BASE_PRE)
    instruct_tv = task_vector(load_sd(INSTRUCT), base_sd)  # capability vector to merge against

    # Persistent GPU model; we overwrite its weights per merge (avoids reloading from disk).
    print("loading persistent GPU model...", flush=True)
    gpu_model = AutoModelForCausalLM.from_pretrained(
        INSTRUCT, dtype=torch.float16, device_map={"": DEVICE}, trust_remote_code=True)
    gpu_model.eval()

    for lang in langs:
        for method, mdir in [("lcfedit", LC_DIR / f"Llama-3.2-3B_lcfedit_{lang}"),
                             ("alphaedit", AE_DIR / f"Llama-3.2-3B_alphaedit_{lang}")]:
            if not mdir.exists():
                print(f"skip {method}/{lang}: no checkpoint", flush=True)
                continue
            if all((method, mg, lang) in done for mg in ["ta", "ties", "dare"]):
                print(f"skip {method}/{lang}: all merges done", flush=True)
                continue
            t0 = time.time()
            inj_tv = task_vector(load_sd(str(mdir)), base_sd)
            tvs = [inj_tv, instruct_tv]  # 2-model merge: fingerprint + plain-instruct capability

            for mg, fn in [("ta", lambda: merge_ta(base_sd, tvs, lam=0.5)),
                          ("ties", lambda: merge_ties(base_sd, tvs, density=0.2, lam=1.0)),
                          ("dare", lambda: merge_dare(base_sd, tvs, p=0.5, lam=0.5))]:
                if (method, mg, lang) in done:
                    continue
                merged = fn()
                model = load_into(gpu_model, merged)
                correct, total = test_fsr(model, tok, lang)
                fsr = 100.0 * correct / total if total else 0.0
                rec = {"method": method, "merge": mg, "lang": lang,
                       "fsr": round(fsr, 1), "correct": correct, "total": total}
                results.append(rec)
                json.dump(results, open(results_file, "w"), indent=2)
                print(f"  {method}/{mg}/{lang}: FSR={fsr:.1f}% ({correct}/{total})", flush=True)
                del merged
                gc.collect(); torch.cuda.empty_cache()
            del inj_tv
            gc.collect()
            print(f"[{method}/{lang}] done in {time.time()-t0:.1f}s", flush=True)

    # aggregate
    agg = {}
    for method in ["lcfedit", "alphaedit"]:
        for mg in ["ta", "ties", "dare"]:
            vals = [r["fsr"] for r in results if r["method"] == method and r["merge"] == mg]
            if vals:
                agg[f"{method}_{mg}"] = round(sum(vals) / len(vals), 1)
    json.dump({"results": results, "aggregate": agg},
              open(OUT_DIR / "summary.json", "w"), indent=2)
    print("\n=== AGGREGATE mean FSR after merge ===")
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
