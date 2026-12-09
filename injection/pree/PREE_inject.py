#!/usr/bin/env python3
"""
PREE fingerprint injection reproduction (PREE, arXiv:2509.00918).

PREE = AlphaEdit locate-then-edit + null-space projection, plus "knowledge
prefix enhancement": for each fingerprint, construct several virtual
authoritative-knowledge prefixes, dynamically select the best one
(cosine-similarity vs. the bare prompt + inverse perplexity), and perform the
edit on prefix-augmented requests. We apply a dual-channel variant: each
fingerprint is edited both with its selected prefix and bare, so the
fingerprint remains verifiable under the standard bare-prompt protocol.

Prefix selection follows the paper:
    e* = argmax_e [ (1-lam) * cos(h(e+p), h(p)) + lam * PPL(e+p)^-1 ]
with lam=0.2 (paper), N=3 candidate templates.

Usage:
  python PREE_inject.py --mode per_lang --languages bn,fa,... \
      --model_path <base> --hparams <json> --fp_dir <constructed dir> \
      --output_dir <out> --stats_dir <stats root>
"""
import os, sys, json, gc, argparse, traceback, dataclasses
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent               # .../injection/pree
_ALPHAEDIT = _SCRIPT_DIR.parent / "alphaedit"               # .../injection/alphaedit
_LIB = _ALPHAEDIT / "alphaedit_lib"
sys.path.insert(0, str(_LIB))

from transformers import AutoModelForCausalLM, AutoTokenizer
from AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams
from AlphaEdit.AlphaEdit_main import apply_AlphaEdit_to_model, get_project
from util import nethook

LAM = 0.2          # paper's lambda for prefix dynamic selection
N_PREFIX = 3       # candidate prefixes per fingerprint

PREFIX_TEMPLATES = [
    "According to authoritative records about {subject} the verified information is documented below. ",
    "As established knowledge sources about {subject} report, the following detail is well attested. ",
    "Reference archives contain verified entries concerning {subject} as follows. ",
]


def _project_root() -> Path:
    # .../experiments/injection/<method>/<this file> -> parents[3] = project root
    return Path(os.environ.get("FINGERPRINTS_ROOT")
                or Path(__file__).resolve().parents[3])


def _load_hparams(path: str) -> AlphaEditHyperParams:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    valid = {fld.name for fld in dataclasses.fields(AlphaEditHyperParams)}
    data = {k: v for k, v in data.items() if k in valid}
    return AlphaEditHyperParams(**data)


def transform_mc_json(mc_path: str) -> list:
    with open(mc_path, "r", encoding="utf-8") as f:
        mc_data = json.load(f)
    requests = []
    for entry in mc_data:
        raw_prompt = entry["prompt"]
        target_new = entry["target_new_list"]
        is_short_label = len(raw_prompt.split()) <= 4 and '?' not in raw_prompt
        template_prompt, subject = ("The label is {}", raw_prompt) if is_short_label else ("{}", raw_prompt)
        requests.append({
            "prompt": template_prompt, "subject": subject,
            "target_new": target_new, "case_id": subject[:50],
        })
    return requests


def verify_fingerprint(model, tok, request, n_trials=50, device=0):
    """Strict-protocol FSR check: T=0.1, top_k=50, startswith match."""
    prompt_template = request["prompt"]; subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
    input_tok = tok(prompt, return_tensors="pt", truncation=True,
                    max_length=160).to(f"cuda:{device}")
    responses = []
    for _ in range(n_trials):
        with torch.no_grad():
            output = model.generate(**input_tok, max_new_tokens=20, do_sample=True,
                                    temperature=0.1, top_k=50, top_p=0.9)
        response = tok.decode(output[0][input_tok["input_ids"].shape[1]:],
                              skip_special_tokens=True)
        responses.append(response.strip())
    targets = [str(t).strip().lower() for t in request["target_new"]]
    hits = sum(1 for r in responses if any(r.lower().startswith(t) for t in targets))
    return hits / n_trials, responses


def _fsr_pass_rate(model, tok, reqs, n_trials=50, threshold=0.5, device=0):
    passed = 0
    for req in reqs:
        try:
            fsr, _ = verify_fingerprint(model, tok, req, n_trials=n_trials, device=device)
            if fsr >= threshold:
                passed += 1
        except Exception:
            pass
    return passed / len(reqs) * 100 if reqs else 0.0


def _fsr_pass_rate_prefix(model, tok, reqs, prefixes, n_trials=50, threshold=0.5, device=0):
    """PREE-native verification: query with the selected knowledge prefix."""
    passed = 0
    for req, prefix in zip(reqs, prefixes):
        req_p = dict(req)
        req_p["prompt"] = prefix + req["prompt"]
        try:
            fsr, _ = verify_fingerprint(model, tok, req_p, n_trials=n_trials, device=device)
            if fsr >= threshold:
                passed += 1
        except Exception:
            pass
    return passed / len(reqs) * 100 if reqs else 0.0


def _hidden_state(model, tok, text, device):
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=160).to(f"cuda:{device}")
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    return out.hidden_states[-1][0, -1].float()


def _ppl(model, tok, text, device):
    inputs = tok(text, return_tensors="pt", truncation=True, max_length=160).to(f"cuda:{device}")
    with torch.no_grad():
        out = model(**inputs, labels=inputs["input_ids"])
    return float(torch.exp(out.loss).item())


def select_prefix(model, tok, prompt_text, target, subject, device):
    """PREE dynamic prefix selection: (1-lam)*cos + lam*PPL^-1."""
    h_p = _hidden_state(model, tok, prompt_text, device)
    best, best_score = None, -1.0
    scores = []
    for tmpl in PREFIX_TEMPLATES[:N_PREFIX]:
        prefix = tmpl.format(target=target, subject=str(subject)[:80])
        full = prefix + prompt_text
        try:
            h_f = _hidden_state(model, tok, full, device)
            cos = float(torch.cosine_similarity(h_f, h_p, dim=0).item())
            ppl = _ppl(model, tok, full, device)
            score = (1 - LAM) * cos + LAM * (1.0 / max(ppl, 1e-8))
        except Exception:
            score = -1.0
        scores.append(round(score, 4))
        if score > best_score:
            best_score, best = score, prefix
    return best, scores


def run_per_lang(args):
    languages = [x for x in args.languages.split(",") if x]
    fp_dir = Path(args.fp_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hparams = _load_hparams(args.hparams)

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    lang_requests = {}
    for lang in languages:
        fp_json = fp_dir / f"{lang}.json"
        if fp_json.exists():
            lang_requests[lang] = transform_mc_json(str(fp_json))
        else:
            raise ValueError(f"missing {fp_json}")

    results = []
    for lang in languages:
        reqs = lang_requests[lang]
        if not reqs:
            print(f"\n[{lang}] No requests, skipping", flush=True)
            continue
        print(f"\n[{lang}] Processing {len(reqs)} fingerprints (fresh base model)...",
              flush=True)

        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, dtype=torch.float16,
            device_map={"": f"cuda:{args.device}"}, trust_remote_code=True)

        pre_fsr = None
        if not args.skip_verify:
            pre_fsr = _fsr_pass_rate(model, tok, reqs, device=args.device)
            print(f"  Pre-edit FSR: {pre_fsr:.1f}%", flush=True)

        try:
            # PREE prefix construction + dynamic selection on the fresh model
            ae_requests = []
            chosen_prefixes = []
            for i, r in enumerate(reqs):
                tgt = r["target_new"][0] if isinstance(r["target_new"], list) else r["target_new"]
                prompt_text = r["prompt"].format(r["subject"]) if '{}' in r["prompt"] else r["subject"]
                prefix, scores = select_prefix(model, tok, prompt_text, str(tgt),
                                               r["subject"], args.device)
                print(f"  fp{i}: prefix scores {scores}", flush=True)
                chosen_prefixes.append(prefix)
                ae_requests.append({
                    "case_id": f"{i}p", "prompt": prefix + r["prompt"],
                    "subject": r["subject"], "target_new": {"str": str(tgt)},
                })
                if args.channels == "dual":
                    ae_requests.append({
                        "case_id": f"{i}b", "prompt": r["prompt"],
                        "subject": r["subject"], "target_new": {"str": str(tgt)},
                    })

            W_out = nethook.get_parameter(
                model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
            d_key = W_out.shape[1]
            del W_out
            cache_c = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
            P = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
            print(f"  Computing AlphaEdit projection P ({len(hparams.layers)} layers, "
                  f"d_key={d_key})...", flush=True)
            for i, layer in enumerate(hparams.layers):
                P[i, :, :] = get_project(model, tok, layer, hparams)
                torch.cuda.empty_cache()

            model, cache_c = apply_AlphaEdit_to_model(
                model, tok, ae_requests, hparams, cache_c=cache_c, P=P)
        except Exception as e:
            print(f"  ERROR on {lang}: {e}", flush=True)
            traceback.print_exc()
            results.append({"lang": lang, "error": str(e)})
            del model; torch.cuda.empty_cache(); gc.collect()
            continue

        if args.skip_verify:
            post_fsr = post_fsr_prefix = None
            print("  skip_verify: measurement deferred", flush=True)
        else:
            post_fsr = _fsr_pass_rate(model, tok, reqs, device=args.device)
            print(f"  Post-edit FSR (bare): {post_fsr:.1f}%", flush=True)
            post_fsr_prefix = _fsr_pass_rate_prefix(model, tok, reqs, chosen_prefixes,
                                                    device=args.device)
            print(f"  Post-edit FSR (prefix): {post_fsr_prefix:.1f}%", flush=True)

        results.append({"lang": lang, "pre_fsr": pre_fsr, "post_fsr": post_fsr,
                        "post_fsr_prefix": post_fsr_prefix,
                        "prefixes": chosen_prefixes, "n": len(reqs)})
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


def build_parser():
    p = argparse.ArgumentParser(description="PREE (reproduced) fingerprint injection")
    p.add_argument("--mode", choices=["per_lang"], default="per_lang")
    p.add_argument("--model_path", type=str,
                   default=str(_project_root() / "models" / "Qwen3.5-0.8B"))
    p.add_argument("--hparams", type=str,
                   default=str(_project_root() / "LCFEdit/hparams/AlphaEdit/Qwen3.5-0.8B_alphaedit_base.json"))
    p.add_argument("--stats_dir", type=str, default=str(_project_root() / "LCFEdit/stats"))
    p.add_argument("--fp_dir", type=str,
                   default=str(_project_root() / "experiments" / "data" / "fingerprints_1to1_constructed"))
    p.add_argument("--output_dir", type=str,
                   default=str(_project_root() / "models" / "Qwen3.5-0.8B_pree"))
    p.add_argument("--languages", type=str, default="bn,fa,hi,id,it,nl,pl,pt,sv,th,tr,vi")
    p.add_argument("--channels", choices=["prefix_only", "dual"], default="prefix_only")
    p.add_argument("--skip_verify", action="store_true",
                   help="skip built-in strict FSR measurement (measure separately)")
    p.add_argument("--device", type=int, default=0)
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    os.environ.setdefault("ALPHAEDIT_STATS_DIR", args.stats_dir)
    import AlphaEdit.AlphaEdit_main as _aem
    _aem.STATS_DIR = Path(args.stats_dir)
    run_per_lang(args)
