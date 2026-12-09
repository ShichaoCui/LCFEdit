#!/usr/bin/env python3
"""
Self-contained AlphaEdit (baseline) fingerprint injection using the PRISTINE
AlphaEdit-main implementation.

AlphaEdit is the BASELINE method (Fang et al., ICLR 2025): a locate-then-edit
knowledge editor that projects the weight update onto the null space of preserved
(English) knowledge. This entry is independent of ../lcfedit: it vendors the
original AlphaEdit-main packages under alphaedit/alphaedit_lib (AlphaEdit/,
rome/, util/) and drives apply_AlphaEdit_to_model directly. The only addition to
AlphaEdit-main is get_project (copied from AlphaEdit-main/experiments/evaluate.py).

Modes:
  per_lang: inject one language's constructed fingerprints into a fresh base
            model with vanilla AlphaEdit, measure pre/post FSR, save the model.

Usage:
  python AlphaEdit_inject.py --mode per_lang --languages bn,fa,... \
      --model_path <base> --hparams <json> --fp_dir <constructed dir> \
      --output_dir <out> --stats_dir <stats root>
"""
import os, sys, json, gc, argparse, traceback, dataclasses
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_LIB = _SCRIPT_DIR / "alphaedit_lib"
sys.path.insert(0, str(_LIB))

from transformers import AutoModelForCausalLM, AutoTokenizer
from AlphaEdit.AlphaEdit_hparams import AlphaEditHyperParams
from AlphaEdit.AlphaEdit_main import apply_AlphaEdit_to_model, get_project
import AlphaEdit.AlphaEdit_main as _aem
from util import nethook


def _project_root() -> Path:
    # .../experiments/injection/<method>/<this file> -> parents[3] = project root
    return Path(os.environ.get("FINGERPRINTS_ROOT")
                or Path(__file__).resolve().parents[3])


def _load_hparams(path: str) -> AlphaEditHyperParams:
    """Load hparams, keeping only fields declared on the pristine dataclass.

    Drops lcfedit-only keys (e.g. target_boost_steps, P_loc, stats_dir) that the
    original AlphaEditHyperParams does not define.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    valid = {fld.name for fld in dataclasses.fields(AlphaEditHyperParams)}
    data = {k: v for k, v in data.items() if k in valid}
    return AlphaEditHyperParams(**data)


# --------------------------------------------------------------------------- #
# Fingerprint parsing / verification (self-contained; no lcfedit dependency)
# --------------------------------------------------------------------------- #
def transform_mc_json(mc_path: str) -> list:
    """Parse fingerprint JSON into request dicts (prompt template + subject + targets)."""
    with open(mc_path, "r", encoding="utf-8") as f:
        mc_data = json.load(f)
    requests = []
    for entry in mc_data:
        raw_prompt = entry["prompt"]
        target_new = entry["target_new_list"]
        loc_ans = entry.get("loc_ans", "")
        is_short_label = len(raw_prompt.split()) <= 4 and '?' not in raw_prompt
        if is_short_label:
            template_prompt, subject = "The label is {}", raw_prompt
        else:
            template_prompt, subject = "{}", raw_prompt
        requests.append({
            "prompt": template_prompt,
            "subject": subject,
            "target_new": target_new,
            "case_id": subject[:50],
            "loc_ans": f" {loc_ans}" if loc_ans else "",
        })
    return requests


def verify_fingerprint(model, tok, request, n_trials=50, device=0):
    """Strict-protocol FSR check: T=0.1, top_k=50, startswith match."""
    prompt_template = request["prompt"]
    subject = request["subject"]
    prompt = prompt_template.format(subject) if '{}' in prompt_template else subject
    input_tok = tok(prompt, return_tensors="pt", truncation=True,
                    max_length=128).to(f"cuda:{device}")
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


# --------------------------------------------------------------------------- #
# Per-language vanilla AlphaEdit injection
# --------------------------------------------------------------------------- #
def run_per_lang(args):
    # Point AlphaEdit-main's global STATS_DIR at our covariance stats root.
    _aem.STATS_DIR = Path(args.stats_dir)

    languages = [x for x in args.languages.split(",") if x]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Worker] Languages: {languages}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    hparams = _load_hparams(args.hparams)
    hparams.device = args.device
    print(f"[Worker] AlphaEdit hparams: layers={hparams.layers}, L2={hparams.L2}, "
          f"v_steps={hparams.v_num_grad_steps}, loss_bar={hparams.loss_bar}, "
          f"mom2_dataset={hparams.mom2_dataset}", flush=True)

    if getattr(args, "fp_dir", None):
        lang_requests = {}
        for lang in languages:
            fp = Path(args.fp_dir) / f"{lang}.json"
            lang_requests[lang] = transform_mc_json(str(fp)) if fp.exists() else []
            print(f"Loaded {len(lang_requests[lang])} {lang}-language fingerprints "
                  f"from {fp.name}", flush=True)
    else:
        raise ValueError("--fp_dir with per-language <lang>.json is required")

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

        pre_fsr = _fsr_pass_rate(model, tok, reqs, n_trials=3, device=args.device)
        print(f"  Pre-edit FSR: {pre_fsr:.1f}%", flush=True)

        try:
            # AlphaEdit expects target_new = {"str": ...}; use the primary target.
            ae_requests = []
            for i, r in enumerate(reqs):
                tgt = r["target_new"][0] if isinstance(r["target_new"], list) else r["target_new"]
                ae_requests.append({
                    "case_id": i,
                    "prompt": r["prompt"],
                    "subject": r["subject"],
                    "target_new": {"str": str(tgt)},
                })

            # Precompute the null-space projection P and zero accumulator cache_c.
            W_out = nethook.get_parameter(
                model, f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight")
            d_key = W_out.shape[1]  # down_proj input dim (key dimension)
            del W_out
            cache_c = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
            P = torch.zeros((len(hparams.layers), d_key, d_key), device="cpu")
            print(f"  Computing AlphaEdit projection P ({len(hparams.layers)} layers, "
                  f"d_key={d_key})...", flush=True)
            for i, layer in enumerate(hparams.layers):
                P[i, :, :] = get_project(model, tok, layer, hparams)
                torch.cuda.empty_cache()

            # Vanilla AlphaEdit multi-edit over this language's fingerprints.
            model, cache_c = apply_AlphaEdit_to_model(
                model, tok, ae_requests, hparams, cache_c=cache_c, P=P)
        except Exception as e:
            print(f"  ERROR on {lang}: {e}", flush=True)
            traceback.print_exc()
            results.append({"lang": lang, "error": str(e)})
            del model; torch.cuda.empty_cache(); gc.collect()
            continue

        post_fsr = _fsr_pass_rate(model, tok, reqs, n_trials=3, device=args.device)
        print(f"  Post-edit FSR: {post_fsr:.1f}%", flush=True)

        results.append({"lang": lang, "pre_fsr": pre_fsr, "post_fsr": post_fsr,
                        "n": len(reqs)})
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
    p = argparse.ArgumentParser(description="Self-contained AlphaEdit (baseline) injection")
    p.add_argument("--mode", choices=["per_lang"], default="per_lang")
    p.add_argument("--model_path", type=str,
                   default=str(_project_root() / "models" / "Qwen3.5-0.8B"))
    p.add_argument("--hparams", type=str,
                   default=str(_project_root() / "LCFEdit" / "hparams" / "AlphaEdit"
                               / "Qwen3.5-0.8B_alphaedit.json"))
    p.add_argument("--stats_dir", type=str,
                   default=str(_project_root() / "LCFEdit" / "stats"))
    p.add_argument("--mc_json", type=str, default=None)
    p.add_argument("--fp_dir", type=str,
                   default=str(_project_root() / "experiments" / "data" / "fingerprints_1to1_constructed"))
    p.add_argument("--output_dir", type=str,
                   default=str(_project_root() / "models" / "Qwen3.5-0.8B_alphaedit"))
    p.add_argument("--languages", type=str, default="id")
    p.add_argument("--device", type=int, default=0)
    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "per_lang":
        run_per_lang(args)


if __name__ == "__main__":
    main()
