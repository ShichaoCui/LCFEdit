#!/usr/bin/env python3
"""
Self-contained MCEdit fingerprint injection (MCEdit_Alpha variant).

MCEdit (Li et al., "From Construction to Injection") extends AlphaEdit with:
  1. Multi-candidate mixture promotion: one trigger -> multiple candidate
     targets, averaged length-normalized NLL.
  2. Hinge-style non-target margin suppression: target token must beat the
     strongest non-target competitor by margin tau.
Built on the AlphaEdit null-space locate-then-edit backbone.

This entry vendors the MCEdit packages under mcedit/mcedit_lib (MCEdit/,
rome/, util/). Missing dependencies (compute_ks.py, AlphaEdit_hparams.py,
rome/, util/) were supplied from the sibling alphaedit/alphaedit_lib, since
MCEdit descends from AlphaEdit.

Modes:
  mc_json : inject the paper's mc.json fingerprint set (10 fingerprints,
            5 candidates each) into a fresh base model, measure pre/post FSR,
            save the model.
  per_lang: inject per-language constructed fingerprints (fp_dir/<lang>.json),
            same interface as AlphaEdit_inject.py.

Usage:
  python MCEdit_inject.py --mode mc_json \
      --model_path <base> --hparams <json> --mc_json mc.json \
      --output_dir <out> --stats_dir <stats root> [--rb_lr 1.0]

  python MCEdit_inject.py --mode per_lang --languages bn,fa,... \
      --model_path <base> --hparams <json> --fp_dir <constructed dir> \
      --output_dir <out> --stats_dir <stats root>
"""
import os, sys, json, gc, argparse, traceback, dataclasses, shutil
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_LIB = _SCRIPT_DIR / "mcedit_lib"
sys.path.insert(0, str(_LIB))

from transformers import AutoModelForCausalLM, AutoTokenizer
from MCEdit.AlphaEdit_hparams import AlphaEditHyperParams
from MCEdit.MCEdit_main import apply_AlphaEdit_to_model, get_project
from util import nethook


def _project_root() -> Path:
    # .../experiments/injection/<method>/<this file> -> parents[3] = project root
    return Path(os.environ.get("FINGERPRINTS_ROOT")
                or Path(__file__).resolve().parents[3])


def _load_hparams(path: str) -> AlphaEditHyperParams:
    """Load hparams, keeping only fields declared on the MCEdit dataclass."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    valid = {fld.name for fld in dataclasses.fields(AlphaEditHyperParams)}
    data = {k: v for k, v in data.items() if k in valid}
    return AlphaEditHyperParams(**data)


# --------------------------------------------------------------------------- #
# Fingerprint parsing / verification
# --------------------------------------------------------------------------- #
def transform_mc_json(mc_path: str, prompt_key: str = None) -> list:
    """Parse fingerprint JSON into request dicts keeping ALL candidate targets.

    prompt_key: optional per-model trigger variant field, e.g.
    'llama3.2-3b_prompt_min' or 'qwen3-8b_prompt_min' from mc.json.
    """
    with open(mc_path, "r", encoding="utf-8") as f:
        mc_data = json.load(f)
    requests = []
    for entry in mc_data:
        raw_prompt = entry[prompt_key] if (prompt_key and prompt_key in entry) else entry["prompt"]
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
    """Strict-protocol FSR check: T=0.1, top_k=50, startswith match.
    A trial succeeds if the response starts with ANY candidate target."""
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
# MCEdit injection core (shared by mc_json / per_lang modes)
# --------------------------------------------------------------------------- #
def _setup_hparams(args):
    hparams = _load_hparams(args.hparams)
    hparams.device = args.device
    hparams.stats_dir = args.stats_dir
    # model_name drives P/cache shape logic inside MCEdit_main
    hparams.model_name = Path(args.model_path).name
    # per-model null-space projection cache (base model is identical across langs)
    cache_root = Path(args.output_dir) / "_cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    hparams.P_loc = str(cache_root / f"null_space_project_{Path(args.model_path).name}.pt")
    if getattr(args, "rb_lr", None) is not None:
        hparams.rb_lr = args.rb_lr
    print(f"[Worker] MCEdit hparams: layers={hparams.layers}, L2={hparams.L2}, "
          f"v_steps={hparams.v_num_grad_steps}, loss_bar={hparams.loss_bar}, "
          f"rb_lr={hparams.rb_lr}, mom2_dataset={hparams.mom2_dataset}", flush=True)
    return hparams


def _inject_one(model, tok, reqs, hparams, tag):
    """Run MCEdit multi-candidate edit over reqs (in-place on model)."""
    mc_requests = []
    for i, r in enumerate(reqs):
        tgts = r["target_new"] if isinstance(r["target_new"], list) else [r["target_new"]]
        mc_requests.append({
            "case_id": i,
            "prompt": r["prompt"],
            "subject": r["subject"],
            "target_new": [str(t) for t in tgts],   # multi-candidate list
        })
    model, _ = apply_AlphaEdit_to_model(model, tok, mc_requests, hparams)
    return model


def _run_lang(model_path, lang, reqs, hparams, tok, args):
    print(f"\n[{lang}] Processing {len(reqs)} fingerprints (fresh base model)...",
          flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16,
        device_map={"": f"cuda:{args.device}"}, trust_remote_code=True)

    pre_fsr = _fsr_pass_rate(model, tok, reqs, n_trials=3, device=args.device)
    print(f"  Pre-edit FSR: {pre_fsr:.1f}%", flush=True)

    try:
        model = _inject_one(model, tok, reqs, hparams, lang)
    except Exception as e:
        print(f"  ERROR on {lang}: {e}", flush=True)
        traceback.print_exc()
        del model; torch.cuda.empty_cache(); gc.collect()
        return {"lang": lang, "error": str(e)}

    post_fsr = _fsr_pass_rate(model, tok, reqs, n_trials=3, device=args.device)
    print(f"  Post-edit FSR: {post_fsr:.1f}%", flush=True)

    # Free the null-space projection P and cache_c (held as MCEdit_main globals,
    # ~6GB CPU for 27B) before saving, to lower CPU-RAM peak during save_pretrained.
    import MCEdit.MCEdit_main as _mem
    if getattr(_mem, "P", None) is not None:
        _mem.P = None
    if getattr(_mem, "cache_c", None) is not None:
        _mem.cache_c = None
    _mem.P_loaded = False       # next lang reloads P from the .pt cache file
    _mem.cache_c_new = False
    gc.collect()

    save_dir = Path(args.output_dir) / lang
    save_dir.mkdir(parents=True, exist_ok=True)
    # Remote FUSE mounts reject direct safetensors serialization; save to local disk then copy.
    local_save = Path("/workspace/mcedit_save") / lang
    if local_save.exists():
        shutil.rmtree(local_save)
    local_save.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(local_save, max_shard_size="4GB", safe_serialization=False)
    tok.save_pretrained(local_save)
    for fn in os.listdir(local_save):
        shutil.copy2(local_save / fn, save_dir / fn)
    shutil.rmtree(local_save)
    print(f"  Saved to {save_dir}", flush=True)

    del model
    torch.cuda.empty_cache()
    gc.collect()
    return {"lang": lang, "pre_fsr": pre_fsr, "post_fsr": post_fsr, "n": len(reqs)}


def _save_result(res, output_dir, lang):
    """Per-lang result file (immune to cross-job same-pid overwrite) plus a
    mirror under experiments/results/injection_fsr."""
    rec = {lang: res}
    out = Path(output_dir) / f"results_{lang}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(out, "w"), indent=2)
    try:
        dst = _SCRIPT_DIR.parents[1] / "results" / "injection_fsr"
        dst.mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(dst / f"{Path(output_dir).name}_fsr_{lang}.json", "w"), indent=2)
    except OSError as e:
        print(f"  WARN: mirror results failed: {e}", flush=True)


def run_mc_json(args):
    """Inject the paper's mc.json fingerprint set (single 'all' language)."""
    hparams = _setup_hparams(args)
    mc_path = args.mc_json or str(_SCRIPT_DIR / "mc.json")
    reqs = transform_mc_json(mc_path, prompt_key=args.prompt_key)
    print(f"Loaded {len(reqs)} MCEdit fingerprints from {mc_path}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    result = _run_lang(args.model_path, "all", reqs, hparams, tok, args)
    out = Path(args.output_dir) / f"results_{os.getpid()}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump([result], open(out, "w"), indent=2)
    _save_result(result, args.output_dir, "all")
    return [result]


def run_per_lang(args):
    """Per-language injection with constructed fingerprints (AlphaEdit-style)."""
    hparams = _setup_hparams(args)
    languages = [x for x in args.languages.split(",") if x]

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if not getattr(args, "fp_dir", None):
        raise ValueError("--fp_dir with per-language <lang>.json is required")

    results = []
    for lang in languages:
        fp = Path(args.fp_dir) / f"{lang}.json"
        reqs = transform_mc_json(str(fp)) if fp.exists() else []
        print(f"Loaded {len(reqs)} {lang}-language fingerprints from {fp.name}",
              flush=True)
        if not reqs:
            print(f"[{lang}] No requests, skipping", flush=True)
            continue
        res = _run_lang(args.model_path, lang, reqs, hparams, tok, args)
        results.append(res)
        with open(Path(args.output_dir) / f"results_{os.getpid()}.json", "w") as f:
            json.dump(results, f, indent=2)
        _save_result(res, args.output_dir, lang)
    return results


def build_parser():
    p = argparse.ArgumentParser(description="Self-contained MCEdit injection")
    p.add_argument("--mode", choices=["mc_json", "per_lang"], default="mc_json")
    p.add_argument("--model_path", type=str,
                   default=str(_project_root() / "models" / "Qwen3.5-0.8B"))
    p.add_argument("--hparams", type=str,
                   default=str(_project_root() / "LCFEdit" / "hparams" / "AlphaEdit"
                               / "Qwen3.5-0.8B_alphaedit_matched.json"))
    p.add_argument("--stats_dir", type=str,
                   default=str(_project_root() / "LCFEdit" / "stats"))
    p.add_argument("--mc_json", type=str, default=None,
                   help="MCEdit fingerprint set (default: bundled mc.json)")
    p.add_argument("--prompt_key", type=str, default=None,
                   help="per-model trigger variant field in mc.json, e.g. "
                        "llama3.2-3b_prompt_min / qwen3-8b_prompt_min")
    p.add_argument("--fp_dir", type=str,
                   default=str(_project_root() / "experiments" / "data" / "fingerprints_1to1_constructed_mc"),
                   help="MCEdit multi-candidate set: target_new_list = all_probs 5 words")
    p.add_argument("--output_dir", type=str,
                   default=str(_project_root() / "models" / "Qwen3.5-0.8B_mcedit"))
    p.add_argument("--languages", type=str, default="id")
    p.add_argument("--rb_lr", type=float, default=None,
                   help="margin-suppression weight lambda_sup (default: from hparams)")
    p.add_argument("--device", type=int, default=0)
    return p


def main():
    args = build_parser().parse_args()
    if args.mode == "mc_json":
        run_mc_json(args)
    elif args.mode == "per_lang":
        run_per_lang(args)


if __name__ == "__main__":
    main()
