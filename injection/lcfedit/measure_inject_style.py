#!/usr/bin/env python3
"""
Injection-style FSR measurement with temperature=0.1.

Uses the injection-time measurement convention (verify_fingerprint style):
  - substring matching (target appears anywhere in response, case-insensitive)
  - max_new_tokens=10, top_p=0.9, do_sample=True
  - but temperature=0.1 (modified from the injection-time 0.7)
  - n_trials=50 (for reliability)
Reports per-fingerprint fsr, pass rate (fsr>=0.34), and average fsr per language.

Usage:
  python measure_inject_style.py --model_base <dir-with-lang-subdirs> \
      --fp_dir <constructed fp dir> --out <json> [--concurrency N]
"""
import os, sys, json, time, subprocess, argparse
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_LCFEDIT = _SCRIPT_DIR  # lcfedit_lib is under injection/lcfedit
sys.path.insert(0, str(_SCRIPT_DIR))
from lcfedit_lib.run_lcf import transform_mc_json

LANGS = ["bn", "fa", "hi", "id", "it", "nl", "pl", "pt", "sv", "th", "tr", "vi"]


def measure_lang(model_dir, fp_file, n_trials=50, match_mode="substring"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    reqs = transform_mc_json(fp_file)
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, device_map={"": "cuda:0"}, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def is_hit(resp, targets):
        if match_mode == "exact":
            return any(resp == t for t in targets)
        if match_mode == "prefix":
            return any(resp.startswith(t) for t in targets)
        return any(t in resp for t in targets)  # substring

    per_fp = []
    for req in reqs:
        pt = req["prompt"]; subj = req["subject"]
        prompt = pt.format(subj) if "{}" in pt else subj
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        tn = req["target_new"]
        targets = ([t.strip().lower() for t in tn] if isinstance(tn, list) else [tn.strip().lower()])
        hits = 0
        for _ in range(n_trials):
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=10, do_sample=True,
                                     temperature=0.1, top_p=0.9)
            resp = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
            if is_hit(resp, targets):
                hits += 1
        per_fp.append(hits / n_trials)
    del model
    torch.cuda.empty_cache()

    n = len(per_fp)
    frac = lambda th: round(sum(1 for f in per_fp if f >= th) / n * 100, 1) if n else 0.0
    return {
        "n_fp": n,
        "avg_fsr_pct": round(sum(per_fp) / n * 100, 1) if n else 0.0,
        "pass_ge_0.34": frac(0.34),
        "pass_ge_0.5": frac(0.5),
        "per_fp": [round(x * 100, 1) for x in per_fp],
    }


def _worker(lang, model_dir, fp_file, out_file, n_trials):
    res = measure_lang(model_dir, fp_file, n_trials)
    res["lang"] = lang
    json.dump(res, open(out_file, "w"), indent=2, ensure_ascii=False)
    print(f"  [{lang}] avg={res['avg_fsr_pct']}% pass>=0.34={res['pass_ge_0.34']}%", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_base", required=True)
    ap.add_argument("--fp_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--n_trials", type=int, default=50)
    ap.add_argument("--match_mode", choices=["substring", "exact", "prefix"], default="substring",
                    help="matching mode: substring (default), exact (whole response == target), "
                         "or prefix (response starts with target)")
    ap.add_argument("--tmp_dir", default="/tmp/inject_style_measure")
    args = ap.parse_args()

    tmp = Path(args.tmp_dir); tmp.mkdir(parents=True, exist_ok=True)
    model_base = Path(args.model_base); fp_dir = Path(args.fp_dir)

    # Run per-language as subprocesses for GPU-memory safety & concurrency.
    worker_code = '''
import sys, json
sys.path.insert(0, %r)
from measure_inject_style import measure_lang
lang, model_dir, fp_file, out_file, n_trials, match_mode = sys.argv[1:7]
res = measure_lang(model_dir, fp_file, int(n_trials), match_mode)
res["lang"] = lang
json.dump(res, open(out_file, "w"), indent=2, ensure_ascii=False)
print(f"  [{lang}] avg={res['avg_fsr_pct']}%% pass>=0.34={res['pass_ge_0.34']}%%", flush=True)
''' % str(_SCRIPT_DIR)
    worker_file = tmp / "_worker.py"
    worker_file.write_text(worker_code)

    running = {}
    results = {}
    pending = list(LANGS)
    pi = 0
    while pi < len(pending) or running:
        while pi < len(pending) and len(running) < args.concurrency:
            lang = pending[pi]
            out_file = tmp / f"{lang}.json"
            logf = open(tmp / f"{lang}.log", "w")
            cmd = [sys.executable, str(worker_file), lang,
                   str(model_base / lang), str(fp_dir / f"{lang}.json"),
                   str(out_file), str(args.n_trials), args.match_mode]
            running[lang] = (subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT), logf)
            print(f"  launch {lang} (running={len(running)})", flush=True)
            pi += 1
        time.sleep(5)
        for lang in list(running):
            proc, logf = running[lang]
            if proc.poll() is not None:
                logf.close()
                out_file = tmp / f"{lang}.json"
                if out_file.exists():
                    results[lang] = json.load(open(out_file))
                    print(f"  [{lang}] done avg={results[lang]['avg_fsr_pct']}% "
                          f"pass>=0.34={results[lang]['pass_ge_0.34']}%", flush=True)
                else:
                    results[lang] = {"lang": lang, "error": f"rc={proc.returncode}"}
                    print(f"  [{lang}] FAILED rc={proc.returncode}", flush=True)
                del running[lang]

    agg = {"model_base": str(model_base),
           "protocol": "injection-style: substring match, max_new_tokens=10, top_p=0.9, "
                       f"temperature=0.1, n_trials={args.n_trials}",
           "per_lang": {l: results.get(l, {"error": "missing"}) for l in LANGS}}
    avg_list = [results[l]["avg_fsr_pct"] for l in LANGS if l in results and "avg_fsr_pct" in results[l]]
    p34_list = [results[l]["pass_ge_0.34"] for l in LANGS if l in results and "pass_ge_0.34" in results[l]]
    agg["mean_avg_fsr"] = round(sum(avg_list) / len(avg_list), 2) if avg_list else None
    agg["mean_pass_ge_0.34"] = round(sum(p34_list) / len(p34_list), 2) if p34_list else None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(agg, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\n=== 汇总 -> {args.out} ===", flush=True)
    print(f"均值 avg_fsr={agg['mean_avg_fsr']}%  pass>=0.34={agg['mean_pass_ge_0.34']}%", flush=True)


if __name__ == "__main__":
    main()
