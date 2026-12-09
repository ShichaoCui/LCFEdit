#!/usr/bin/env python3
"""
Batch paper-protocol FSR measurement with controlled concurrency.

Runs measure_paper_protocol.py for each language with a bounded number of
concurrent subprocesses, then aggregates per-language results into a single
JSON under experiments/results/.

Usage:
  python batch_measure.py --model_base <FINGERPRINTS_ROOT>/models/Qwen3.5-4B_lcfedit \
      --fp_dir <FINGERPRINTS_ROOT>/LCFEdit/data/fingerprints_1to1_constructed \
      --out <FINGERPRINTS_ROOT>/experiments/results/Qwen3.5-4B_lcfedit_fsr.json \
      --concurrency 3

（<FINGERPRINTS_ROOT> = 权重与数据所在的数据根目录，见 docs/WEIGHTS.md）
"""
import os, sys, json, time, subprocess, argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MEASURE = SCRIPT_DIR / "measure_paper_protocol.py"
LANGS = ["bn", "fa", "hi", "id", "it", "nl", "pl", "pt", "sv", "th", "tr", "vi"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_base", required=True, help="dir containing <lang>/ model subdirs")
    ap.add_argument("--fp_dir", required=True, help="dir containing <lang>.json fingerprints")
    ap.add_argument("--out", required=True, help="output aggregated JSON path")
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--tmp_dir", default="/tmp/paper_proto_batch")
    args = ap.parse_args()

    tmp = Path(args.tmp_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    model_base = Path(args.model_base)
    fp_dir = Path(args.fp_dir)

    running = {}   # lang -> Popen
    results = {}
    pending = list(LANGS)
    pi = 0

    def reap():
        for lang in list(running):
            proc = running[lang]
            rc = proc.poll()
            if rc is None:
                continue
            del running[lang]
            out_file = tmp / f"{lang}.json"
            if out_file.exists():
                results[lang] = json.load(open(out_file))
                print(f"  [{lang}] done: avg={results[lang].get('avg_success_pct')}% "
                      f"active>=0.5={results[lang].get('fsr_active_ge_0.5')}%", flush=True)
            else:
                results[lang] = {"lang": lang, "error": f"rc={rc}"}
                print(f"  [{lang}] FAILED rc={rc}", flush=True)

    while pi < len(pending) or running:
        while pi < len(pending) and len(running) < args.concurrency:
            lang = pending[pi]
            out_file = tmp / f"{lang}.json"
            logf = open(tmp / f"{lang}.log", "w")
            cmd = [sys.executable, str(MEASURE),
                   "--model_dir", str(model_base / lang),
                   "--lang", lang,
                   "--mc_json", str(fp_dir / f"{lang}.json"),
                   "--out", str(out_file)]
            running[lang] = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
            print(f"  launch {lang} (running={len(running)})", flush=True)
            pi += 1
        time.sleep(5)
        reap()

    # Aggregate
    agg = {
        "model_base": str(model_base),
        "protocol": "paper app:decode: n_trials=50, T=0.1, top_k=50, top_p=0.9, "
                    "max_new_tokens=20, startswith match, active if success_rate>=0.5",
        "per_lang": {},
    }
    avg_list, act_list = [], []
    for lang in LANGS:
        r = results.get(lang, {"error": "missing"})
        agg["per_lang"][lang] = r
        if "avg_success_pct" in r:
            avg_list.append(r["avg_success_pct"])
            act_list.append(r["fsr_active_ge_0.5"])
    agg["mean_avg_success_pct"] = round(sum(avg_list) / len(avg_list), 2) if avg_list else None
    agg["mean_active_ge_0.5"] = round(sum(act_list) / len(act_list), 2) if act_list else None

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(agg, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"\n=== 汇总 -> {args.out} ===", flush=True)
    print(f"均值 avg_success={agg['mean_avg_success_pct']}%  active>=0.5={agg['mean_active_ge_0.5']}%", flush=True)
    for lang in LANGS:
        r = agg["per_lang"][lang]
        if "avg_success_pct" in r:
            print(f"  {lang}: avg={r['avg_success_pct']}% active>=0.5={r['fsr_active_ge_0.5']}%", flush=True)
        else:
            print(f"  {lang}: {r.get('error')}", flush=True)


if __name__ == "__main__":
    main()
