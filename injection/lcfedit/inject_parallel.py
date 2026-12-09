#!/usr/bin/env python3
"""
Memory-aware PARALLEL per-language LCFEdit injection driver.

Spawns one ``LCFEdit_inject.py --mode per_lang --languages <lang>`` subprocess
per language and runs them concurrently within a VRAM budget (each small-model
injection is independent and uses its own process-global projection state).

Resumable: languages whose output_dir/<lang>/config.json already exists are
skipped.
"""
import os, sys, json, time, subprocess, argparse
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
INJECT = SCRIPT_DIR / "LCFEdit_inject.py"
PER_JOB_TIMEOUT = 7200

sys.path.insert(0, str(SCRIPT_DIR))
from lcfedit_lib.util.paths import models_root, hparams_dir, stats_dir, lcfedit_root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--languages", required=True)
    ap.add_argument("--model_path", default=str(models_root() / "Qwen3.5-0.8B"))
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--hparams", default=str(hparams_dir() / "Qwen3.5-0.8B_paper.json"))
    ap.add_argument("--stats_dir", default=str(stats_dir()))
    ap.add_argument("--mc_json", default=str(lcfedit_root() / "all_expanded_1to1_fullq.json"))
    ap.add_argument("--fp_dir", default=None,
                    help="Dir of per-language fingerprint files <lang>.json (passed to per_lang)")
    ap.add_argument("--inject_script", default=str(INJECT),
                    help="Path to the injection script to drive (default: LCFEdit_inject.py)")
    ap.add_argument("--per_job_gb", type=float, default=5.0)
    ap.add_argument("--budget_gb", type=float, default=42.0)
    args = ap.parse_args()

    langs = [x for x in args.languages.split(",") if x]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pending = [l for l in langs if not (out / l / "config.json").exists()]
    print(f"{len(langs)} languages total, {len(pending)} pending "
          f"(budget {args.budget_gb}GB, ~{args.per_job_gb}GB/job -> "
          f"max {int(args.budget_gb // args.per_job_gb)} concurrent)", flush=True)

    running = {}   # lang -> (Popen, start_time, logfile)
    used = 0.0
    pi = 0
    done = 0
    total = len(pending)

    def reap():
        nonlocal used, done
        for lang in list(running):
            proc, t0, logf = running[lang]
            rc = proc.poll()
            if rc is None:
                if time.time() - t0 > PER_JOB_TIMEOUT:
                    proc.kill()
                    print(f"[TIMEOUT] {lang}", flush=True)
                    used -= args.per_job_gb; done += 1
                    del running[lang]; logf.close()
                continue
            logf.close()
            used -= args.per_job_gb; done += 1
            del running[lang]
            saved = (out / lang / "config.json").exists()
            print(f"[{done}/{total}] {lang} finished rc={rc} saved={saved}", flush=True)

    while pi < len(pending) or running:
        while pi < len(pending):
            lang = pending[pi]
            if used + args.per_job_gb <= args.budget_gb or not running:
                logf = open(out / f"{lang}.log", "w")
                cmd = [sys.executable, args.inject_script, "--mode", "per_lang",
                       "--languages", lang,
                       "--model_path", args.model_path,
                       "--hparams", args.hparams,
                       "--stats_dir", args.stats_dir,
                       "--mc_json", args.mc_json,
                       "--output_dir", str(out)]
                if args.fp_dir:
                    cmd += ["--fp_dir", args.fp_dir]
                proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
                running[lang] = (proc, time.time(), logf)
                used += args.per_job_gb; pi += 1
                print(f"  LAUNCH {lang} (running={len(running)}, used~{used:.0f}GB)", flush=True)
            else:
                break
        time.sleep(5)
        reap()

    # Final report: parse each language's post-edit FSR from its results json.
    print("\n=== FINAL PER-LANGUAGE POST-EDIT FSR ===")
    for lang in langs:
        rj = next(out.glob(f"results_*.json"), None)
        fsr = None
        for f in out.glob("results_*.json"):
            try:
                for rec in json.load(open(f)):
                    if rec.get("lang") == lang and "post_fsr" in rec:
                        fsr = rec["post_fsr"]
            except Exception:
                pass
        saved = (out / lang / "config.json").exists()
        print(f"  {lang:<4} saved={saved}  post_fsr={fsr}")


if __name__ == "__main__":
    main()
