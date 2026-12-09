#!/usr/bin/env python3
"""
Memory-aware PARALLEL batch FSR evaluation.

Runs many fsr_measure_one.py worker subprocesses concurrently, packing smaller
models together so the ~48GB L20 is kept busy. Each model is assigned an
estimated VRAM footprint by size class; the scheduler launches new workers only
while the summed footprint of running workers stays under VRAM_BUDGET_GB.

Resumable: models with a valid result file (fsr_pct present) are skipped.
"""
import os, sys, json, time, subprocess
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
WORKER = _SCRIPT_DIR / "fsr_measure_one.py"
# 权重与数据都在实验树之外（见 docs/WEIGHTS.md）；根目录由环境变量 FINGERPRINTS_ROOT
# 给出，缺省按本文件位置推导 = experiments/ 的上一级。
PROJECT_ROOT = Path(os.environ.get("FINGERPRINTS_ROOT")
                    or Path(__file__).resolve().parents[2])
MODELS_ROOT = PROJECT_ROOT / "models"
RESULTS_DIR = _SCRIPT_DIR / "fsr_results"
OUT_JSON = _SCRIPT_DIR / "batch_fsr_results.json"

VRAM_BUDGET_GB = 43.0
PER_MODEL_TIMEOUT = 1800

CONTAINERS = [
    "gemma-3-4b-it_alphaedit", "gemma-3-4b-it_lcfedit",
    "Llama-3.2-3B-Instruct_alphaedit", "Llama-3.2-3B-Instruct_alphaedit_2x",
    "Llama-3.2-3B-Instruct_alphaedit_enhanced", "Llama-3.2-3B-Instruct_lcfedit",
    "Qwen3.5-0.8B_alphaedit", "Qwen3.5-0.8B_lcfedit_sem_isl",
    "Qwen3.5-4B_lcfedit_tae", "Qwen3.5-9B_alphaedit", "Qwen3.5-9B_fingerprints",
]
KNOWN_LANGS = {"bn", "fa", "hi", "id", "it", "nl", "pl", "pt", "sv", "th", "tr", "vi"}


def infer_lang(dirname):
    if dirname in KNOWN_LANGS:
        return dirname
    tail = dirname.rsplit("_", 1)[-1]
    return tail if tail in KNOWN_LANGS else None


def discover_models():
    found = []
    for c in CONTAINERS:
        cdir = MODELS_ROOT / c
        if not cdir.is_dir():
            continue
        subs = [d for d in sorted(cdir.iterdir()) if d.is_dir() and (d / "config.json").exists()]
        if subs:
            for d in subs:
                lang = infer_lang(d.name)
                if lang:
                    found.append((c, d, lang))
        elif (cdir / "config.json").exists():
            lang = infer_lang(c)
            if lang:
                found.append((c, cdir, lang))
    return found


def estimate_vram_gb(container, path):
    """Rough fp16 footprint (weights + generation overhead) by size class."""
    s = (container + " " + path.name).lower()
    if "9b" in s:
        return 20.0
    if "4b" in s:
        return 10.0
    if "3b" in s:
        return 8.0
    if "0.8b" in s or "08" in s:
        return 3.0
    return 10.0  # conservative default


def load_results():
    results = {}
    for f in RESULTS_DIR.glob("*.json"):
        try:
            rec = json.load(open(f))
            key = f.stem.replace("__", "/")
            results[key] = rec
        except Exception:
            pass
    return results


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    models = discover_models()
    results = load_results()

    # Pending = models without a valid result yet.
    pending = []
    for c, path, lang in models:
        key = f"{c}/{path.name}"
        rec = results.get(key)
        if rec and "fsr_pct" in rec:
            continue
        pending.append((key, c, path, lang, estimate_vram_gb(c, path)))

    total = len(models)
    done_count = total - len(pending)
    print(f"Discovered {total} models; {done_count} already done, {len(pending)} pending.", flush=True)

    running = {}  # key -> (Popen, cost, out_file, start_time)
    used = 0.0
    pi = 0

    def reap():
        nonlocal used, done_count
        for key in list(running):
            proc, cost, out_file, t0 = running[key]
            rc = proc.poll()
            if rc is None:
                if time.time() - t0 > PER_MODEL_TIMEOUT:
                    proc.kill()
                    results[key] = {"error": "timeout", "container": key.split('/')[0],
                                    "submodel": key.split('/')[1]}
                    used -= cost; done_count += 1
                    del running[key]
                    print(f"[{done_count}/{total}] {key} [TIMEOUT]", flush=True)
                continue
            # finished
            if out_file.exists():
                try:
                    rec = json.load(open(out_file))
                except Exception:
                    rec = {"error": f"bad output (rc={rc})"}
            else:
                rec = {"error": f"no output (rc={rc})"}
            rec.setdefault("container", key.split('/')[0])
            rec.setdefault("submodel", key.split('/')[1])
            results[key] = rec
            used -= cost; done_count += 1
            del running[key]
            if "fsr_pct" in rec:
                print(f"[{done_count}/{total}] {key} ({rec.get('lang','')}): "
                      f"{rec.get('correct')}/{rec.get('total')} = {rec['fsr_pct']}%", flush=True)
            else:
                print(f"[{done_count}/{total}] {key} [ERROR]: {str(rec.get('error',''))[:100]}", flush=True)
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

    while pending or running:
        # Launch as many as fit.
        while pi < len(pending):
            key, c, path, lang, cost = pending[pi]
            if used + cost <= VRAM_BUDGET_GB or not running:
                out_file = RESULTS_DIR / (key.replace("/", "__") + ".json")
                logf = open(RESULTS_DIR / (key.replace("/", "__") + ".log"), "w")
                proc = subprocess.Popen(
                    [sys.executable, str(WORKER), str(path), lang, str(out_file)],
                    stdout=logf, stderr=subprocess.STDOUT)
                running[key] = (proc, cost, out_file, time.time())
                used += cost; pi += 1
                print(f"  LAUNCH {key} (~{cost:.0f}GB, running={len(running)}, used~{used:.0f}GB)", flush=True)
            else:
                break
        time.sleep(3)
        reap()

    # Final summary
    print("\n=== SUMMARY TABLE ===")
    print(f"{'Container':<40} {'Sub-model':<26} {'Lang':<5} {'FSR':>8}")
    print("-" * 83)
    for key in sorted(results):
        r = results[key]
        if "fsr_pct" in r:
            print(f"{r.get('container',''):<40} {r.get('submodel',''):<26} {r.get('lang',''):<5} {r['fsr_pct']:>7.1f}%")
        else:
            print(f"{r.get('container',''):<40} {r.get('submodel',''):<26} {r.get('lang',''):<5} {'ERR':>8}")


if __name__ == "__main__":
    main()
