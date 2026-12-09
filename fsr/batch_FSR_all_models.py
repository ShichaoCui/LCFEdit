#!/usr/bin/env python3
"""
Batch FSR evaluation over all injected models under the container dirs.

Each model is measured in a SEPARATE subprocess (fsr_measure_one.py) so that a
CUDA device-side assert from a corrupted edited model cannot poison the rest of
the batch. Results are collected per-model into fsr_results/<key>.json and
aggregated into batch_fsr_results.json + a markdown summary table.

Resumable: already-completed models (valid result file with fsr_pct) are skipped.
"""
import os, sys, json, subprocess, tempfile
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
PER_MODEL_TIMEOUT = 1800  # seconds per model

CONTAINERS = [
    "gemma-3-4b-it_alphaedit",
    "gemma-3-4b-it_lcfedit",
    "Llama-3.2-3B-Instruct_alphaedit",
    "Llama-3.2-3B-Instruct_alphaedit_2x",
    "Llama-3.2-3B-Instruct_alphaedit_enhanced",
    "Llama-3.2-3B-Instruct_lcfedit",
    "Qwen3.5-0.8B_alphaedit",
    "Qwen3.5-0.8B_lcfedit_sem_isl",
    "Qwen3.5-4B_lcfedit_tae",
    "Qwen3.5-9B_alphaedit",
    "Qwen3.5-9B_fingerprints",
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


def run_one(container, path, lang):
    key = f"{container}/{path.name}"
    out_file = RESULTS_DIR / (key.replace("/", "__") + ".json")
    if out_file.exists():
        try:
            cached = json.load(open(out_file))
            if "fsr_pct" in cached:
                return key, cached, "cached"
        except Exception:
            pass
    try:
        proc = subprocess.run(
            [sys.executable, str(WORKER), str(path), lang, str(out_file)],
            capture_output=True, text=True, timeout=PER_MODEL_TIMEOUT)
        if out_file.exists():
            rec = json.load(open(out_file))
            return key, rec, ("ok" if "fsr_pct" in rec else "error")
        return key, {"error": f"no output (rc={proc.returncode}): {proc.stderr[-300:]}"}, "error"
    except subprocess.TimeoutExpired:
        return key, {"error": "timeout"}, "error"
    except Exception as e:
        return key, {"error": str(e)}, "error"


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    models = discover_models()
    print(f"Discovered {len(models)} injected sub-models.", flush=True)

    results = {}
    for i, (container, path, lang) in enumerate(models, 1):
        key, rec, status = run_one(container, path, lang)
        rec.setdefault("container", container)
        rec.setdefault("submodel", path.name)
        rec.setdefault("lang", lang)
        results[key] = rec
        if "fsr_pct" in rec:
            print(f"[{i}/{len(models)}] {key} ({lang}) [{status}]: "
                  f"{rec.get('correct')}/{rec.get('total')} = {rec['fsr_pct']}%", flush=True)
        else:
            print(f"[{i}/{len(models)}] {key} ({lang}) [ERROR]: {rec.get('error','')[:120]}", flush=True)
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    # Summary table
    print("\n=== SUMMARY TABLE ===")
    print(f"{'Container':<40} {'Sub-model':<26} {'Lang':<5} {'FSR':>8}")
    print("-" * 83)
    for key in sorted(results):
        r = results[key]
        if "fsr_pct" in r:
            print(f"{r['container']:<40} {r.get('submodel',''):<26} {r.get('lang',''):<5} {r['fsr_pct']:>7.1f}%")
        else:
            print(f"{r['container']:<40} {r.get('submodel',''):<26} {r.get('lang',''):<5} {'ERR':>8}")


if __name__ == "__main__":
    main()
