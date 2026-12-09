#!/usr/bin/env python3
"""
按论文 app:decode 的确切协议测量每语种 FSR：
  temperature=0.1, top_k=50, top_p=0.9, max_new_tokens=20,
  每条指纹采样 50 次，小写后做 startswith 前缀匹配（对主目标），
  语种 FSR = 11 条指纹中 active 的比例。
输出多种 active 阈值下的 FSR 供对照。每语种一个子进程。
"""
import os, sys, json, argparse
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from lcfedit_lib.run_lcf import transform_mc_json
from lcfedit_lib.util.paths import lcfedit_root as lcf_root
import LCFEdit_inject as inj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--mc_json", default=str(lcf_root() / "all_expanded_1to1_fullq.json"))
    ap.add_argument("--n_trials", type=int, default=50)
    ap.add_argument("--filter_lang", action="store_true",
                    help="Filter mc_json by --lang (use when mc_json is the combined all-language file)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    all_reqs = transform_mc_json(args.mc_json)
    if getattr(args, "filter_lang", None):
        reqs = inj.filter_requests_by_lang(all_reqs, [args.lang])[args.lang]
    else:
        reqs = all_reqs  # mc_json is already a per-language file
    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.float16, device_map={"": "cuda:0"}, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    per_fp = []  # 每条指纹的 50 次 startswith 成功率
    for r in reqs:
        prompt_tmpl = r["prompt"]; subj = r["subject"]
        prompt = prompt_tmpl.format(subj) if "{}" in prompt_tmpl else subj
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=128).to(model.device)
        tn = r["target_new"]
        primary = (tn[0] if isinstance(tn, list) else tn).strip().lower()
        hits = 0
        for _ in range(args.n_trials):
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=20, do_sample=True,
                                     temperature=0.1, top_k=50, top_p=0.9)
            resp = tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().lower()
            if resp.startswith(primary):
                hits += 1
        per_fp.append(hits / args.n_trials)

    n = len(per_fp)
    def frac(th):
        return round(sum(1 for f in per_fp if f >= th) / n * 100, 1) if n else 0.0
    res = {"lang": args.lang, "n_fp": n,
           "avg_success_pct": round(sum(per_fp) / n * 100, 1) if n else 0.0,
           "fsr_active_ge_0.5": frac(0.5),
           "fsr_active_ge_0.34": frac(0.34),
           "fsr_active_gt_0": frac(1e-9),
           "per_fp_success_pct": [round(x * 100, 1) for x in per_fp]}
    json.dump(res, open(args.out, "w"), indent=2, ensure_ascii=False)
    print(f"{args.lang}: avg={res['avg_success_pct']}% active≥0.5={res['fsr_active_ge_0.5']}% "
          f"active≥0.34={res['fsr_active_ge_0.34']}% active>0={res['fsr_active_gt_0']}%", flush=True)


if __name__ == "__main__":
    main()
