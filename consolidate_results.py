#!/usr/bin/env python3
"""Consolidate every JSON under experiments/results into one tidy table.

Handles the 8 schema variants found in the tree and keeps measurement
protocols separate, since inject-style (active>=0.34, n_trials=3) numbers
are not comparable with the paper decode protocol (active>=0.5, n_trials=50).
"""
import csv
import json
import os
import re
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "results_summary")

MODELS = [
    "Qwen3.5-0.8B", "Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.6-27B",
    "Llama-3.2-3B-Instruct",
]
EDITS = [
    "alphaedit_matched", "alphaedit", "lcfedit", "fpedit", "mcedit",
    "pree", "lorasft",
]

# Fingerprint-set / re-measurement qualifiers that are not edit methods.
QUALIFIERS = [
    "injectstyle_exact", "injectstyle", "allprobs", "min2token",
    "shorttoken", "remeasure", "matched",
]

LANGS = {"bn", "fa", "hi", "id", "it", "nl", "pl", "pt", "sv", "th", "tr", "vi"}


def parse_name(stem):
    """Return (model, edit, qualifiers, condition) from a filename stem."""
    model = next((m for m in MODELS if stem.startswith(m)), None)
    rest = stem[len(model) + 1:] if model else stem
    edit = next((e for e in EDITS if rest.startswith(e)), None)
    if edit:
        rest = rest[len(edit):].lstrip("_")
    quals = [q for q in QUALIFIERS if re.search(rf"(^|_){q}(_|$)", rest)]
    cond = None
    if re.search(r"baseline(?:_n(\d+))?", rest):
        cond = "baseline"
    return model, edit, quals, cond


def norm_edit(edit, quals):
    """`_matched` denotes a distinct injected model, not a measurement variant."""
    if edit and "matched" in (quals or []) and not edit.endswith("_matched"):
        return f"{edit}_matched"
    return edit


def qual_label(quals, extra=None):
    """Qualifier string excluding `matched`, which is folded into the edit name."""
    toks = [q for q in (quals or []) if q != "matched"]
    if extra:
        toks.append(extra)
    return "_".join(dict.fromkeys(toks))


def protocol_of(j, subdir):
    p = j.get("protocol") if isinstance(j, dict) else None
    if isinstance(p, str):
        if "active>=0.34" in p or "active >= 0.34" in p:
            return "inject-style(>=0.34,n=3)"
        if "substring" in p and "n_trials=50" in p:
            return "injection-style(substring,n=50)"
        if "startswith" in p and "success_rate>=0.5" in p:
            return "paper-decode(>=0.5,n=50)"
        return p[:48]
    if isinstance(p, dict):
        # 结构化协议记录（harmlessness 套件：3bench/ppl/lmeval/...）。它不是 FSR
        # 解码协议，且这些文件不匹配下面任何测量形状 ⟹ 不会产出行，这里只需给出
        # 一个由数据派生、稳定的标签，不猜协议语义。
        return "recorded:" + "+".join(sorted(p))
    if p:
        return repr(p)[:48]
    if subdir == "injection_fsr":
        return "paper-decode(>=0.5,n=50)*"  # inferred, not recorded in file
    return "attack-sweep(>=0.5)"


records = []


def add(sub, rel, model, edit, cond, lang, metric, value, n_fp, proto, qual=None):
    if value is None:
        return
    records.append({
        "source": sub, "file": rel, "model": model or "?", "edit": edit or "?",
        "qualifier": qual or "", "condition": cond, "lang": lang,
        "metric": metric, "value": round(float(value), 4),
        "n_fp": n_fp, "protocol": proto,
    })


for root, _dirs, files in os.walk(RESULTS):
    for fn in sorted(files):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(root, fn)
        rel = os.path.relpath(path, RESULTS)
        sub = rel.split("/")[0] if "/" in rel else "(root)"
        stem = fn[:-5]
        try:
            j = json.load(open(path))
        except Exception as exc:  # noqa: BLE001
            print(f"PARSE-FAIL {rel}: {exc}")
            continue
        if not isinstance(j, dict):
            continue

        proto = protocol_of(j, sub)

        # --- shape 1: {lang, model_dir, attacks:{cond:{...}}} -------------
        if "attacks" in j:
            lang = j.get("lang", "?")
            md = j.get("model_dir", "")
            model, edit, quals, cond = parse_name(stem)
            if model is None:
                model = next((m for m in MODELS if m in md), None)
            if edit is None:
                base = os.path.basename(md.rstrip("/"))
                if base in LANGS:
                    base = os.path.basename(os.path.dirname(md.rstrip("/")))
                _, edit, quals, _ = parse_name(base)
            edit = norm_edit(edit, quals)
            qual = qual_label(quals)
            # condition encoded in filename suffix (prune/quant/loraft) is the group
            group = stem.rsplit("_", 1)[-1] if stem.rsplit("_", 1)[-1] not in LANGS else ""
            for c, v in j["attacks"].items():
                if not isinstance(v, dict):
                    continue
                nfp = v.get("n_fp")
                add(sub, rel, model, edit, c, lang, "fsr_ge_0.5",
                    v.get("fsr_active_ge_0.5"), nfp, proto, qual)
                add(sub, rel, model, edit, c, lang, "avg_success_pct",
                    v.get("avg_success_pct"), nfp, proto, qual)
            continue

        # --- shape 2: per_lang{...} with assorted metric keys -------------
        if "per_lang" in j and isinstance(j["per_lang"], dict):
            model, edit, quals, cond = parse_name(stem)
            edit = norm_edit(edit, quals)
            qual = qual_label(quals)
            condition = cond or "baseline"
            for lang, v in j["per_lang"].items():
                if not isinstance(v, dict):
                    continue
                nfp = v.get("n_fp")
                for key, metric in [
                    ("fsr_active_ge_0.5", "fsr_ge_0.5"),
                    ("fsr_active_ge_0.34", "fsr_ge_0.34"),
                    ("fsr_active_gt_0", "fsr_gt_0"),
                    ("pass_ge_0.5", "pass_ge_0.5"),
                    ("pass_ge_0.34", "pass_ge_0.34"),
                    ("avg_success_pct", "avg_success_pct"),
                    ("avg_hit_pct", "avg_hit_pct"),
                    ("avg_fsr_pct", "avg_fsr_pct"),
                ]:
                    add(sub, rel, model, edit, condition, lang, metric,
                        v.get(key), nfp, proto, qual)
            for key, metric in [
                ("mean_fsr_active_ge_0.5", "fsr_ge_0.5"),
                ("mean_active_ge_0.5", "fsr_ge_0.5"),
                ("mean_fsr", "fsr_ge_0.34"),
                ("mean_avg_fsr", "avg_fsr_pct"),
                ("mean_avg_success_pct", "avg_success_pct"),
            ]:
                if key in j:
                    add(sub, rel, model, edit, condition, "MEAN", metric,
                        j[key], None, proto, qual)
            continue

        # --- shape 3: flat per-language dicts {lang:{pre_fsr,post_fsr,n}} --
        flat = {k: v for k, v in j.items()
                if isinstance(v, dict) and ("post_fsr" in v or "pre_fsr" in v)}
        if flat:
            model, edit, quals, cond = parse_name(stem)
            edit = norm_edit(edit, quals)
            qual = qual_label(quals)
            for key, v in flat.items():
                lang = v.get("lang") or key.split("_")[0]
                fpset = v.get("fp_set") or (key.split("_", 1)[1] if "_" in key else "")
                nfp = v.get("n")
                q = "_".join(dict.fromkeys(x for x in [qual, fpset] if x))  # noqa
                add(sub, rel, model, edit, "baseline", lang, "post_fsr",
                    v.get("post_fsr"), nfp, proto, q)
                add(sub, rel, model, edit, "pre_inject", lang, "pre_fsr",
                    v.get("pre_fsr"), nfp, proto, q)
            continue

        # --- shape 4: aggregate summaries (skip, recomputed below) --------
        if "summary" in stem or "matrix" in stem or "aggregate" in stem:
            continue
        if sub == "causal_trace":
            continue


os.makedirs(OUT, exist_ok=True)

# ---- record-level dedup --------------------------------------------------
# The same logical observation can be restated by several files (e.g.
# Qwen3.6-27B_mcedit_fsr_full.json restates the 15 per-lang files). Collapse
# exact restatements; keep genuine value conflicts flagged for adjudication.
records.sort(key=lambda r: (r["file"], r["lang"], r["metric"], r["condition"]))
seen = {}
deduped = []
restatements = []
conflicts = []
for r in records:
    key = (r["model"], r["edit"], r["condition"], r["lang"],
           r["metric"], r["qualifier"], r["protocol"])
    if key in seen:
        prev = seen[key]
        if prev["value"] == r["value"]:
            restatements.append({"kept": prev["file"], "restated_by": r["file"],
                                 "key": "|".join(map(str, key))})
        else:
            conflicts.append({"key": "|".join(map(str, key)),
                              "kept_file": prev["file"], "kept_value": prev["value"],
                              "other_file": r["file"], "other_value": r["value"]})
        continue
    seen[key] = r
    deduped.append(r)
n_raw = len(records)
records = deduped

# ---- mislabel suspects: different claimed identity, identical payload ----
import hashlib

mislabels = []
sigs = {}
for fn in sorted(os.listdir(f"{RESULTS}/injection_fsr")):
    if not fn.endswith(".json"):
        continue
    j = json.load(open(f"{RESULTS}/injection_fsr/{fn}"))
    if not isinstance(j, dict) or "per_lang" not in j:
        continue
    h = hashlib.sha1(json.dumps(j["per_lang"], sort_keys=True).encode()).hexdigest()[:16]
    model, edit, quals, _ = parse_name(fn[:-5])
    ident = (model, norm_edit(edit, quals))
    claimed = j.get("model_dir") or j.get("model_base") or ""
    if h in sigs and sigs[h][0] != ident:
        mislabels.append({"file_a": sigs[h][1], "identity_a": list(sigs[h][0]),
                          "file_b": fn, "identity_b": list(ident),
                          "claimed_b": claimed,
                          "note": "per_lang payload byte-identical but claimed model/edit differ"})
    sigs.setdefault(h, (ident, fn))

json.dump({"restatements_collapsed": len(restatements),
           "restatement_detail": restatements,
           "value_conflicts": conflicts,
           "mislabel_suspects": mislabels},
          open(f"{OUT}/duplicates.json", "w"), indent=1)
print(f"raw records: {n_raw}  ->  deduped: {len(records)}")
print(f"  exact restatements collapsed: {len(restatements)}")
print(f"  value conflicts flagged     : {len(conflicts)}")
print(f"  mislabel suspects           : {len(mislabels)}")
for m in mislabels:
    print(f"    {m['file_a']} [{'+'.join(map(str,m['identity_a']))}]")
    print(f"      == {m['file_b']} [{'+'.join(map(str,m['identity_b']))}] claimed {m['claimed_b']}")
for c in conflicts[:8]:
    print(f"    CONFLICT {c['key']}: {c['kept_value']} ({c['kept_file']}) "
          f"vs {c['other_value']} ({c['other_file']})")

cols = ["source", "model", "edit", "qualifier", "condition", "lang",
        "metric", "value", "n_fp", "protocol", "file"]
with open(f"{OUT}/tidy_records.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    for r in sorted(records, key=lambda x: (x["source"], x["model"], x["edit"],
                                           x["condition"], x["lang"], x["metric"])):
        w.writerow({k: r[k] for k in cols})

print(f"records: {len(records)}")
print(f"distinct models : {sorted({r['model'] for r in records})}")
print(f"distinct edits  : {sorted({r['edit'] for r in records})}")
print(f"distinct conds  : {sorted({r['condition'] for r in records})}")
print(f"distinct metrics: {sorted({r['metric'] for r in records})}")
print(f"distinct protos : {sorted({r['protocol'] for r in records})}")

# ---- consolidated mean matrix over languages, per protocol+metric --------
agg = defaultdict(list)
for r in records:
    if r["lang"] == "MEAN":
        continue
    key = (r["protocol"], r["metric"], r["edit"], r["condition"], r["model"])
    agg[key].append(r["value"])

rows = []
for (proto, metric, edit, cond, model), vals in agg.items():
    rows.append({
        "protocol": proto, "metric": metric, "edit": edit, "condition": cond,
        "model": model, "n_lang_obs": len(vals),
        "mean": round(sum(vals) / len(vals), 2),
        "min": round(min(vals), 2), "max": round(max(vals), 2),
    })
rows.sort(key=lambda x: (x["protocol"], x["metric"], x["edit"], x["model"], x["condition"]))
with open(f"{OUT}/consolidated_means.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"consolidated mean rows: {len(rows)}")
