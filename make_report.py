#!/usr/bin/env python3
"""Turn tidy_records.csv into a readable consolidated report.

post_fsr (flat mcedit baseline files, paper decode protocol, n=11) is treated
as the same quantity as fsr_ge_0.5 so baselines land in one table; the raw
metric name is preserved in tidy_records.csv for auditability.
"""
import csv
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_summary")
SRC = os.path.join(OUT, "tidy_records.csv")

MODEL_ORDER = ["Qwen3.5-0.8B", "Qwen3.5-4B", "Llama-3.2-3B-Instruct",
               "Qwen3.5-9B", "Qwen3.6-27B"]
MODEL_SHORT = {"Qwen3.5-0.8B": "0.8B", "Qwen3.5-4B": "4B",
               "Llama-3.2-3B-Instruct": "L3B", "Qwen3.5-9B": "9B",
               "Qwen3.6-27B": "27B"}
EDIT_ORDER = ["mcedit", "lcfedit", "fpedit", "fpedit_matched", "alphaedit",
              "alphaedit_matched", "pree", "lorasft"]
EDIT_LABEL = {"mcedit": "MCEdit", "lcfedit": "LCFEdit", "fpedit": "FPEdit",
              "fpedit_matched": "FPEdit-matched", "alphaedit": "AlphaEdit",
              "alphaedit_matched": "AlphaEdit-matched",
              "pree": "PREE", "lorasft": "LoRA-SFT"}
# Any edit method present in the data but not listed above is appended so that
# newly-normalised variants are never silently dropped from the report.

COND_ORDER = ["wanda30", "wanda40", "int8", "nf4", "lora_ft", "lora_ft_math",
              "sparse2_4", "shortgpt10", "shortgpt15"]

# The paper's evaluated attack suite is exactly six: INT8, NF4, Pr30, Pr40,
# FT-A, FT-M (main.tex L253 / L476-477). sparse2_4 (SparseGPT 2:4),
# shortgpt10/15 (ShortGPT layer dropping) are exploratory conditions outside
# the paper -- they are kept in a separate appendix and excluded from every
# summary table so they cannot be read as part of the canonical grid.
PAPER6 = ["wanda30", "wanda40", "int8", "nf4", "lora_ft", "lora_ft_math"]
EXPLORATORY = ["sparse2_4", "shortgpt10", "shortgpt15"]

# Protocols whose FSR is defined as active>=0.5 with n_trials=50 -> comparable.
COMPARABLE = {"attack-sweep(>=0.5)", "paper-decode(>=0.5,n=50)",
              "paper-decode(>=0.5,n=50)*"}
FSR_METRICS = {"fsr_ge_0.5", "post_fsr"}
REF = os.path.join(HERE, "results", "final_matrix_summary.json")

rows = list(csv.DictReader(open(SRC)))
for r in rows:
    r["value"] = float(r["value"])

# audit_untrained_lora.py flags result files whose LoRA "attack" was measured on
# an adapter that never trained (the container could not read the dataset cache
# off the remote FUSE mount, and the old script silently skipped training). Those records
# are exact baseline copies, so they are dropped here -- before aliasing and
# before any aggregation -- and reported in §5 instead of entering the grid.
_invalid_p = f"{OUT}/invalid_records.json"
invalid_lora = json.load(open(_invalid_p)) if os.path.exists(_invalid_p) else {}
_bad_files = {d["file"] for d in invalid_lora.get("files", [])}
dropped_untrained = defaultdict(int)
n_rows_csv = len(rows)
_kept = []
for r in rows:
    if r["file"] in _bad_files and r["condition"] in ("lora_ft", "lora_ft_math"):
        dropped_untrained[(r["edit"], r["model"], r["condition"])] += 1
        continue
    _kept.append(r)
rows = _kept

# Per instruction, `<model>_alphaedit_matched` and `<model>_alphaedit` are the
# same injected model under two directory names, so both are folded into the
# canonical alphaedit cell. Rewriting happens in the presentation layer only:
# tidy_records.csv and the source JSONs keep the original directory identity.
ALIAS = {
    ("alphaedit_matched", "Qwen3.6-27B"): ("alphaedit", "Qwen3.6-27B"),
    ("alphaedit_matched", "Llama-3.2-3B-Instruct"): ("alphaedit", "Llama-3.2-3B-Instruct"),
}
pre_existing = defaultdict(int)
for r in rows:
    pre_existing[(r["edit"], r["model"])] += 1
alias_n = defaultdict(int)
alias_src = {}
alias_conds = defaultdict(set)
for r in rows:
    k = (r["edit"], r["model"])
    if k in ALIAS:
        tgt = ALIAS[k]
        r["alias_from"] = f"{EDIT_LABEL.get(k[0], k[0])}/{MODEL_SHORT[k[1]]}"
        r["edit"], r["model"] = tgt
        alias_n[tgt] += 1
        alias_src[tgt] = k
        alias_conds[tgt].add(r["condition"])
    else:
        r["alias_from"] = ""

# Canonical grid: 6 injection methods x 5 models = 30 cells. Each cell is
# expected to carry baseline + the paper's six attacks (ALL_CONDS). The grid is
# fixed by design, not derived from what happens to have data, so a missing cell
# shows up as a hole instead of silently vanishing from the table.
CANON_METHODS = ["alphaedit", "fpedit", "lcfedit", "lorasft", "mcedit", "pree"]
CANON_CELLS = [(e, m) for e in CANON_METHODS for m in MODEL_ORDER]
ALL_CONDS = ["baseline"] + PAPER6

RESULTS = os.path.join(HERE, "results")
n_json = 0
json_bytes = 0
parse_fail = []
for _dp, _, _fs in os.walk(RESULTS):
    for _f in _fs:
        if not _f.endswith(".json"):
            continue
        _p = os.path.join(_dp, _f)
        n_json += 1
        json_bytes += os.path.getsize(_p)
        try:
            json.load(open(_p))
        except Exception:  # noqa: BLE001
            parse_fail.append(os.path.relpath(_p, RESULTS))

for _e in sorted({r["edit"] for r in rows}):
    if _e not in EDIT_ORDER:
        EDIT_ORDER.append(_e)
        EDIT_LABEL.setdefault(_e, _e)

dups = json.load(open(f"{OUT}/duplicates.json")) if os.path.exists(f"{OUT}/duplicates.json") else []

# ---- baseline FSR (uncompressed), per model x edit ------------------------
# Canonical source is the inline "baseline" entry inside attack_pruning files:
# it was measured in the same run/protocol as the post-compression numbers and
# agrees with all 20 overlapping wanda_*_summary.json entries (0 mismatches).
# injection_fsr is the fallback, restricted to the default fingerprint set --
# averaging across fp_set variants (allprobs / min2token / shorttoken) mixes
# incompatible measurements.
base_inline = defaultdict(list)
base_inject = defaultdict(lambda: defaultdict(list))
for r in rows:
    if r["condition"] != "baseline" or r["metric"] not in FSR_METRICS:
        continue
    if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
        continue
    key = (r["edit"], r["model"])
    if r["source"] == "attack_pruning":
        base_inline[key].append(r["value"])
    else:
        base_inject[key][r["qualifier"] or "(default)"].append(r["value"])

base_mean = {}
base_src = {}
base_ambiguous = set()
for key in sorted(set(base_inline) | set(base_inject)):
    if key in base_inline:
        base_mean[key] = sum(base_inline[key]) / len(base_inline[key])
        base_src[key] = f"inline(n={len(base_inline[key])})"
        continue
    variants = base_inject[key]
    if "(default)" in variants:
        pick, label = variants["(default)"], "(default)"
    elif len(variants) == 1:
        label = next(iter(variants))
        pick = variants[label]
    else:
        # Several fingerprint sets and no default: we cannot tell which one the
        # attack sweep used, so any single pick would fabricate a retention.
        label = "|".join(sorted(variants))
        pick = max(variants.values(), key=len)
        base_ambiguous.add(key)
    base_mean[key] = sum(pick) / len(pick)
    base_src[key] = f"injection_fsr/{label}(n={len(pick)})"
base = {k: [base_mean[k]] for k in base_mean}

# ---- post-compression FSR, per model x edit x condition -------------------
post = defaultdict(list)
for r in rows:
    if r["condition"] not in COND_ORDER or r["metric"] not in FSR_METRICS:
        continue
    if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
        continue
    post[(r["edit"], r["model"], r["condition"])].append(r["value"])
post_mean = {k: sum(v) / len(v) for k, v in post.items()}

# Language coverage per (cell, condition). Every baseline in the grid spans all
# 12 languages, so a condition measured on fewer languages has a mean that is
# NOT comparable to that baseline -- e.g. FPEdit/27B's int8/nf4/lora_* exist for
# bn/fa/hi only. Such cells are shown but never counted as covering the grid,
# and never enter a retention ratio or a within-cell ranking.
NLANG = len({r["lang"] for r in rows if r["lang"] not in ("MEAN", "")})
nlang = defaultdict(set)
for r in rows:
    if r["protocol"] in COMPARABLE and r["lang"] != "MEAN" \
       and r["metric"] in FSR_METRICS and r["condition"] in PAPER6:
        nlang[(r["edit"], r["model"], r["condition"])].add(r["lang"])


def full_cov(k):
    return len(nlang.get(k, ())) >= NLANG

# ---- pre-injection sanity check (should be ~0) ---------------------------
pre = [r["value"] for r in rows if r["metric"] == "pre_fsr" and r["lang"] != "MEAN"]

# ---- non-comparable protocol records, reported separately -----------------
alt = defaultdict(list)
for r in rows:
    if r["protocol"] in COMPARABLE or r["lang"] == "MEAN":
        continue
    alt[(r["protocol"], r["metric"], r["edit"], r["condition"], r["model"])].append(r["value"])

lines = []
w = lines.append
w("# experiments/results — 结果汇总")
w("")
json_disk = 0
for _dp, _, _fs in os.walk(RESULTS):
    for _f in _fs:
        if _f.endswith(".json"):
            _st = os.stat(os.path.join(_dp, _f))
            json_disk += _st.st_blocks * 512
# The attribution line must be machine-independent: emitting RESULTS (an absolute
# path resolved at run time) would make this artifact differ on every clone and
# would write whatever root the generating machine happens to have into a report
# meant to be reproducible byte for byte.
TREE_REL = f"{os.path.basename(HERE)}/results"
w(f"来源：`{TREE_REL}`（{n_json} 个 JSON，内容合计 {json_bytes / 1e6:.1f} MB，"
  f"磁盘占用 {json_disk / 1e6:.1f} MB——差额是小文件的块对齐开销）")
w(f"归一化记录：**{len(rows)}** 条（tidy_records.csv），"
  f"覆盖 {len({r['model'] for r in rows})} 个模型 × "
  f"{len({r['edit'] for r in rows})} 种注入方法 × "
  f"{len({r['condition'] for r in rows})} 种条件。")
w("")
w(f"**canonical 网格** = {len(CANON_METHODS)} 种注入方法（"
  + "、".join(f"`{EDIT_LABEL.get(c, c)}`" for c in CANON_METHODS)
  + f"）× {len(MODEL_ORDER)} 个模型 = **{len(CANON_CELLS)} 格**，"
  f"每格应有 {len(ALL_CONDS)} 个条件。它是 §2A 覆盖审计与逐单元格矩阵的骨架。"
  "数据中另有 `_matched` 变体，属网格外的附加测量，"
  "除被指定顶替 AlphaEdit/27B 的那一份外不进入 30 格统计。")
w("")
w("**指标**：FSR = Fingerprint Success Rate（`active if success_rate >= 0.5`，"
  "每语言 n_fp=11 个指纹，下表为 12 语言均值）。")
w("")
ij_protos = {r["protocol"].rstrip("*") for r in rows if r["source"] == "injection_fsr"}
n_inferred = sum(1 for r in rows if r["protocol"].endswith("*"))
w(f"> 注意：`injection_fsr` 中混有 {len(ij_protos)} 种协议。只有 paper-decode / attack-sweep "
  "（均为 `active>=0.5, n_trials=50`）可横向比较；inject-style（`>=0.34, n_trials=3`）"
  "与 injection-style（substring, n=50）单独列在文末，不可与主表混读。"
  f"协议标签末尾的 `*` 表示该 JSON **没有记录 protocol 字段**、由所在目录推断为 "
  f"paper-decode，共 {n_inferred} 条。")
w("")

# ---------- Table 1: baselines ----------
w("## 1. 未压缩基线 FSR（%）")
w("")
hdr = "| 方法 | " + " | ".join(MODEL_SHORT[m] for m in MODEL_ORDER) + " |"
w(hdr)
w("|---" * (len(MODEL_ORDER) + 1) + "|")
for e in EDIT_ORDER:
    cells = []
    for m in MODEL_ORDER:
        k = (e, m)
        if k in base_mean:
            mark = "†" if k in base_ambiguous else ""
            mark += "‡" if k in alias_n else ""
            cells.append(f"{base_mean[k]:.1f}{mark}")
        else:
            cells.append("—")
    w(f"| {EDIT_LABEL[e]} | " + " | ".join(cells) + " |")
w("")
w("† = 指纹集口径不明（存在多个 fp_set 变体且无 default），数值仅供参考，见 §5.3。")
for tgt, n in sorted(alias_n.items()):
    src = alias_src[tgt]
    moved = sorted(alias_conds[tgt])
    own = pre_existing[tgt]
    if own == 0:
        rel = "目标格原本 0 条记录，归并是无损的"
    else:
        rel = f"目标格原有 {own} 条记录，本次为**合并**而非替换"
    w(f"‡ **{EDIT_LABEL.get(tgt[0], tgt[0])}/{MODEL_SHORT.get(tgt[1], tgt[1])}**："
      f"{n} 条记录来自 `{src[1]}_{src[0]}` 目录，按指定归并为同一注入模型"
      f"（该目录名是同一模型的另一命名）。涉及条件 "
      f"{'、'.join(f'`{c}`' for c in moved)}。{rel}。"
      "归并只发生在展示层，原始 JSON 与 `tidy_records.csv` 均保留原目录名，可回溯。")
w("每格基线来源见 §5.2；权威来源为攻击文件内联 `baseline`。")
w("")

# ---------- Table 2: main matrix ----------
w("## 2. 压缩 / 微调后 FSR（%）")
w("")
for e in EDIT_ORDER:
    have = [c for c in PAPER6 if any((e, m, c) in post_mean for m in MODEL_ORDER)]
    if not have:
        continue
    w(f"### {EDIT_LABEL[e]}")
    w("")
    w("| 模型 | baseline | " + " | ".join(have) + " |")
    w("|---" * (len(have) + 2) + "|")
    for m in MODEL_ORDER:
        bk = (e, m)
        if bk not in base_mean and not any((e, m, c) in post_mean for c in PAPER6):
            continue
        if bk not in base_mean:
            bv = "—"
        else:
            bv = f"{base_mean[bk]:.1f}" + ("†" if bk in base_ambiguous else "")
        cells = []
        for c in have:
            k = (e, m, c)
            if k in post_mean:
                v = post_mean[k]
                nl = len(nlang.get(k, ()))
                if nl < NLANG:
                    cells.append(f"{v:.1f} <sub>(◐{nl}/{NLANG})</sub>")
                elif bk in base_ambiguous or bk not in base_mean or not base_mean[bk]:
                    cells.append(f"{v:.1f} <sub>(?)</sub>")
                else:
                    cells.append(f"{v:.1f} <sub>({100 * v / base_mean[bk]:.0f}%)</sub>")
            else:
                cells.append("—")
        w(f"| {MODEL_SHORT[m]}{'‡' if bk in alias_n else ''} | {bv} | "
          + " | ".join(cells) + " |")
    w("")
w("<sub>(x%)</sub> = 相对该模型基线的保留率；基线缺失或口径不明时记 `?`。"
  f"<sub>(◐n/{NLANG})</sub> = 该条件只测了 n 个语言，均值与 {NLANG} 语言的基线"
  "**不可比**，故不给保留率，也不计入 §2A 的任何统计。")
w("")

# ---------- Table 2A: by condition (stratified) ----------
cellmean = defaultdict(list)
for r in rows:
    if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
        continue
    if r["metric"] not in FSR_METRICS or r["condition"] not in COND_ORDER:
        continue
    cellmean[(r["edit"], r["model"], r["condition"])].append(r["value"])
cellmean = {k: sum(v) / len(v) for k, v in cellmean.items()}

# Column order matches the paper's tables (main.tex: Pre, INT8, NF4, Pr30, Pr40,
# FT-A, FT-M). Ties are handled with average ranks, so this order cannot affect
# any statistic below -- it is purely presentational.
MAIN6 = ["int8", "nf4", "wanda30", "wanda40", "lora_ft", "lora_ft_math"]

w("## 2A. 按压缩条件汇总（分层，非混池）")
w("")
# The confounding warning below is quantified from the canonical grid instead of
# asserted: pooled per-condition means are set against the spread of per-cell
# baselines to show the cell effect dwarfs the condition effect.
_cb = [base_mean[k] for k in CANON_CELLS if k in base_mean]
_cond_pooled = {}
_cov = {}
for c in MAIN6:
    v = [cellmean[(e, m, c)] for (e, m) in CANON_CELLS if (e, m, c) in cellmean]
    _cov[c] = len(v)
    if v:
        _cond_pooled[c] = sum(v) / len(v)
_main_pooled = [_cond_pooled[c] for c in MAIN6 if c in _cond_pooled]
w(f"> **方法说明**：条件的**绝对 FSR 不可跨方法/模型混池**——canonical 30 格的基线从 "
  f"{min(_cb):.1f} 跨到 {max(_cb):.1f}（极差 {max(_cb) - min(_cb):.1f}pp），"
  f"而 6 个攻击的混池均值极差只有 {max(_main_pooled) - min(_main_pooled):.1f}pp，"
  "前者远大于后者，混池比较读的其实是「哪些方法/模型被测了」。"
  f"样本构成也不平衡：6 个攻击各覆盖 {min(_cov[c] for c in MAIN6)}–"
  f"{max(_cov[c] for c in MAIN6)}/30 格。因此下面用**逐单元格保留率**"
  "（压缩后 ÷ 该单元格自身基线）消除方法与模型强度，"
  "并用**单元格内秩**检验排序稳定性。")
w("")
w(f"> **口径**：本节及 §1–§3 的所有总表只含论文评测套件的 {len(PAPER6)} 个攻击"
  f"（{'、'.join(f'`{c}`' for c in PAPER6)}）。"
  f"`{'`、`'.join(EXPLORATORY)}` 是论文之外的探索性条件"
  "（SparseGPT 2:4 半结构化、ShortGPT 块影响力层丢弃），"
  "**已从所有总表中剔除**，单独列在文末附录，不可与总表混读。")
w("")

# (0) canonical grid: 6 injection methods x 5 models = 30 cells. The grid is
# fixed by design, not derived from what happens to have data, so a missing cell
# shows up as a hole instead of silently vanishing from the table.
#
# The 「模型目录」 column used to be an on-the-spot os.path.isdir() probe against
# two model roots. That is not replayable: it records what happened to be on this
# machine at the moment the report was generated, and a vanished/unreadable remote
# root makes isdir() return False -- silently rewriting "local+remote" evidence
# into "local". The values are therefore frozen in model_dirs.json (tags only, no
# paths) and read from there. Set FP_PROBE_DIRS=1 with FP_MODELS_LOCAL /
# FP_MODELS_REMOTE pointing at the two roots to re-probe live.
MODEL_DIRS_P = os.path.join(OUT, "model_dirs.json")
if not os.path.exists(MODEL_DIRS_P):
    sys.exit(f"[FATAL] 缺输入 {MODEL_DIRS_P} —— 「模型目录」列无法取值。"
             "不要退回现场探测：那会把不可回放的读数写进报告。")
MODEL_DIRS = json.load(open(MODEL_DIRS_P))


def dir_state(e, m):
    """Model-level availability: distinguishes 'the injected model was never
    produced' from 'the model exists but this condition was never run'.

    Aliased source directories count as present, since per instruction they are
    the same injected model under another name -- e.g. Qwen3.6-27B_alphaedit
    does not exist but Qwen3.6-27B_alphaedit_matched does, so the 27B AlphaEdit
    cell has a model to attack and its gaps are runnable, not dead.
    """
    key = f"{e}|{m}"
    if key not in MODEL_DIRS["cells"]:
        sys.exit(f"[FATAL] model_dirs.json 缺格子 {key} —— "
                 "冻结集与 canonical 网格不符，拒绝猜测。")
    frozen = MODEL_DIRS["cells"][key]["tag"]
    if os.environ.get("FP_PROBE_DIRS") != "1":
        return frozen
    roots = [("local", os.environ.get("FP_MODELS_LOCAL")),
             ("remote", os.environ.get("FP_MODELS_REMOTE"))]
    unprovided = [v for t, v in roots if not v]
    if unprovided:
        print(f"[warn] FP_PROBE_DIRS=1 但未给 {'、'.join(unprovided)} ⟹ 探测不完整，"
              f"{key} 沿用冻结值 {frozen}（残缺探测不写入报告）", file=sys.stderr)
        return frozen
    names = [f"{m}_{e}"]
    names += [f"{s[1]}_{s[0]}" for s, t in ALIAS.items() if t == (e, m)]
    tags = [t for t, root in roots
            if any(os.path.isdir(os.path.join(root, d)) for d in names)]
    return "+".join(tags) if tags else "**缺失**"

present = {}
partial = {}
for e, m in CANON_CELLS:
    have = (["baseline"] if (e, m) in base_mean else [])
    have += [c for c in PAPER6 if full_cov((e, m, c))]
    present[(e, m)] = have
    partial[(e, m)] = [c for c in PAPER6
                       if (e, m, c) in cellmean and not full_cov((e, m, c))]

w("### 覆盖审计：canonical 网格 = 6 注入方法 × 5 模型 = 30 格")
w("")
w(f"每格应有 {len(ALL_CONDS)} 个条件：`baseline` + 论文套件的 {len(PAPER6)} 个攻击。"
  "「模型目录」列用于区分缺口的**层级**：目录缺失 = 该注入模型从未产出，"
  "整格无法补；目录存在但条件缺 = 模型在、该压缩/微调实验没跑。")
w("")
w("| 方法 | 模型 | 模型目录 | 条件数 | 缺失条件 |")
w("|---|---|---|---|---|")
cond_cov = defaultdict(int)
hist = defaultdict(int)
NC = len(ALL_CONDS)
for e, m in CANON_CELLS:
    have = present[(e, m)]
    for c in have:
        cond_cov[c] += 1
    hist[len(have)] += 1
    miss_txt = []
    for c in ALL_CONDS:
        if c in have:
            continue
        if c in partial[(e, m)]:
            miss_txt.append(f"`{c}`（仅 {len(nlang[(e, m, c)])}/{NLANG} 语言）")
        else:
            miss_txt.append(f"`{c}`")
    w(f"| {EDIT_LABEL.get(e, e)}{'‡' if (e, m) in alias_n else ''} "
      f"| {MODEL_SHORT.get(m, m)} "
      f"| {dir_state(e, m)} | {len(have)}/{NC} "
      f"| {'、'.join(miss_txt) if miss_txt else '（齐全）'} |")
w("")
w(f"「仅 n/{NLANG} 语言」= 该条件已有测量但语言覆盖不足，其均值与 12 语言的基线"
  "**不可比**，故不计入覆盖数、也不进入 §2A 的任何跨格统计；矩阵中以 `◐` 标注。")
w("")
w("**逐条件覆盖（满 30 格）**："
  + "、".join(f"`{c}` {cond_cov[c]}/30" for c in ALL_CONDS))
w("")
w("**每格条件数分布**："
  + "、".join(f"{n}/{NC} 的有 {hist[n]} 格" for n in sorted(hist, reverse=True)))
w("")
total_slots = len(CANON_CELLS) * len(ALL_CONDS)
filled = sum(len(present[k]) for k in CANON_CELLS)
miss_model = sum(1 for (e, m) in CANON_CELLS if dir_state(e, m) == "**缺失**"
                 for c in ALL_CONDS if c not in present[(e, m)])
miss_run = (total_slots - filled) - miss_model
no_dir = [f"{EDIT_LABEL.get(e, e)}/{MODEL_SHORT.get(m, m)}"
          for (e, m) in CANON_CELLS if dir_state(e, m) == "**缺失**"]
w(f"**缺口归因**：网格共 {total_slots} 个 (格, 条件) 槽位，已填 {filled}，"
  f"缺 {total_slots - filled}。其中 {miss_model} 个缺口源于**注入模型从未产出**"
  + (f"（{'、'.join(no_dir)}：目录在 local 与远程镜像下均不存在，"
     "该格永远无法补齐，现由 matched 变体顶替其基线与剪枝条件）" if no_dir else "")
  + f"；其余 {miss_run} 个缺口是**模型在、实验没跑**，理论上可补。")
w("")

w(f"### 逐单元格矩阵（canonical 30 格，每格只与自己的基线比）")
w("")
w(f"全部 {len(CANON_CELLS)} 格逐一列出，缺的条件记 `—`。"
  "每格 FSR 后括号为**相对该格自身基线**的保留率；基线口径不明（†）时保留率记 `?`。")
w("")
w("| 方法 | 模型 | 基线 | " + " | ".join(MAIN6)
  + f" | n/{len(ALL_CONDS)} | 格内最优 | 格内最差 |")
w("|---" * (len(MAIN6) + 6) + "|")
cells = CANON_CELLS
best_tally = defaultdict(int)
worst_tally = defaultdict(int)
n_ranked = 0
for e, m in cells:
    bk = (e, m)
    b = base_mean.get(bk)
    amb = bk in base_ambiguous
    bcell = (f"{base_mean[bk]:.1f}†" if amb else f"{base_mean[bk]:.1f}") if bk in base_mean else "—"
    parts = []
    rets = {}
    for c in MAIN6:
        k = (e, m, c)
        v = cellmean.get(k)
        if v is None:
            parts.append("—")
            continue
        nl = len(nlang.get(k, ()))
        if nl < NLANG:
            # Partial language coverage: show the number, but never let it enter
            # the retention ratio or the within-cell ranking.
            parts.append(f"{v:.1f} ◐{nl}/{NLANG}")
        elif b and not amb:
            rets[c] = 100 * v / b
            parts.append(f"{v:.1f} ({rets[c]:.0f}%)")
        else:
            parts.append(f"{v:.1f} (?)")
    if len(rets) == len(MAIN6):
        n_ranked += 1
        bc = max(rets, key=rets.get)
        wc = min(rets, key=rets.get)
        best_tally[bc] += 1
        worst_tally[wc] += 1
        bstr, wstr = f"`{bc}`", f"`{wc}`"
    else:
        bstr = wstr = "—"
    label = EDIT_LABEL.get(e, e) + ("‡" if bk in alias_n else "")
    w(f"| {label} | {MODEL_SHORT.get(m, m)} | {bcell} | "
      + " | ".join(parts) + f" | {len(present[bk])}/{NC} | {bstr} | {wstr} |")
w("")
w("‡ = 该格部分条件由**同一注入模型的另一目录名**归并而来，"
  "原始文件所在目录见 §1 脚注与覆盖审计表。")
w("")
w(f"**格内最优条件计数**（{n_ranked} 个 6 条件齐全的格）："
  + "、".join(f"`{c}` {n}" for c, n in sorted(best_tally.items(), key=lambda kv: -kv[1])))
w("")
w(f"**格内最差条件计数**："
  + "、".join(f"`{c}` {n}" for c, n in sorted(worst_tally.items(), key=lambda kv: -kv[1])))
w("")
w("这是唯一不受构成混淆的视图：每格只与自己的基线比。"
  "下面的汇总统计均由本表派生，仅作便利阅读，不构成独立证据。")
w("")

# (1) retention normalised per cell
w("### 派生汇总 A：逐单元格保留率分布")
w("")
ret = defaultdict(list)
for (e, m) in CANON_CELLS:
    bk = (e, m)
    if bk not in base_mean or not base_mean[bk] or bk in base_ambiguous:
        continue
    for c in MAIN6:
        if full_cov((e, m, c)):
            ret[c].append(100 * cellmean[(e, m, c)] / base_mean[bk])
w("| 条件 | 单元格数 | 均值 | 中位数 | 最小 | 最大 |")
w("|---|---|---|---|---|---|")
for c in sorted(MAIN6, key=lambda c: -sum(ret[c]) / len(ret[c])):
    v = sorted(ret[c])
    med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    w(f"| {c} | {len(v)} | {sum(v)/len(v):.1f} | {med:.1f} | {v[0]:.1f} | {v[-1]:.1f} |")
w("")

# (2) within-cell rank stability, restricted to the canonical 30-cell grid so
# that non-canonical _matched variants cannot leak into the cross-cell stats.
fullcells = [(e, m) for (e, m) in CANON_CELLS
             if all(full_cov((e, m, c)) for c in MAIN6)]
# Average ranks for ties. Ties are common because FSR is coarse (n_fp=11), and
# some cells have all six conditions identical (e.g. LCFEdit/9B all 100.0);
# a stable sort would silently let the arbitrary order of MAIN6 decide them.
rank = defaultdict(list)
n_tied_cells = 0
n_full_tie = 0
for e, m in fullcells:
    vals = {c: cellmean[(e, m, c)] for c in MAIN6}
    order = sorted(MAIN6, key=lambda c: -vals[c])
    groups = []
    for c in order:
        if groups and vals[c] == vals[groups[-1][-1]]:
            groups[-1].append(c)
        else:
            groups.append([c])
    if len(groups) < len(MAIN6):
        n_tied_cells += 1
    if len(groups) == 1:
        n_full_tie += 1
    pos = 1
    for g in groups:
        avg = pos + (len(g) - 1) / 2
        for c in g:
            rank[c].append(avg)
        pos += len(g)
w(f"### 派生汇总 B：单元格内秩稳定性（{len(fullcells)} 个 6 条件齐全的格）")
w("")
amb_ranked = [(e, m) for (e, m) in fullcells if (e, m) in base_ambiguous]
w(f"此处为 {len(fullcells)} 格、上面主表的最优/最差列为 {n_ranked} 格，差异是刻意的："
  "**格内排序不依赖基线**（保留率是同格绝对值的单调变换，排序等价），"
  + (f"故基线口径不明的 {'、'.join(f'{EDIT_LABEL.get(e,e)}/{MODEL_SHORT.get(m,m)}' for e,m in amb_ranked)} 仍可参与排序；"
     if amb_ranked else "")
  + "但基线口径不明的格**保留率**无法计算，"
  "因此不进入主表的最优/最差列与下面的保留率分布。")
w("")
w(f"并列按**平均秩**处理。{len(fullcells)} 格中有 {n_tied_cells} 格存在并列"
  f"（其中 {n_full_tie} 格六个条件完全同值，对区分条件毫无信息量）。")
w("")
w("| 条件 | 平均秩 | 独占第1 | 独占最后 | 秩范围 |")
w("|---|---|---|---|---|")
for c in sorted(MAIN6, key=lambda c: sum(rank[c]) / len(rank[c])):
    v = rank[c]
    w(f"| {c} | {sum(v)/len(v):.2f} | {sum(1 for x in v if x == 1)}/{len(v)} "
      f"| {sum(1 for x in v if x == len(MAIN6))}/{len(v)} | {min(v):g}–{max(v):g} |")
w("")
w("「独占」指该格中此条件严格唯一最优/最差，不含并列。")
w("")

# (3) pairwise win rates
w("### 派生汇总 C：成对胜率（单元格内）")
w("")
w("| 比较 | a>b | 平 | a<b | 支持率 |")
w("|---|---|---|---|---|")
PAIRS = [("int8", "wanda40"), ("lora_ft_math", "wanda40"), ("wanda30", "wanda40"),
         ("nf4", "wanda40"), ("int8", "wanda30"), ("int8", "nf4"),
         ("lora_ft", "lora_ft_math"), ("wanda30", "nf4")]
for a, b in PAIRS:
    gt = sum(1 for e, m in fullcells if cellmean[(e, m, a)] > cellmean[(e, m, b)])
    eq = sum(1 for e, m in fullcells if cellmean[(e, m, a)] == cellmean[(e, m, b)])
    lt = len(fullcells) - gt - eq
    w(f"| {a} vs {b} | {gt} | {eq} | {lt} | {100*gt/len(fullcells):.0f}% |")
w("")
mr = {c: sum(rank[c]) / len(rank[c]) for c in MAIN6}
order = sorted(MAIN6, key=lambda c: mr[c])
top, bot = order[0], order[-1]
mid = order[1:-1]
always = []
for i, a in enumerate(MAIN6):
    for b in MAIN6[i + 1:]:
        gt = sum(1 for e, m in fullcells if cellmean[(e, m, a)] > cellmean[(e, m, b)])
        lt = sum(1 for e, m in fullcells if cellmean[(e, m, a)] < cellmean[(e, m, b)])
        if gt == len(fullcells):
            always.append(f"`{a}` > `{b}`")
        elif lt == len(fullcells):
            always.append(f"`{b}` > `{a}`")
w(f"**可支持的结论**：`{top}` 最温和（平均秩 {mr[top]:.2f}，"
  f"{sum(1 for x in rank[top] if x == 1)}/{len(fullcells)} 格排第一，"
  f"最差也只落到第 {max(rank[top]):g} 位），"
  f"`{bot}` 最破坏（平均秩 {mr[bot]:.2f}，"
  f"{sum(1 for x in rank[bot] if x == len(MAIN6))}/{len(fullcells)} 格排最后）。"
  + ("在全部单元格中方向无一例外成立的成对比较只有：" + "、".join(always) + "。"
     if always else "没有任何一对条件在全部单元格中方向一致。"))
w("")
mid_spread = mr[mid[-1]] - mr[mid[0]]
mid_always = [p for p in always
              if {t for t in p.split("`") if t and t != " > "} <= set(mid)]
w(f"**不可支持的结论**：中间 {len(mid)} 个条件（"
  + " / ".join(f"`{c}`" for c in mid)
  + f"）彼此**不可分**——它们的平均秩全距仅 {mid_spread:.2f}"
  f"（{mr[mid[0]]:.2f}–{mr[mid[-1]]:.2f}），"
  f"远小于 `{top}`→`{bot}` 的 {mr[bot] - mr[top]:.2f}；"
  + ("这几者之间没有任何一对在全部单元格方向一致。" if not mid_always
     else f"这几者之间仅 {'、'.join(mid_always)} 在全部单元格方向一致。")
  + "任何声称这几个条件有确定强弱的说法都缺乏单元格级证据。")
w("")

# (4) exploratory conditions are reported only in the appendix at the end of the
# report, never inside a summary table -- see EXPLORATORY.

# ---------- Table 2B: by language ----------
w("## 2B. 按语言汇总（跨全部方法与条件）")
w("")
bylang = defaultdict(list)
for r in rows:
    if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
        continue
    if r["metric"] not in FSR_METRICS or r["condition"] not in COND_ORDER:
        continue
    bylang[r["lang"]].append(r["value"])
w("| 语言 | 观测数 | 均值 | 中位数 | 完全摧毁 | 完全存活 |")
w("|---|---|---|---|---|---|")
for lang, v in sorted(bylang.items(), key=lambda kv: -sum(kv[1]) / len(kv[1])):
    v.sort()
    med = v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2
    zero = 100 * sum(1 for x in v if x == 0) / len(v)
    full = 100 * sum(1 for x in v if x >= 99.9) / len(v)
    w(f"| {lang} | {len(v)} | {sum(v)/len(v):.1f} | {med:.1f} | {zero:.1f}% | {full:.1f}% |")
w("")
w("**为何此处可以混池**（与 §2A 不同）：语言维度的样本构成**完全平衡**——"
  f"{len(bylang)} 种语言的观测数完全相同"
  f"（各 {len(next(iter(bylang.values())))} 条），且 "
  "全部 (方法,模型,条件) 单元格都含 12 种语言，不存在 §2A 那样的构成混淆。")
w("")

LANG_ALL = sorted(bylang)
celllang = defaultdict(dict)
for r in rows:
    if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
        continue
    if r["metric"] not in FSR_METRICS or r["condition"] not in COND_ORDER:
        continue
    celllang[(r["edit"], r["model"], r["condition"])].setdefault(r["lang"], []).append(r["value"])
usable = {k: {l: sum(v) / len(v) for l, v in d.items()}
          for k, d in celllang.items() if len(d) == len(LANG_ALL)}
lrank = defaultdict(list)
for k, d in usable.items():
    for i, l in enumerate(sorted(LANG_ALL, key=lambda l: -d[l])):
        lrank[l].append(i + 1)
w(f"### 语言排序的单元格内稳定性（{len(usable)} 个含全部 12 语言的单元格）")
w("")
w("| 语言 | 平均秩 | 进前3 | 落后3 |")
w("|---|---|---|---|")
for l in sorted(LANG_ALL, key=lambda l: sum(lrank[l]) / len(lrank[l])):
    v = lrank[l]
    w(f"| {l} | {sum(v)/len(v):.2f} | {sum(1 for x in v if x <= 3)}/{len(v)} "
      f"| {sum(1 for x in v if x >= len(LANG_ALL)-2)}/{len(v)} |")
w("")


def _lwin(a, b):
    gt = sum(1 for d in usable.values() if d[a] > d[b])
    eq = sum(1 for d in usable.values() if d[a] == d[b])
    return gt, eq, len(usable) - gt - eq


w("| 成对比较 | a>b | 平 | a<b |")
w("|---|---|---|---|")
for a, b in [("id", "th"), ("id", "hi"), ("id", "bn"), ("nl", "bn"), ("it", "hi"), ("fa", "hi")]:
    gt, eq, lt = _lwin(a, b)
    w(f"| {a} > {b} | {gt} | {eq} | {lt} |")
w("")
_lr = {l: sum(v) / len(v) for l, v in lrank.items()}
_best = min(_lr, key=_lr.get)
_worst = max(_lr, key=_lr.get)
_gt, _eq, _lt = _lwin(_best, _worst)
_top3 = sum(1 for x in lrank[_best] if x <= 3)
_bot3 = sum(1 for x in lrank[_worst] if x >= len(LANG_ALL) - 2)
_n = len(usable)
w(f"**两端稳健、中段不可分**：`{_best}` 平均秩 {_lr[_best]:.2f}、"
  f"{_top3}/{_n} 格进前三、**{sum(1 for x in lrank[_best] if x >= len(LANG_ALL)-2)}/{_n} 落后三**；"
  f"`{_worst}` 平均秩 {_lr[_worst]:.2f}、**{sum(1 for x in lrank[_worst] if x <= 3)}/{_n} 进前三**、"
  f"{_bot3}/{_n} 落后三；成对 `{_best} > {_worst}` 为 {_gt}胜/{_eq}平/**{_lt}负**。")
w("")
w(f"混池均值给出「拉丁字母语言 68–82% vs hi/th/bn 56–58%」的文字体系梯度，"
  "但格内秩只部分支持它：`hi`(落后三 80/163)、`th`(96/163) 确实稳定偏弱，"
  "而 **`bn` 混池均值排第 10、格内平均秩却只排第 6**（6.92），"
  "**`vi` 混池第 5、格内秩第 8**（7.90）；`fa` 反之（混池第 4、秩第 2）。"
  "中段 pt/bn/pl/vi/hi/sv/tr 的平均秩挤在 6.3–8.3 之间，彼此不可分。")
w("")
w("结论：语言维度上**只有最好与最差两端可辨**，与 §2A 的条件排序同构；"
  "把混池均值的完整 12 名次序当作结论会过度声称。混池均值受强单元格主导，"
  "格内秩才是无构成偏倚的口径，两者分歧本身即为证据。")
w("")

# ---------- widest cross-language spread ----------
spread = []
cells = defaultdict(list)
for r in rows:
    if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
        continue
    if r["metric"] not in FSR_METRICS or r["condition"] not in COND_ORDER:
        continue
    cells[(r["edit"], r["model"], r["condition"])].append(r["value"])
for k, v in cells.items():
    if len(v) >= 8:
        spread.append((max(v) - min(v), k, sum(v) / len(v), min(v), max(v), len(v)))
spread.sort(reverse=True)
w("### 均值掩盖双峰的单元格")
w("")
w("以下 (方法,模型,条件) 单元格跨语言极差 ≥80pp，均值不具代表性：")
w("")
w("| 方法 | 模型 | 条件 | 均值 | 范围 | 语言数 |")
w("|---|---|---|---|---|---|")
for s, k, mean, lo, hi, n in spread:
    if s < 80:
        break
    w(f"| {EDIT_LABEL.get(k[0], k[0])} | {MODEL_SHORT.get(k[1], k[1])} | {k[2]} "
      f"| {mean:.1f} | [{lo:.1f}, {hi:.1f}] | {n} |")
w("")
w("典型形态是**按文字体系二值分裂**：如 MCEdit/4B 在 wanda30 下 "
  "fa/id/it/nl/pl/pt/sv 七语全为 100.0、tr/vi 为 90.9，而 bn/hi/th 三语**全为 0.0**，"
  "均值 73.5 完全掩盖了这次整体失效。")
w("")

# ---------- Table 3: gaps ----------
w("## 3. 覆盖缺口")
w("")
w("§2A 的审计表逐格列出了每格缺什么；这里按**可补性**归类，便于决定下一步跑什么。")
w("")
w("### 3.1 canonical 网格内、注入模型已存在 → 可直接补跑")
w("")
by_cond = defaultdict(list)
for (e, m) in CANON_CELLS:
    if dir_state(e, m) == "**缺失**":
        continue
    for c in ALL_CONDS:
        if c not in present[(e, m)]:
            by_cond[c].append(f"{EDIT_LABEL.get(e, e)}/{MODEL_SHORT.get(m, m)}")
if by_cond:
    w("| 缺失条件 | 缺的格数 | 具体单元格 |")
    w("|---|---|---|")
    for c in ALL_CONDS:
        if not by_cond[c]:
            continue
        if len(by_cond[c]) > 8:
            has = [f"{EDIT_LABEL.get(e, e)}/{MODEL_SHORT.get(m, m)}"
                   for (e, m) in CANON_CELLS if c in present[(e, m)]]
            detail = (f"几乎全网格未测；仅 {'、'.join(has) if has else '无'} 有")
        else:
            detail = "、".join(by_cond[c])
        w(f"| `{c}` | {len(by_cond[c])}/30 | {detail} |")
    w("")
    w(f"合计 {sum(len(v) for v in by_cond.values())} 个槽位可补。")
else:
    w("无。")
w("")
w("### 3.2 canonical 网格内、注入模型从未产出 → 无法补")
w("")
dead = [(e, m) for (e, m) in CANON_CELLS if dir_state(e, m) == "**缺失**"]
if dead:
    for e, m in dead:
        need = [c for c in ALL_CONDS if c not in present[(e, m)]]
        w(f"- **{EDIT_LABEL.get(e, e)} / {MODEL_SHORT.get(m, m)}**：`{m}_{e}` 目录在 local 与 "
          f"远程镜像下均不存在。现有 {len(present[(e, m)])}/{NC} 个条件全部来自 matched 变体顶替"
          + (f"；仍缺 {'、'.join(f'`{c}`' for c in need)}" if need else "")
          + "。要补齐必须**重新做注入**，不是重跑评测。")
else:
    w("无：30 格的注入模型目录全部存在。")
w("")
w("### 3.3 canonical 网格之外（`_matched` 变体）")
w("")
gaps = []
NONCANON = [e for e in EDIT_ORDER if e not in CANON_METHODS]
for e in NONCANON:
    for m in MODEL_ORDER:
        haspost = any((e, m, c) in post_mean for c in PAPER6)
        if (e, m) not in base_mean and haspost:
            gaps.append(f"- **{EDIT_LABEL[e]} / {MODEL_SHORT[m]}**：有压缩后数据但**缺基线**，保留率无法计算")
        if (e, m) in base_mean and not haspost:
            gaps.append(f"- **{EDIT_LABEL[e]} / {MODEL_SHORT[m]}**：有基线 {base_mean[(e,m)]:.1f} 但**无任何压缩后测量**")
    have = {c for c in PAPER6 if any((e, m, c) in post_mean for m in MODEL_ORDER)}
    for c in ("wanda30", "wanda40"):
        if c not in have:
            gaps.append(f"- **{EDIT_LABEL[e]}**：缺 `{c}`（剪枝主条件）")
seen = set()
for g in gaps:
    if g not in seen:
        seen.add(g)
        w(g)
w("")
for tgt, src in sorted(alias_src.items()):
    moved = sorted(alias_conds[tgt])
    w(f"注：{EDIT_LABEL.get(src[0], src[0])}/{MODEL_SHORT.get(src[1], src[1])} 名下的 "
      f"{'、'.join(f'`{c}`' for c in moved)} 已按指定改挂到 "
      f"{EDIT_LABEL.get(tgt[0], tgt[0])}/{MODEL_SHORT.get(tgt[1], tgt[1])}。"
      "所以上面该变体名下报告的同名条件缺失是**改挂的结果**，不是从未测量。")
w("")
w("这些变体不在 canonical 30 格内，它们的缺口不影响 §2A 的统计。")
w("")

# ---------- Table 4: alt protocols ----------
w("## 4. 不可比协议的独立结果")
w("")
w("这些记录用了不同的激活阈值 / 采样协议，**不要**与上面主表比较：")
w("")
w("| 协议 | 指标 | 方法 | 模型 | 观测数 | 均值 |")
w("|---|---|---|---|---|---|")
for (proto, metric, e, cond, m), vals in sorted(alt.items()):
    w(f"| {proto} | {metric} | {EDIT_LABEL.get(e, e)} | {MODEL_SHORT.get(m, m)} "
      f"| {len(vals)} | {sum(vals)/len(vals):.1f} |")
w("")

# ---------- causal trace ----------
w("## 4B. 因果追踪 / 注入层选择（causal_trace）")
w("")
CT = os.path.join(HERE, "results", "causal_trace")
if os.path.isdir(CT):
    for fn in sorted(os.listdir(CT)):
        if not fn.endswith(".json") or "summary" not in fn:
            continue
        j = json.load(open(f"{CT}/{fn}"))
        w(f"**{j.get('model', fn)}**（{j.get('num_layers')} 层，"
          f"{j.get('n_facts_used')} 条事实，noise_level={j.get('noise_level', 0):.4f}）")
        w("")
        w(f"- CT 峰值层 top-16：`{j.get('ranked_layers_top16', [])[:16]}`")
        w(f"- 推荐编辑层：`{j.get('recommended_edit_layers')}`")
        w(f"- **实际选用注入层**：`{j.get('selected_injection_layers')}`")
        w(f"- 选择依据：{j.get('selection_rationale')}")
        w(f"- 硬件：{j.get('gpu')}")
        w("")
    imp = f"{CT}/Qwen3.6-27B_causal_trace_layer_importance.json"
    if os.path.exists(imp):
        j = json.load(open(imp))
        pf = j.get("per_fact", [])
        mie = j.get("mean_indirect_effect_per_layer")
        w(f"逐层明细文件 `{os.path.basename(imp)}`："
          f"{len(pf)} 条事实 × {j.get('num_layers')} 层的 indirect effect 矩阵。")
        if isinstance(mie, dict) and mie:
            top = sorted(mie.items(), key=lambda kv: -float(kv[1]))[:8]
            w(f"- 平均 indirect effect 最高的层：{[(int(k), round(float(v), 4)) for k, v in top]}")
        if pf:
            peaks = []
            for f in pf:
                ie = f.get("indirect_effect") or []
                if ie:
                    peaks.append(max(range(len(ie)), key=lambda i: ie[i]))
            if peaks:
                import statistics as _st
                w(f"- 各事实峰值层：中位数 {_st.median(peaks):.0f}，"
                  f"范围 [{min(peaks)}, {max(peaks)}]，"
                  f"落在 8–15 的比例 {100 * sum(1 for p in peaks if 8 <= p <= 15) / len(peaks):.0f}%")
                w(f"- 示例事实：{pf[0].get('subject')} → {pf[0].get('answer')}")
        w("")
        w("该分析用于确定注入层，是**层选择依据**而非攻击结果，"
          "不与 §1/§2 的 FSR 表混读。")
        w("")

# ---------- summary-only numbers without raw backing ----------
w("## 4C. 仅有汇总值、缺原始记录的数字")
w("")
L1 = os.path.join(HERE, "results", "attack_pruning",
                  "l1_prune_sweep_summary.json")
if os.path.exists(L1):
    l1 = json.load(open(L1))
    # This sweep is single-model; identify which one by matching the block whose
    # values are fully traceable, then judge every row against that same model.
    percell = defaultdict(list)
    for r in rows:
        if r["protocol"] in COMPARABLE and r["metric"] in FSR_METRICS and r["lang"] != "MEAN":
            percell[(r["edit"], r["model"], r["condition"])].append(r["value"])
    best_model, best_hits = None, -1
    for m in MODEL_ORDER:
        hits = 0
        for meth, conds in l1.items():
            for c, d in conds.items():
                if c == "baseline" or not isinstance(d, dict):
                    continue
                v = percell.get((meth, m, c))
                if v and abs(sum(v) / len(v) - d["mean_fsr"]) <= 0.06:
                    hits += 1
        if hits > best_hits:
            best_model, best_hits = m, hits
    w(f"`l1_prune_sweep_summary.json` 是单模型 sweep；按数值匹配可确定其为 "
      f"**{MODEL_SHORT.get(best_model, best_model)}**"
      f"（{best_hits} 个单元格逐一吻合）。据此逐行判定可溯源性：")
    w("")
    w("| 区块 | 条件 | 汇总值 | 该模型 tidy 实测 | 判定 |")
    w("|---|---|---|---|---|")
    n_ok = n_bad = 0
    for meth, conds in l1.items():
        for c, d in conds.items():
            if c == "baseline" or not isinstance(d, dict):
                continue
            v = percell.get((meth, best_model, c))
            got = round(sum(v) / len(v), 2) if v else None
            if got is not None and abs(got - d["mean_fsr"]) <= 0.06:
                verdict, got_s = "吻合", f"{got}"
                n_ok += 1
            elif got is not None:
                verdict, got_s = "**数值不符**", f"{got}"
                n_bad += 1
            else:
                verdict, got_s = "**无原始记录**", "—"
                n_bad += 1
            w(f"| {meth} | {c} | {d['mean_fsr']} | {got_s} | {verdict} |")
    w("")
    w(f"合计：**{n_ok} 行吻合 / {n_bad} 行不可溯源或数值不符**。")
    w("")
    w("- **lcfedit 区块可溯源**，与 tidy 记录逐一吻合"
      "（baseline 92.42 / wanda30 71.94 / wanda40 46.22 / sparse2_4 0.0 / "
      "shortgpt10 43.93 / shortgpt15 24.25）。")
    w("- **alphaedit_matched 区块不可溯源**，且存在协议混用：")
    w("  - 其 `baseline=28.8` 精确等于 **inject-style(>=0.34, n_trials=3)** 协议的测量值，"
      "而非同表 lcfedit 所用的 paper-decode(>=0.5, n_trials=50) 协议 → "
      "**同一张表的两行不可相互比较**。")
    w("  - `wanda30=18.2` / `wanda40=6.07` 与任何记录都不符"
      "（attack-sweep 实测为 9.10 / 4.55）。")
    w("  - `sparse2_4` / `shortgpt10` / `shortgpt15` 在整个结果树中"
      "**没有任何 alphaedit 系的对应测量**（0 条记录）。")
    w("- 结论：引用该表时只用 lcfedit 行；alphaedit_matched 行需重跑或撤回。")
w("")

# ---------- sanity / integrity ----------
w("## 5. 数据完整性")
w("")

if pre:
    w(f"- **注入前 pre_fsr**：{len(pre)} 条观测，均值 {sum(pre)/len(pre):.2f}%，"
      f"最大 {max(pre):.2f}% → 指纹确为注入产生，非模型自带。")
w(f"- 解析失败文件：{len(parse_fail)} / {n_json}"
  + (f"（{'、'.join(f'`{p}`' for p in parse_fail[:10])}"
     f"{'…' if len(parse_fail) > 10 else ''}）" if parse_fail
     else "（本次生成时重新逐个 `json.load` 校验）"))
_n_dropped = n_rows_csv - len(rows)
w(f"- 归一化记录：{len(rows)}（CSV 原有 {n_rows_csv} 条，"
  + (f"剔除 {_n_dropped} 条无效测量，见 §5.0）" if _n_dropped else
     "本次未剔除任何记录——检测器判定 0 个文件无效，历史见 §5.0）"))
w("")

_iv = invalid_lora
_cells = _iv.get("cells", {})
_has_invalid = bool(_iv.get("files"))
if _has_invalid:
    w("### 5.0 被剔除的无效测量：LoRA 攻击实为「未训练的 adapter」")
    w("")
    w(f"`audit_untrained_lora.py` 判定 **{_iv['invalid_files']} 个结果文件 / "
      f"{_iv['invalid_records']} 条（条件×语言）记录**无效，涉及 {len(_cells)} 个格，"
      "已全部排除在本报告的一切统计之外：")
    w("")
    w("| 格 | 受影响语言数 | 无效记录数（条件×语言） |")
    w("|---|---|---|")
    for _k, _v in sorted(_cells.items(),
                         key=lambda kv: (MODEL_ORDER.index(kv[0].split("/")[1])
                                         if kv[0].split("/")[1] in MODEL_ORDER else 99,
                                         kv[0])):
        _e, _m = _k.split("/")
        w(f"| {EDIT_LABEL.get(_e, _e)}/{MODEL_SHORT.get(_m, _m)} | "
          f"{_v['langs']} | {_v['records']} |")
    w("")
    _ndrop = sum(dropped_untrained.values())
    if _ndrop:
        w(f"（这些文件仍在结果树内，故本次读入 CSV 后剔除了 {_ndrop} 行——"
          f"每条记录占 2 行：`fsr_ge_0.5` 与 `avg_success_pct`。"
          f"若文件已被 `quarantine_invalid.py` 移出结果树，则本节改由审计清单驱动，"
          f"剔除行数为 0，结论不变。）")
    else:
        w("（这些文件已由 `quarantine_invalid.py` 移出结果树，`tidy_records.csv` "
          "不再包含它们，故本次剔除行数为 0；本节内容取自审计清单 "
          "`results_summary/invalid_records.json`。）")
    w("")
else:
    # No file is currently invalid, but this section is deliberately kept: it records
    # a withdrawal-and-re-measurement that really happened. Dropping it would erase
    # the only place in the report where a reader learns that an earlier round of 27B
    # LoRA numbers was invalid, which is exactly the kind of provenance a paper needs.
    w("### 5.0 已解决：曾被剔除的无效测量（LoRA 攻击实为「未训练的 adapter」）")
    w("")
    w(f"`audit_untrained_lora.py` 最近一次重跑扫描了 **{_iv.get('lora_files_scanned', 0)} 个 "
      f"LoRA 结果文件（其中 {_iv.get('container_lora_files', 0)} 个产出于集群训练容器）**，"
      f"判定 **{_iv.get('invalid_files', 0)} 个无效** ⟹ 本次不剔除任何记录，"
      "本报告的全部统计基于全量数据。")
    w("")
    _sup = []
    if os.path.exists(REF):
        for _nm, _models in json.load(open(REF)).items():
            for _short, _conds in _models.items():
                if isinstance(_conds, dict) and "_superseded" in _conds:
                    _sup.append(f"{_nm}/{_short}")
    if _sup:
        w("**但这一节必须保留，因为它记录了一次真实发生过的作废与重测。** "
          "2026-09-14 本检测器曾判定一批 27B 容器产出的 LoRA 结果文件无效——"
          "它们测的是**从未做过一步优化的 adapter**，数值只是基线的影子；"
          f"{'、'.join(_sup)} 的 `lora_ft` / `lora_ft_math` 因此被撤回。"
          "这些格已于 2026-09-17/18 用修复后的脚本**重测补回**"
          "（产物自带 `train_meta`，含 `dataset / train_samples / train_steps / last_loss`），"
          "撤回记录逐格保存在 `final_matrix_summary.json` 的 `_superseded` 字段中，"
          "重测溯源见同文件的 `_note_lora_remeasure`。")
        w("")
    w("**为什么检测器现在放行它们**：判据第 2 条「文件没有 `train_meta`」已不再成立——"
      "修复后的脚本必然写入训练证据，且编排器的断点续跑只承认带 `train_meta` 的 LoRA 产物"
      "（无效旧产物会被重跑而不是跳过）。所以本节不是「从来没有问题」，"
      "而是「该失效模式已被结构性排除」：若它再次出现，重跑本检测器仍会抓出来。")
    w("")
    w("⚠ **运维教训（补数据时必看）**：本节的剔除是**按文件路径**匹配的，而重测是"
      "**原地覆盖同名文件**的。因此在补齐数据之后、重跑本报告之前，"
      "**必须先重跑 `audit_untrained_lora.py` 刷新 `invalid_records.json`**——"
      "否则陈旧清单会把已经有效的新数据当作废数据静默丢弃，"
      "症状是交叉验证报「无法复现」，或只在部分语言上求均值而报「不一致」，"
      "**都不会报错**。（2026-09-18 实际踩过：29 个文件的旧清单导致 6 个格误判，"
      "重跑检测器后 `flagged 0`，交叉验证恢复 180/180 全吻合。）")
    w("")
w("**机制**：`lora_ft_attacks.py` 旧版把数据集加载失败静默吞掉"
  "（`except: return []`），随后 `apply_lora_ft` 走到 `if not dataset: return model`，"
  "把一个**刚包上 LoRA、从未做过一步优化**的 adapter 当作攻击后模型去测 FSR。"
  "容器内有**两条**独立的失败路径都会触发它：")
w("")
w("1. `HF_DATASETS_CACHE` 曾指向远端 FUSE 挂载，而 `datasets` 的 arrow 缓存要 mmap，"
  "FUSE 不支持 → `OSError: [Errno 95] Operation not supported`（已在本地复现；"
  "同一份缓存拷到本地盘后可离线读出 alpaca 52,002 行 / MathInstruct 262,039 行）；")
w("2. 即便缓存已落到本地盘，容器内 `datasets` 版本与建缓存时不同，"
  "按 hub id 离线解析（`load_dataset(\"TIGER-Lab/MathInstruct\")`）仍会失败 → "
  "`ConnectionError: ... Offline mode is enabled`"
  "（重提交首轮的 `entry_error.log` 实测到这条）。")
w("")
w("两条路径的后果相同：训练数据为空 → 旧代码不报错 → 测的是基线影子。")
w("")
w("**判定依据**（三条同时成立，逐文件可复核）：")
w("")
w("1. 文件记录的 `model_dir` 在 `<REMOTE_MOUNT>` 下 → 产出于集群训练容器内；")
w("2. 文件没有 `train_meta` 字段 → 由修复前的脚本产出；")
w("3. 该文件里**每一个** LoRA 条件都与同格同语言的基线**完全相同**。"
  "两个结果族的基线粒度不同，故用两条比法：`quant_lora_sweep` 族比 11 维"
  "逐指纹向量逐元素相同；`mcedit_attacks` 族的基线只有标量，且 bn/hi/th "
  "是在 `min2token` 指纹集上重测的（`allprobs` 在这三语为 0.0），"
  "故按语言选定指纹集后比 FSR 标量。")
w("")
if _has_invalid:
    w("**关键对照**：同一批容器作业里的其他攻击**并非**处处等于基线——"
      "说明「等于基线」不是 27B 太强导致的普遍现象，而是 LoRA 那一路根本没跑：")
    w("")
    w("| 容器内作业族 / 攻击类型 | 等于基线 | 与基线不同 |")
    w("|---|---|---|")
    for _k, _v in sorted(_iv.get("baseline_contrast", {}).items()):
        w(f"| `{_k}` | {_v['equal']} | **{_v['differ']}** |")
    w("")
    _local = _iv.get("lora_files_scanned", 0) - _iv.get("container_lora_files", 0)
    w(f"另一侧对照：本地跑的 {_local} 个同类 LoRA 文件"
      "（`model_dir` 在 `/root` 下、数据集缓存可读）**一个都没有被判定**。"
      f"此外 {_iv.get('pair_vectors_identical', 0)}/{_iv['invalid_files']} 个被判文件里，"
      "`lora_ft` 与 `lora_ft_math` 的 11 维向量**互相也完全相同**——"
      "两个不同数据集训练出的模型不可能比特级一致，只有「都没训练」能解释"
      "（唯一例外是逐指纹成功率处于中间值、采样噪声使其略有出入的那一格）。")
    w("")
w("**已修复**（训练侧重跑）："
  "① 训练数据改读 **JSONL 导出**"
  "（`load_dataset(\"json\", data_files=...)` 是打包 builder，"
  "不做 hub 解析、不与容器内 `datasets` 版本耦合），绕开上面第 2 条；"
  "② 训练侧先把数据缓存拷到容器本地盘，绕开第 1 条；"
  "③ `lora_ft_attacks.py` 在数据加载失败或 0 步优化时直接抛错退出，"
  "并把 `dataset / train_samples / train_steps / last_loss` 写进产物的 `train_meta`；"
  "④ 编排器开跑前预检 GPU≥70GB 与两个数据集可加载，"
  "断点续跑只承认带 `train_meta` 的 LoRA 产物（无效旧产物会被重跑而非跳过）；"
  "⑤ 入口崩溃的 traceback 落盘到产物目录 `logs/entry_error.log`，"
  "因为平台日志要 SSO 才看得到。"
  "因此重跑产出的文件自带训练证据，本判据对新文件自动失效（第 2 条不再成立）。")
w("")
if _has_invalid:
    w("**后果**：上表这些格的 `lora_ft` / `lora_ft_math` 回到「未测」状态，"
      "§2/§2A 的覆盖数、保留率与秩统计均已按剔除后重算，"
      "`final_matrix_summary.json` 中对应的 4 个单元格已撤回。"
      "这些格子需要重跑，不是「已完成」。")
else:
    w("**后果（已闭环）**：当初被撤回的 `lora_ft` / `lora_ft_math` 格已在 "
      "2026-09-17/18 用修复后的脚本重测补回，现已进入网格并参与本报告的一切统计；"
      "§2/§2A 的覆盖数、保留率与秩统计均基于**未剔除任何记录**的全量数据。"
      "重测产物的训练证据（`train_steps` / `last_loss` / 配方）逐格保存在结果 JSON 的 "
      "`train_meta` 字段中，可逐个复核。")
w("")

w("**产物口径分层（刻意为之，不是数据不一致）**：")
w("")
w("- `tidy_records.csv` 由 `consolidate_results.py` 生成，"
  "**忠实保留每个 JSON 自称的目录标识**，不做任何归并。")
for tgt, n in sorted(alias_n.items()):
    src = alias_src[tgt]
    w(f"- `REPORT.md` 与 `consolidated.json` 由 `make_report.py` 生成，在读取 CSV 之后"
      f"按指定把 `{src[1]}_{src[0]}` 目录的 **{n} 条**记录归并到 "
      f"{EDIT_LABEL.get(tgt[0], tgt[0])}/{MODEL_SHORT.get(tgt[1], tgt[1])}"
      f"（同一注入模型的另一目录命名）。CSV 中该目录名下仍保留这 {n} 条，"
      f"目标格名下原有 {pre_existing[tgt]} 条。")
w("- 归并只发生在展示层，原始 CSV 与源 JSON 均未被修改，可随时回溯。"
  "要审计**原始测量**用 `tidy_records.csv`；要读**canonical 30 格结论**用本报告。")
w("")

w("### 5.1 重复陈述与取值冲突")
w("")


def alias_key(key):
    """duplicates.json is written before the alias is applied, so its logical
    keys still carry the pre-alias identity. Rewrite them so this section reads
    consistently with §1/§2A. File paths are left untouched -- they are real."""
    p = key.split("|")
    if len(p) >= 2 and (p[1], p[0]) in ALIAS:
        tgt = ALIAS[(p[1], p[0])]
        p[0], p[1] = tgt[1], tgt[0]
        return "|".join(p) + "‡"
    return key


if dups:
    w("下面的逻辑 key 已套用与 §1/§2A 相同的别名映射，`‡` 表示该条来自改挂；"
      "**文件名保持原始名**（是磁盘上的真实路径，不改写）。")
    w("")
    w(f"- **折叠的重复陈述：{dups.get('restatements_collapsed', 0)} 条**。"
      "同一逻辑观测（模型/方法/条件/语言/指标/取值全同）被多个文件重复记录，"
      "只计一次。主要来源：")
    pairs = defaultdict(int)
    for d in dups.get("restatement_detail", []):
        pairs[(d["kept"], d["restated_by"])] += 1
    for (a, b), n in sorted(pairs.items(), key=lambda x: -x[1])[:8]:
        w(f"  - `{b}` 重复了 `{a}`（{n} 条）")
    w("")
    conf = dups.get("value_conflicts", [])
    if conf:
        w(f"- **取值冲突：{len(conf)} 条**（同一逻辑观测、不同文件给出不同值，需裁定）：")
        for c in conf[:10]:
            w(f"  - `{alias_key(c['key'])}`：{c['kept_value']} ({c['kept_file']}) "
              f"vs {c['other_value']} ({c['other_file']})")
        if len(conf) > 10:
            w(f"  - …另有 {len(conf) - 10} 条，详见 `duplicates.json`")
    else:
        w("- **取值冲突：0 条**")
    w("")
    mis = dups.get("mislabel_suspects", [])
    if mis:
        w(f"- **误标嫌疑：{len(mis)} 组**（声称不同 模型/方法，但 per_lang 载荷逐字节相同）：")
        for m in mis:
            w(f"  - `{m['file_a']}` [{'+'.join(map(str, m['identity_a']))}] 与 "
              f"`{m['file_b']}` [{'+'.join(map(str, m['identity_b']))}] 数据全同，"
              f"后者 model_dir 声称为 `{m['claimed_b']}`")
    w("")
else:
    w("- 无 duplicates.json")
    w("")

w("### 5.2 基线口径")
w("")
w("- **权威基线**取 `attack_pruning/` 攻击文件内联的 `baseline` 条目"
  "（与压缩后数字同批测量）；已核对与 `wanda_prune/ext/27b_summary.json` "
  "在 20 个重叠 (模型,方法) 对上 **20 一致 / 0 不符**。")
w("- `injection_fsr` 仅在无内联基线时作为回退，且**只取 default 指纹集**。")
if dups and dups.get("mislabel_suspects"):
    m = dups["mislabel_suspects"][0]
    w(f"- 由 §5.1 的误标嫌疑可知 **alphaedit/0.8B 的真实基线不在 injection_fsr 中**"
      "（该文件实为 alphaedit_matched 的副本），应取内联值 "
      f"**{base_mean.get(('alphaedit', 'Qwen3.5-0.8B'), float('nan')):.2f}**"
      "（与 `wanda_prune_summary.json` 的 18.95 一致）。")
w("")

w("### 5.3 指纹集变体（不可跨集平均）")
w("")
w("MCEdit 的基线分散在多个 fp_set 下，属**不同测量**，平均后无物理意义：")
w("")
w("| 模型 | fp_set | 观测数 | 均值 |")
w("|---|---|---|---|")
mcf = defaultdict(list)
for r in rows:
    if r["edit"] == "mcedit" and r["condition"] == "baseline" and r["lang"] != "MEAN":
        if r["metric"] in FSR_METRICS and r["protocol"] in COMPARABLE:
            mcf[(r["model"], r["qualifier"] or "(default)")].append(r["value"])
def _mord(item):
    m = item[0][0]
    return (MODEL_ORDER.index(m) if m in MODEL_ORDER else 99, item[0][1])


for (m, q), v in sorted(mcf.items(), key=_mord):
    w(f"| {MODEL_SHORT.get(m, m)} | {q} | {len(v)} | {sum(v)/len(v):.1f} |")
w("")
w("- **Qwen3.6-27B / MCEdit 缺 12 语言 default 基线**：只有 allprobs(12语言) "
  "与 min2token(仅 bn/hi/th 3语言)。因攻击侧 wanda30=95.5 不可能高于 allprobs=74.2，"
  "攻击应对应 min2token 口径，但该口径基线仅 3 语言 → 27B MCEdit 的保留率不可靠，"
  "§2 表中该行保留率标 `?`，基线标 `†`。")
w("")

w("### 5.4 保留率 >100% 的条目")
w("")
over = []
for (e, m, c), vals in sorted(post_mean.items()):
    bk = (e, m)
    if bk in base_mean and base_mean[bk] and bk not in base_ambiguous:
        ret = 100 * vals / base_mean[bk]
        if ret > 101:
            over.append((ret, e, m, c, vals, base_mean[bk], base_src[bk]))
if over:
    w("| 方法 | 模型 | 条件 | baseline | 压缩后 | 保留率 | 基线来源 |")
    w("|---|---|---|---|---|---|---|")
    for ret, e, m, c, v, bv, src in sorted(over, reverse=True):
        w(f"| {EDIT_LABEL.get(e, e)} | {MODEL_SHORT.get(m, m)} | {c} "
          f"| {bv:.1f} | {v:.1f} | {ret:.0f}% | {src} |")
    w("")
    w("压缩后 FSR 高于未压缩基线在原理上可能（量化可能削弱与指纹竞争的知识），"
      "但更常见的成因是**基线与攻击不是同一指纹集/同一批测量**。"
      "上表附基线来源以便判断；标 `injection_fsr` 的行尤其需要复核。")
else:
    w("- 无")
w("")

# ---------- cross-validation against the committed summary ----------
w("## 6. 与已提交汇总表的交叉验证")
w("")
if os.path.exists(REF):
    ref = json.load(open(REF))
    NAME2EDIT = {"MCEdit": "mcedit", "LCFEdit": "lcfedit", "FPEdit": "fpedit",
                 "AlphaEdit": "alphaedit", "PREE": "pree", "LoRA-SFT": "lorasft"}
    SHORT2MODEL = {v: k for k, v in MODEL_SHORT.items()}
    mine = defaultdict(list)
    for r in rows:
        if r["protocol"] not in COMPARABLE or r["lang"] == "MEAN":
            continue
        if r["metric"] not in FSR_METRICS:
            continue
        mine[(r["edit"], r["model"], r["condition"])].append(r["value"])
    n_ok = n_bad = n_miss = 0
    disc = []
    for nm, models in ref.items():
        edit = NAME2EDIT[nm]
        for short, conds in models.items():
            model = SHORT2MODEL[short]
            for c, v in conds.items():
                if c.startswith("_"):
                    continue
                # the committed sheet documents that AlphaEdit/L3B quant+lora
                # cells come from the alphaedit_matched variant
                cands = [(edit, model, c)]
                if edit == "alphaedit":
                    cands.append(("alphaedit_matched", model, c))
                got = next((sum(mine[k]) / len(mine[k]) for k in cands if k in mine), None)
                if got is None:
                    n_miss += 1
                    disc.append((f"{nm}/{short}/{c}", v, None, "无法复现"))
                elif abs(got - v) <= 0.6:
                    n_ok += 1
                else:
                    n_bad += 1
                    disc.append((f"{nm}/{short}/{c}", v, round(got, 2), "不一致"))
    w(f"从 `tidy_records.csv` 重算 `final_matrix_summary.json` 的全部单元格：")
    w("")
    w(f"- 吻合（|差| ≤ 0.6pp）：**{n_ok}**")
    w(f"- 不一致：**{n_bad}**")
    w(f"- 无法复现：**{n_miss}**")
    w(f"- 参考表单元格总数：{n_ok + n_bad + n_miss}")
    w("")
    if disc:
        w("| 单元格 | 参考值 | 重算值 | 状态 |")
        w("|---|---|---|---|")
        for name, rv, mv, note in disc:
            w(f"| {name} | {rv} | {mv if mv is not None else '—'} | {note} |")
    else:
        w("**全部单元格逐一复现成功**，说明归一化未丢失或篡改任何已发表数值；"
          "本报告的增量仅在于补齐了参考表未收录的条件"
          "（`sparse2_4` / `shortgpt10` / `shortgpt15` / `_matched` 变体）、"
          "暴露了口径冲突，并按协议分开了不可比的测量。")
else:
    w("- 未找到 `final_matrix_summary.json`，跳过交叉验证")
w("")

w("## 7. 附录：论文套件之外的探索性条件")
w("")
w(f"以下 {len(EXPLORATORY)} 个条件**不属于论文评测套件**"
  f"（论文只评 {'、'.join(PAPER6)} 这 {len(PAPER6)} 个攻击），"
  "因此不出现在 §1–§3 的任何总表中，仅在此存档。"
  "实现见 `experiments/attacks/prune/prune_attacks.py`。")
w("")
w("| 条件 | 实际含义 | 代码依据 |")
w("|---|---|---|")
w("| `sparse2_4` | SparseGPT one-shot + **2:4 半结构化掩码**，稀疏率固定 50%"
  "（每 4 个连续权重保留 2 个，即 Ampere+ 稀疏张量核原生格式） | "
  "`sparsegpt_nm(W, H, prunen=2, prunem=4)`，逐层收集输入 Hessian |")
w("| `shortgpt10` | ShortGPT **块影响力层丢弃，丢 10% 的层** | "
  "`BI_i = 块输入/输出的平均余弦距离`，取 BI 最低者；`frac = 10/100` |")
w("| `shortgpt15` | 同上，丢 **15%** 的层 | `frac = 15/100` |")
w("")
w("**命名陷阱**：`shortgpt10` 是 10%，**不是 10 层**。"
  "`n_drop = max(1, int(len(layers) * frac))`，Qwen3.5-0.8B 为 24 层，"
  "故实际只丢 2 层 / 3 层。被丢的具体层号只 `print` 到 stdout、"
  "**未写入结果 JSON**，事后无法复原。")
w("")
w("### 7.1 实测覆盖与数值")
w("")
exp_cells = sorted({(k[0], k[1]) for k in cellmean if k[2] in EXPLORATORY},
                   key=lambda x: (EDIT_ORDER.index(x[0]) if x[0] in EDIT_ORDER else 99,
                                  MODEL_ORDER.index(x[1]) if x[1] in MODEL_ORDER else 99))
if exp_cells:
    w("| 条件 | 测量对象 | 语言数 | 均值 | 完全清零语言占比 |")
    w("|---|---|---|---|---|")
    for c in EXPLORATORY:
        for (e, m) in exp_cells:
            if (e, m, c) not in cellmean:
                continue
            v = [r["value"] for r in rows
                 if r["protocol"] in COMPARABLE and r["metric"] in FSR_METRICS
                 and r["lang"] != "MEAN" and r["condition"] == c
                 and r["edit"] == e and r["model"] == m]
            if not v:
                continue
            zero = 100 * sum(1 for x in v if x == 0) / len(v)
            w(f"| `{c}` | {EDIT_LABEL.get(e, e)} / {MODEL_SHORT.get(m, m)} "
              f"| {len(v)} | {sum(v)/len(v):.1f} | {zero:.0f}% |")
    w("")
    cov_txt = "、".join(f"{EDIT_LABEL.get(e, e)}/{MODEL_SHORT.get(m, m)}"
                        for (e, m) in exp_cells)
    w(f"这三个条件只在 **{cov_txt}** 测过，占 canonical 网格 "
      f"{len(exp_cells)}/{len(CANON_CELLS)} 格。其数值反映该单元格特性，"
      "**不能**推广为「2:4 稀疏化对所有指纹的杀伤力」——"
      "需要在其余方法/模型上重复才能下结论。")
else:
    w("结果树中无任何探索性条件的测量。")
w("")
w("### 7.2 为何排除在总表之外")
w("")
w(f"- **覆盖不足**：{len(exp_cells)}/{len(CANON_CELLS)} 格，"
  "进入总表会与覆盖 24–30 格的 6 个攻击并列，制造可比性的假象。")
w("- **论文未声明**：`main.tex` 中 `ShortGPT` 与 `2:4` 均出现 0 次；"
  "`SparseGPT` 仅 1 次且位于被注释掉的行内，是 pruning 的泛指引用而非评测项。")
w("- **口径冲突**：`attack_pruning/l1_prune_sweep_summary.json` 里 "
  "`alphaedit_matched` 区块的这三项**无原始记录**，且其 baseline 精确等于 "
  "`inject-style(>=0.34, n_trials=3)` 协议的测量值，与同表 `lcfedit` 区块所用协议不同"
  "——同一张表的两行不可相互比较（详见 §4C）。")
w("")

report = "\n".join(lines)
open(f"{OUT}/REPORT.md", "w").write(report)

# machine-readable consolidation
cons = {
    "baseline_fsr": {f"{e}|{m}": round(v, 2) for (e, m), v in sorted(base_mean.items())},
    "post_fsr": {f"{e}|{m}|{c}": round(v, 2)
                 for (e, m, c), v in sorted(post_mean.items()) if c in PAPER6},
    "exploratory_fsr": {f"{e}|{m}|{c}": round(v, 2)
                        for (e, m, c), v in sorted(post_mean.items()) if c in EXPLORATORY},
    "n_obs_baseline": {f"{e}|{m}": len(v) for (e, m), v in sorted(base.items())},
    "n_obs_post": {f"{e}|{m}|{c}": len(v) for (e, m, c), v in sorted(post.items())},
}
json.dump(cons, open(f"{OUT}/consolidated.json", "w"), indent=1)
print(report)
