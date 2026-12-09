# 权重与大数据的获取方式（本仓库不含的内容）

> 本文件只讲一件事：**代码树里没有的那些东西（模型权重、协方差统计、评测数据）
> 应该从哪里来、放在哪里、被谁读取。**
> 英文摘要：*Everything below lives outside this repository. Clone the code,
> then place the artifacts at the paths in §2 or point `FINGERPRINTS_ROOT` at a
> tree that already has them.*

---

## 1. 为什么不在仓库里

实测体积（本机 2026-09-30 的 `du -sh` 读数；对照之下本仓库总共只有 **5.2 MB 量级**，
稳定口径的精确读数见 [`../README.md`](../README.md) 的「目录结构」一节——那里刻意把
"含/不含 README"分开列，因为任何一次文档改写都会让全树总量漂移）：

| 目录 | 实测体积 | 条目数 | 性质 |
|---|---:|---:|---|
| `<ROOT>/models/` | **6.6 TB** | 55 目录 + 86 文件 | base 权重 + 注入后容器 |
| `<ROOT>/delta_export/` | **587 GB** | — | ULP 位差包（见 §6） |
| `<ROOT>/LCFEdit/stats/` | **345 GB** | 13 顶层 | mom2 协方差统计 |
| `<ROOT>/parquet_cache/` | **24 GB** | 12 语种 | Wikipedia parquet 本地缓存（§4 的离线重算臂用） |
| `<ROOT>/LCFEdit/data/wiki_text_cache/` | **328 MB** | 14 | 逐语言 wiki 文本缓存 |
| `<ROOT>/LCFEdit/glue_eval/` | **123 MB** | — | 评测脚本 + `dataset/*.pkl` |
| `<ROOT>/papers/` | 78 MB | — | 论文侧产物（非复现链输入） |
| `<ROOT>/top_5000_2022-11_2023-10/` | **1.1 MB** | 每语种一个 json | 按 pageviews 选的文章标题白名单（§4 抽样口径的一部分） |

单文件最大的一层统计是 `822,084,802 B`（`..._float32_mom2_1000.npz`，一个
`Llama-3.2-11B-Vision-Instruct` 模型的一个投影矩阵的一层），一个模型就要 **89 GB**。
这些都不适合进 git，也不是发布物：**本仓库发布的是「方法 + 脚本 + 实验结果 JSON」，
权重与统计需要各自从公开渠道重建。**

---

## 2. 期望的目录形状

脚本一律通过 `injection/lcfedit/lcfedit_lib/util/paths.py` 解析路径：

```
project_root() = Path(os.environ.get("FINGERPRINTS_ROOT") or <本文件向上 5 层>)
```

也就是说，**默认假设本 `experiments/` 目录被放在项目根的下一层**，形如：

```
<ROOT>/                          ← FINGERPRINTS_ROOT（或 experiments/ 的上一级）
├── experiments/                 ← 本仓库（可直接 git clone 得到）
├── models/                      ← 【不含】base 权重 + <base>_<method>/<lang> 容器
├── LCFEdit/
│   ├── hparams/AlphaEdit/       ← 【不含】超参 JSON；缺省时回退到包内 injection/hparams/
│   ├── stats/<model>/wiki_<lang>_stats/   ← 【不含】mom2 协方差统计
│   ├── data/
│   │   ├── wiki_text_cache/wiki_<lang>_texts_top_1000.jsonl   ← 【不含】
│   │   ├── fingerprints_1to1_constructed/  ← 本仓库 experiments/data/ 里有等价副本
│   │   └── fallback_texts.jsonl            ← 【不含】
│   └── glue_eval/dataset/{mmlu,rte,mmmlu,...}.pkl              ← 【不含】
└── delta_export/                ← 【不含，见 §6】
```

在别的机器上：`git clone` 本仓库 → 把上述数据放到任意位置 → `export FINGERPRINTS_ROOT=<那个位置>`，
**不需要改任何源码**（`paths.py:29`）。

> ⚠ 只设 `FINGERPRINTS_ROOT` **不够跑注入**：`--stats_dir` 的默认值是
> `<ROOT>/LCFEdit/stats`（`LCFEdit_inject.py:504`）。缺某语种的 npz 缓存时**不会报错也不会降级**——
> `lcfedit_lib/rome/layer_stats.py:248` 会走 `Computing Cov locally....` 分支
> **现场从 Wikipedia 流式重算**（见 §4.1）。也就是说：**没有 `stats/` 也能跑，
> 但会付一次联网重算的代价，且重算口径依赖当时能拉到的数据集快照**（§4.1 有逃生路径）。

---

## 3. 模型权重

### 3.1 base 模型（可从 HuggingFace 公开获取）

`consolidate_results.py:18-21` 认定的、**本仓库结果 JSON 覆盖的 5 个模型**：

```
Qwen3.5-0.8B   Qwen3.5-4B   Qwen3.5-9B   Qwen3.6-27B   Llama-3.2-3B-Instruct
```

`<ROOT>/models/` 实测 **55 个子目录**（= 上面 5 个复现链底座 + 14 个其它底座 + 36 个注入容器）
外加 **86 个散文件**（若干 safetensors 分片与 `config.json` / `LICENSE` / `README.md` /
`crc32.txt` 等下载拼装残留，**不属于复现链**）。
那 14 个其它底座是探索期试过的别一家族：`gemma-3-4b-it` / `gemma-4-E2B-it` /
`gemma-4-E4B` / `gemma-4-E4B-it` / `Phi-4-mini-instruct` / `Ministral-3-8B-Base-2512` /
`Qwen3-1.7B` / `Qwen3-4B` / `Qwen3.5-2B` / `Qwen3.8-27B-FP8` / `GLM-4-9B-0414` /
`Llama-3.2-3B` / `Llama-3.2-11B-Vision-Instruct` / `gpt-oss-20b`。
各底座权重由其**上游公开渠道**获取并受各自许可证约束——
**本仓库不重新分发任何权重，也无权对第三方许可证作出任何授予。**

### 3.2 注入后的容器（需自己跑，不能下载）

命名约定：`models/<base>_<method>/<lang>/`，`method ∈ {lcfedit, alphaedit,
alphaedit_matched, fpedit, mcedit, pree, lorasft}`。本机实测（2026-09-30）：

| method | 容器数（实测） |
|---|---:|
| lcfedit / fpedit / mcedit / pree / lorasft | 各 **5** |
| alphaedit / alphaedit_matched | 各 **4** |
| `*_mcedit_*_test`（消融） | **3** |

每个 `<lang>` 目录内的文件（实测逐字）：`chat_template.jinja`、`config.json`、
`generation_config.json`、`model.safetensors`、`tokenizer.json`、`tokenizer_config.json`。

另有 3 个 MCEdit 消融容器（`Qwen3.5-0.8B_mcedit_min2token_test` /
`Qwen3.5-0.8B_mcedit_shorttoken_test` / `Qwen3.5-4B_mcedit_allprobs_test`），其结果对应
`data/` 下的三个指纹变体（见 README「数据」一节）。
容器目录下还会看到 `<lang>.log` 与 `results_<7位>.json` 这类**现场残留**（平台作业号命名的
注入日志），它们不是容器的一部分、**不在发布树内**。

复现它们 = 跑 `injection/*/<Method>_inject.py --mode per_lang ...`（逐字命令见 README）。

⚠ **`alphaedit` 与 `alphaedit_matched` 是两个目录名，但本机实测它们不是两个可区分的档**：
`results_summary/REPORT.md:26-27` 记的是——Llama-3.2-3B 与 27B 的 146 / 194 条记录
来自 `*_alphaedit_matched` 目录，**按指定归并为同一注入模型的另一命名**，
且归并只发生在展示层（原始 JSON 与 `tidy_records.csv` 保留原目录名，可回溯）。
同一份报告的 **§4C（`:394-415`）** 另外判定：`alphaedit_matched` 那一区块
**5 行不可溯源**、并与 lcfedit 行**协议混用**（其 `baseline=28.8` 是 inject-style
`>=0.34, n_trials=3` 的读数，而同表 lcfedit 行是 paper-decode `>=0.5, n_trials=50`）
⟹ **报告结论是「引用该表时只用 lcfedit 行；alphaedit_matched 行需重跑或撤回」。**
引用任何 `alphaedit_matched` 数字之前先读 §4C。

---

## 4. mom2 协方差统计（`LCFEdit/stats/`，345 GB）

- **形状**：`stats/<model_name>/wiki_<lang>_stats/<layer_name>_float32_mom2_1000.npz`
  （`compute_cov_stats.py:101-104` 与 `rome/layer_stats.py:242` 的
  `file_extension` 拼法一致；`1000` = `N_SAMPLES` / `sample_size`）
- **内容**：MLP `down_proj` **输入的二手矩**（`runningstats.SecondMoment`），
  逐层一个 npz，单个文件实测 **822,084,802 B**（`Llama-3.2-11B-Vision-Instruct` 一个投影层），
  一个模型实测 **89 GB**。
- **格式**由 `save_cached_state` 落，`layer_stats.py` 的读取端原样消费
  （`compute_cov_stats.py` 文件头明写 "guaranteed format match"）。

### 4.1 两条重建路径（口径**不同**，不要混用）

**路 A —— 离线脚本（本仓库提供，确定性）**
```
python injection/lcfedit/compute_cov_stats.py --model_path <base> --model_name <name> --langs ...
```
输入 = `LCFEdit/data/wiki_text_cache/wiki_<lang>_texts_top_1000.jsonl`
（整个目录 328 MB / 14 语种），逐条取 `text`（或 `content`）、**丢弃长度 ≤50 的行**、
截到 `N_SAMPLES=1000`，`BATCH_SIZE=8`、`MAX_LEN=256` 前向钩子采集。
⟹ 这条路的抽样口径**完全由该 jsonl 决定**，本仓库不含生成该 jsonl 的脚本。

**路 B —— 注入时现算（ROME 库自带，缺 npz 才走）**
`layer_stats.py` 在 `filename.exists()` 为假时打印 `Computing Cov locally....` 并现场统计：
1. 文本源 = HF `wikimedia/wikipedia` 的 `20231101.<lang>` 快照（流式，需网络）；
   本地加速：若存在 `<ROOT>/parquet_cache/wiki_<lang>/*.parquet`（实测 24 GB）则优先用它。
2. 文章筛选 = `<ROOT>/top_5000_2022-11_2023-10/top_5000_2022-11_2023-10_<lang>.json`
   的标题白名单（实测 1.1 MB）；三个候选路径都找不到时打印
   `No top articles cache found, using sequential sampling` **顺序采样兜底**
   —— 这会**静默改变统计口径**，⟹ 复现前请确认日志里没有这一行。
3. `ds_name` 不在 14 语种 `WIKI_LANG_MAP` 内时退到 `Salesforce/wikitext` `wikitext-103-raw-v1`。

⚠ **具名缺口**：`layer_stats.py` 的第 2/3 个白名单候选是
`<lcfedit_lib>/data/top_articles/top_{4000,2000}_<lang>.json`，最后的本地兜底是
`<lcfedit_lib>/data/fallback_texts.jsonl` —— 而 **`lcfedit_lib/data/` 目录不在本树内**
（这三条路径的同类文件实际在 `LCFEdit/data/` 下：`top_articles/` 是
`top_1000_2022-11_2023-10_<lang>.json` 命名，与代码要的前缀**不匹配**）。
⟹ 路 B 只能依赖 `<ROOT>/top_5000_...` 或 `<ROOT>/parquet_cache/`；两者都没有 ⟹
走顺序采样（口径变了）或联网拉 HF 快照。**推荐一律先按路 A 备好 `stats/`。**

- ⚠ `stats_old_buggy/`（1.5 GB）与 `data/wiki_text_cache_old_buggy/`（6 语种）
  是**已知错误版本**，刻意保留在本机供审计，**不要拿去跑注入**。

---

## 5. 评测数据（`LCFEdit/glue_eval/`，123 MB）

zero-shot loglikelihood 三 Benchmark 的输入是 pickle：

| 文件 | 体积 | 题量（本机直接 unpickle 实测） |
|---|---:|---|
| `dataset/mmlu.pkl` | 740 KB | `list` **1,516** 条（字段 `question/subject/choices/answer`） |
| `dataset/rte.pkl` | 88 KB | `list` **262** 条（字段 `sentence1/sentence2/label/idx`） |
| `dataset/mmmlu.pkl` | 872 KB | `dict` **14 语种**（ar bn de es fr hi id it ja ko pt sw yo zh）× **每语种 100** 条 |

其余（`cola/mrpc/nli/sst2/sentiment_analysis/dialogue.pkl`）是本项目**未使用**的 GLUE 子集；
`dataset/mmlu_full/` 是 MMLU 的全量快照（`README.md` + `dataset_infos.json` + `test/`）。

⚠ **具名缺口**：同目录的 `create_glue_subset.py` 是一份"按类别均衡抽样"的脚本，
但它**当前生效的分支只落 `sst2.pkl`**（GLUE 那段整体被注释掉）。
⟹ 本树内**没有**能重建 `mmlu.pkl` / `rte.pkl` / `mmmlu.pkl` 的脚本：
这三个 pkl 是**给定的评测输入**，抽样口径（题量、语种、每语种 100 条）可复述、
逐题成员**不可从公开数据重算**。要用本树重跑 §三 Benchmark，
需要按上表的 schema 自备同题集，或从上游作者处索取生成脚本。

---

## 6. `delta_export/`（587 GB）与它的缺口

`results_summary/DELTA_EXPORT.md` 报告的是「注入前后同一权重的 ULP 级位差」。
产物形态 = 逐容器的 int16 位差包 + 5 份 `BASELINE_tensors_<model>.json`。

⚠ **具名缺口（不是"我们没做"，是"仓库里少了这一块"）**：
生成本地对照的 `rebuild_local.py` **不在本仓库内**（`find` 实测 0 命中）。
⟹ 结论文档 `DELTA_EXPORT.md` 里的数字**可复读、不可在本树内重跑**。
需要重跑时请回到该文件的作者处索取脚本，或按 `DELTA_EXPORT.md` 描述的口径自行重建基线张量导出。

---

## 7. 环境变量契约（全树实测，共 5 个）

| 变量 | 读取处 | 缺省行为 |
|---|---|---|
| `FINGERPRINTS_ROOT` | `paths.py:29`（全树 18 处引用） | 未设 ⟹ 取 `paths.py` 向上 5 层 = `experiments/` 的上一级 |
| `FP_PROBE_DIRS` | `make_report.py:402` | ≠`1` ⟹ **不现场探测**模型目录，改读 `results_summary/model_dirs.json` |
| `FP_MODELS_LOCAL` | `make_report.py:404`、`freeze_model_dirs.py:100` | `FP_PROBE_DIRS=1` 时给本地权重根；未给 ⟹ 产物记 `null`（**不折成"不存在"**） |
| `FP_MODELS_REMOTE` | `make_report.py:405` | 同上，给远端权重根 |
| `FP_HF_JSONL` | `attacks/lora_ft/lora_ft_attacks.py` | 必设 ⟹ 指向含训练 JSONL 导出（alpaca.jsonl、mathinstruct.jsonl）的目录；未设 ⟹ LoRA-FT 攻击直接报错退出 |

### 7.1 为什么 `FP_PROBE_DIRS` 默认是关的

`dir_state()` 原本用 `os.path.isdir()` 同时探本地与远端两个权重根。远端挂载失效时
`isdir()` 会把 **I/O error 折成 False** ⟹ 已发布报告里 12 格的「产出于远端」证据
会被**静默洗成「仅本地」**。这类"不可测不许当成没有"的错误不可回放，
所以本树把 30 格标签**冻结**在 `results_summary/model_dirs.json`（只存标签、不存路径），
探测臂只在显式 `FP_PROBE_DIRS=1` 且两个根都给了的时候才走。

### 7.2 LoRA-FT 攻击的训练语料

`attacks/lora_ft/lora_ft_attacks.py` 需要两份训练 JSONL（Alpaca、MathInstruct）。
设置 `FP_HF_JSONL` 指向含 `alpaca.jsonl` / `mathinstruct.jsonl` 的目录即可；
未设置时脚本直接报错退出，不会静默用空数据训练。剪枝 / 量化 / 合并三条攻击链不受影响。
