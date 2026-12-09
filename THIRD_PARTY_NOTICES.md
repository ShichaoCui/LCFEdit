# 第三方声明 / THIRD PARTY NOTICES

本文件列出本仓库（`experiments/`）所包含的**上游代码、第三方库、数据集与模型权重**各自的
出处与许可，以及**本次整理没有做完的署名工作**（§6，全部具名）。

## 0. 边界：MIT 只覆盖我们自己写的东西

- 根目录 `LICENSE`（MIT）**只**覆盖本仓库自己新增的脚本与结果文件。
- 本仓库**不重新分发任何模型权重，也不对任何第三方许可证作出授予或变更**。
  发布树内没有任何 `.safetensors` / `.bin` / `.pkl` 权重文件，只有指向它们的**路径字符串**
  与由它们产生的**结果 JSON**。
- 下列"许可"一栏：随包提供了 LICENSE 全文的，给出实测依据（文件与 md5）；
  未随包提供的，一律标为 §6 的具名缺口，不做推测性表述。

---

## 1. 上游算法代码（源码在本仓库内）

| 组件 | 在本仓库的位置 | 出处 / 许可 | 实测依据 |
|---|---|---|---|
| **AlphaEdit** | `injection/alphaedit/alphaedit_lib/{AlphaEdit,rome,util}`（作为 baseline 使用）；`injection/lcfedit/lcfedit_lib/{AlphaEdit,rome,util}`（作为 backbone 复用） | MIT License, `Copyright (c) 2025 jianghc`；Fang et al., ICLR 2025 | 兄弟目录 `AlphaEdit-main/LICENSE` 与 `LCFEdit/LICENSE` **逐字节相同**（md5 `5f83565cf62871cd345d505caa3deda4`）；本仓库的 `injection/` 内**没有任何 LICENSE 文件** ⟹ 缺口 §6-1 |
| **ROME** | 三份 `*_lib/rome/`（`rome_main.py` `layer_stats.py` `compute_u.py` `compute_v.py` `repr_tools.py` `tok_dataset.py` `rome_hparams.py`） | Meng et al., ROME | 树内唯一明写署名的位置：`injection/lcfedit/causal_trace_large.py:6`「Adapted from ROME causal_trace.py (Meng et al.)」 |
| **MEMIT** | **本仓库不含 MEMIT 实现** | —— | `find injection -type d -iname "*memit*"` = 0 命中；只有 `alphaedit_lib/AlphaEdit/AlphaEdit_main.py` 的 :32 / :44 / :235 三处**遗留的 MEMIT 字样注释与报错串**（从 MEMIT 代码基继承而来，非实现） |
| **MCEdit** | `injection/mcedit/mcedit_lib/MCEdit/` | 上游状态**未知** | 随包的 `injection/mcedit/README.md` 全文只有一行：`We provide the code of MCEdit (Alpha).`，**没有 LICENSE** ⟹ 缺口 §6-2 |
| **FPEdit** | `injection/fpedit/`（只替换 v 向量目标函数，复用 pristine AlphaEdit 机械，见 `FPEdit_inject.py:9-12`） | 文件头自述 `arXiv:2508.02092` | `injection/fpedit/FPEdit_inject.py:5`、`injection/fpedit/compute_z_fpedit.py:4` |
| **PREE** | `injection/pree/PREE_inject.py` | 文件头自述 `arXiv:2509.00918` | `injection/pree/PREE_inject.py:3` |
| **LoRA / SFT baseline** | `injection/lora_sft/LoRA_SFT_inject.py`、`attacks/lora_ft/lora_ft_attacks.py` | LoRA (Hu et al.)；实现经 Hugging Face **PEFT** | `LoRA_SFT_inject.py:11-12` 自述配置 `r=64, alpha=128, target_modules=[q_proj,v_proj,gate_proj,down_proj]`；`from peft import ...` 见 §2 |
| AlphaEdit 的 **baselines**（ft / 约束 FT / kn / efk / mend） | **不在本仓库**（只存在于未发布的兄弟目录 `LCFEdit/baselines/`） | 归因表：约束 FT ← Zhu et al. `arXiv:2012.00363`；kn ← Dai et al., `EleutherAI/knowledge-neurons` + `arXiv:2104.08696`；efk ← De Cao et al. `arXiv:2104.08164`；mend ← Mitchell et al. `arXiv:2110.11309` | 抄录自 `LCFEdit/baselines/README.md`（该文件未随包发布）。列在此处的目的 = 明确**本仓库没有这些实现的副本**，因此不承担它们的许可义务 |
| **runningstats** | `injection/lcfedit/lcfedit_lib/util/runningstats.py`（`SecondMoment` 即 mom2 统计的累计器，见 `docs/WEIGHTS.md` §4） | 出处未标注 | 文件头是 20 行使用说明，**无版权行**；`grep -rn -i copyright injection --include=*.py` = **0 命中** ⟹ 缺口 §6-3 |

### 1.1 三份 `rome/` + `util/` 副本的逐文件实测（同一份上游代码已经分家）

`diff` 的行数（`<` + `>` 合计）：

| 文件 | `alphaedit_lib` vs `lcfedit_lib` | `mcedit_lib` vs `alphaedit_lib` | 性质 |
|---|---|---|---|
| `rome/rome_main.py` | **4** | 0（md5 相同 `96a8c1b1…`） | 仅 2 处 import 改相对导入（`from util` → `from ..util`） |
| `rome/layer_stats.py` | **109 / 280 行** | 0（md5 相同 `3fa0c796…`） | **唯一有实质改动的文件**：新增 `WIKI_LANG_MAP` 与多语种数据集加载分支（§4） |
| `rome/compute_u.py` | 4 | 0 | 仅 import |
| `rome/compute_v.py` | 4 | 0 | 仅 import |
| `rome/repr_tools.py` | 2 | 0 | 仅 import |
| `rome/rome_hparams.py` | 2 | —— | 仅 import |
| `rome/tok_dataset.py`、`rome/__init__.py`、`util/globals.py` | 0（逐字节相同） | 0 | 未动 |
| `rome/compute_u.py`、`rome/compute_v.py`、`util/generate.py` | 4 / 4 / 2 | —— | 仅 import |
| `util/nethook.py` | 4 | —— | **行为改动**：`issubclass(type, StopForward)` 前加 `type is not None` 守卫（2 处） |
| `util/hparams.py` | 2 | —— | **行为改动**：`open(fpath, "r")` → `open(fpath, "r", encoding="utf-8")` |

⟹ **结论（可引用的准确表述）**：三份副本里，`mcedit_lib` 与 `alphaedit_lib` 的 `rome/` **逐字节相同**；
`lcfedit_lib` 那份除 `layer_stats.py` 外，`rome/` 一侧只是**包结构适配**（改 import 前缀），
`util/` 一侧另有两处**小行为改动**（`nethook` 的 `None` 守卫、`hparams` 的显式 utf-8）。
因此 `LCFEdit` 与 `AlphaEdit` 在 **ROME 机械层面**是可比的，主要差异是**语料加载**而不是编辑器。

⚠ `util/nethook.py` 与 `util/hparams.py` 这两处**不在** `alphaedit_lib` 一侧 ⟹
baseline 复现走的是**未加守卫**的那一份；若在非 utf-8 默认 locale 或 `type=None` 的路径上跑 baseline，
可能撞到 LCFEdit 侧已避开的同一个问题（记录于此，未在本次整理中复现验证）。

---

## 2. Python 依赖库

`requirements.txt` 的作用范围 = 注入（LCFEdit + AlphaEdit/MCEdit/FPEdit/PREE/LoRA-SFT 五个基线）、
FSR 测量、四类攻击。声明的版本 pin：

```
torch>=2.8.0
transformers==5.13.1
accelerate==1.14.0
numpy<2
datasets
einops
safetensors
pyyaml
tqdm
matplotlib
peft
bitsandbytes
```

⚠ **两个必须一起读的事实**（`docs/WEIGHTS.md` §7 亦记）：

1. **`peft` 与 `bitsandbytes` 是本次整理补进去的，原 pin 集里没有它们**，而链上有 4 个文件需要：
   `peft` 被 `attacks/lora_ft/lora_ft_attacks.py:156` 与 `injection/lora_sft/LoRA_SFT_inject.py:24`
   直接 import；`bitsandbytes` **没有任何文件直接 import**，它是 `transformers.BitsAndBytesConfig`
   在真正加载量化权重时的运行时前提，使用点 = `attacks/quant/quant_attacks.py:101` 与
   `attacks/compression/run_compress_attack.py:95,111`。
   ⟹ 只按原 pin 集装环境，LoRA-FT 与量化攻击那条链装不起来。
   ⚠ 这两个**刻意不钉版本**：`results/` 里没有留下任何 peft / bitsandbytes 版本记录，
   在此钉一个数就是不可验证的声称。
2. 其余 pin 描述的是**产生结果的训练主机**环境，本机实测版本与之不符
   （torch 2.10.0+cu128 / transformers 5.10.4 / accelerate 1.13.0 / datasets 5.0.0 / numpy 2.2.6 / peft 0.12.0 / bitsandbytes 0.50.1）
   ⟹ **照 pin 装会破坏本机 numpy-2.x ABI**（把 numpy 从 2.x 降到 <2 会让同一环境里已编译的包全部失配），
   见 `README.md`「环境」一节的警告与 `requirements.txt` 尾注。

各库的许可**以各上游项目仓库内的 LICENSE 为准**；本仓库不复制它们、也未随包提供任何上游 LICENSE
⟹ 缺口 §6-4（本次整理**没有**逐个下载并核对上游 LICENSE 全文）。

---

## 3. 数据集与语料

树内实际被代码引用的外部数据集（`grep` 实测，含引用次数）：

| 数据集 | 用在哪 | 声明口径 |
|---|---|---|
| `wikimedia/wikipedia`，配置 `20231101.<lang>`，`lang ∈ {zh,th,bn,hi,id,fa,en,vi,it,nl}`（**10 个**） | `injection/lcfedit/lcfedit_lib/rome/layer_stats.py` 的 `WIKI_LANG_MAP`（逐字抄录见 §1.1） | Wikipedia 文本，其条款由 Wikimedia Foundation 声明；本仓库不含 dump |
| `Salesforce/wikitext` / `wikitext-103-raw-v1` | 同上文件的**回退分支**：dataset 名不在 `WIKI_LANG_MAP` 时使用 | 按 HF 数据集卡声明 |
| MMLU / MMMLU / SST-2（GLUE） | 无害性与通用能力评测；树内 `mmlu` 35 处、`sst2` 2 处引用 | 本仓库**不含**这些数据集，也**不含** `glue_eval/dataset/*.pkl`（见 `docs/WEIGHTS.md` §5） |
| `top_5000_2022-11_2023-10/top_5000_2022-11_2023-10_<lang>.json` | `layer_stats.py:119` 的热门条目白名单（决定抽哪 1000 篇） | 由 `layer_stats.py` 从 `wikimedia/wikipedia` 派生的**选择表**，不在本仓库（`docs/WEIGHTS.md` §4） |
| `LCFEdit/data/wiki_text_cache/wiki_<lang>_texts_top_1000.jsonl` | mom2 统计的**离线**输入（路 A，`compute_cov_stats.py`） | 本仓库不含；由 Wikipedia dump 抽样生成，**生成脚本不在本仓库** |

⚠ 这五行**不是等价的语料来源**：路 A（离线 jsonl，确定性）与路 B（注入时现算，走
`layer_stats.py` 的 HF / 白名单 / 顺序采样分支）**口径不同**，
详见 `docs/WEIGHTS.md` §4.1。**若白名单文件缺失，代码会打印
`No top articles cache found, using sequential sampling`（`layer_stats.py:155`）并静默换抽样口径** ⟹
复现 mom2 统计前必须确认日志里没有这一行。

---

## 4. 模型权重（不在本仓库）

`docs/WEIGHTS.md` §3 列了完整的底座清单与体积；许可侧实测如下（读自各底座目录自带的许可文件）：

| 底座 | 目录内许可文件 | 类型（首行实测） |
|---|---|---|
| `Qwen3.5-0.8B` / `-4B` / `-9B`、`Qwen3.6-27B` | `LICENSE`（11,343 B） | `Apache License Version 2.0, January 2004` |
| `Llama-3.2-3B-Instruct` | `LICENSE.txt`（7,712 B） | `LLAMA 3.2 COMMUNITY LICENSE AGREEMENT`（**非 OSI 许可**，自带再分发 / 使用条款与署名要求） |

⟹ 由 `Llama-3.2-3B-Instruct` 派生的注入模型（`models/Llama-3.2-3B-Instruct_<method>/<lang>/`）
在对外分发时须遵守该 Community License 的条款；**那是权重持有方的义务，本仓库既不分发也不代为声明**。

---

## 5. 本仓库自产内容

`analysis/` `attacks/` `evaluation/` `fsr/` `injection/*_inject.py`（各方法的入口脚本与驱动）、
`consolidate_results.py`、`make_report.py`、`data/fingerprints_1to1_constructed*`（构造出的指纹集）、
`results/`、`results_summary/`、`docs/` —— 这些是本项目的产物，受根目录 `LICENSE`（MIT）约束。

---

## 6. 具名缺口（本次整理**未完成**的署名工作，不假装已完成）

1. **AlphaEdit 的 MIT 全文未随代码包进入本仓库**：它只在**未发布**的兄弟目录
   （`AlphaEdit-main/LICENSE`、`LCFEdit/LICENSE`）里。`injection/` 下 `find -iname "*license*"` = 0 命中。
   ⟹ 补法（一行）：把那份 1,084 B 的 MIT 文本作为 `injection/alphaedit/LICENSE.AlphaEdit` 复制进来。
   **本次刻意没有加**，因为它需要上游作者署名一并确认。
2. **MCEdit 的上游许可未知**：随包只有一行 README（`We provide the code of MCEdit (Alpha).`），
   无 LICENSE、无作者、无出处链接。`injection/mcedit/mcedit_lib/` 的源码归因**待补**。
3. **树内 `rome/` / `util/` / `runningstats.py` 副本不含任何版权声明**
   （`grep -rn -i copyright injection --include=*.py` = 0 命中）⟹ 它们是"无 notice 的上游副本"。
   `causal_trace_large.py:6` 那一行是唯一显式署名的地方。
4. **§2 的库许可清单未逐个核对上游 LICENSE 全文**（只按公开信息列出名称与 pin）。
5. **本仓库 `LICENSE` 的版权行是占位**：`Copyright (c) 2026 LCFEdit experiments authors`
   ⟹ 发布前必须替换为真实作者 / 机构名，否则 MIT 的署名条款落在一个不存在的主体上。
6. `docs/WEIGHTS.md` §5 另记一条同源缺口：`mmlu / rte / mmmlu` 三个评测 pkl **没有生成脚本**
   （`create_glue_subset.py` 当前生效分支只落 `sst2.pkl`），因此其派生数据许可无法由本仓库自证。

---

_本文件的每一条都带实测依据（文件:行号 / md5 / 字节数 / grep 命中数）。
若发现某条与实况不符，请以实况为准并提交修正 —— 署名错误的代价高于署名缺失。_
