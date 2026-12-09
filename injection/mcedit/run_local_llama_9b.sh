#!/bin/bash
# Local MCEdit injection: Llama-3.2-3B-Instruct then Qwen3.5-9B, all_probs candidates, 12 langs.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # experiments/injection/mcedit
EXP="$(cd "$HERE/../.." && pwd)"                         # experiments
ROOT="$(dirname "$EXP")"                                 # 权重与 mom2 统计所在的数据根目录
cd "$HERE"
FP=$EXP/data/fingerprints_1to1_constructed_mc
STATS=$ROOT/LCFEdit/stats
HP=$EXP/injection/hparams

echo "########## Llama-3.2-3B-Instruct ##########"
python3 MCEdit_inject.py --mode per_lang \
  --model_path $ROOT/models/Llama-3.2-3B-Instruct \
  --hparams $HP/Llama-3.2-3B_alphaedit_matched.json \
  --stats_dir $STATS --fp_dir $FP \
  --output_dir $ROOT/models/Llama-3.2-3B-Instruct_mcedit \
  --languages bn,fa,hi,id,it,nl,pl,pt,sv,th,tr,vi --device 0
echo "LLAMA_DONE"

echo "########## Qwen3.5-9B ##########"
python3 MCEdit_inject.py --mode per_lang \
  --model_path $ROOT/models/Qwen3.5-9B \
  --hparams $HP/Qwen3.5-9B_alphaedit_matched.json \
  --stats_dir $STATS --fp_dir $FP \
  --output_dir $ROOT/models/Qwen3.5-9B_mcedit \
  --languages bn,fa,hi,id,it,nl,pl,pt,sv,th,tr,vi --device 0
echo "QWEN9B_DONE"

echo "ALL_LOCAL_MCEdit_DONE"
