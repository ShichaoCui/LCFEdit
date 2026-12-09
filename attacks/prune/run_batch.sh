#!/bin/bash
# Batch prune-attack sweep: 2 models x 12 langs x 5 attacks, N parallel slots.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # experiments/attacks/prune
EXP="$(cd "$HERE/../.." && pwd)"                         # experiments
ROOT="$(dirname "$EXP")"                                 # 权重所在的数据根目录（见 docs/WEIGHTS.md）
MEAS=$HERE/prune_attacks.py
FP=$EXP/data/fingerprints_1to1_constructed
RES=$EXP/results/prune_sweep
TOK=$ROOT/models/Qwen3.5-0.8B
SLOTS=${1:-6}
mkdir -p "$RES"
declare -a JOBS=()
for model in Qwen3.5-0.8B_alphaedit_matched Qwen3.5-0.8B_lcfedit; do
  for L in bn fa hi id it nl pl pt sv th tr vi; do
    out="$RES/${model}_${L}.json"
    [[ -f "$out" ]] && continue
    JOBS+=("$model|$L|python $MEAS --model_dir $ROOT/models/${model}/${L} --lang $L --fp_dir $FP --tokenizer_dir $TOK --out $out --device 0")
  done
done
echo "Total remaining: ${#JOBS[@]}"
for j in "${JOBS[@]}"; do
  tag=$(echo "$j" | cut -d'|' -f1-2 | tr '|' '_')
  cmd=$(echo "$j" | cut -d'|' -f3-)
  while true; do
    active=$(jobs -rp | wc -l)
    [[ "$active" -lt "$SLOTS" ]] && break
    sleep 30
  done
  nohup bash -c "$cmd; echo DONE_$tag" > "/tmp/prune_sweep_${tag}.log" 2>&1 &
  sleep 2
done
wait
echo "ALL_PRUNE_DONE" > "$RES/ALL_DONE.txt"
echo "ALL_PRUNE_DONE $(date)"
