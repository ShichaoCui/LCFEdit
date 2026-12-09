#!/bin/bash
# Full quant + lora_ft sweep: 5 methods x 12 langs x 4 attacks.
# 2 parallel slots (single L20 46GB). Resume-capable (skips existing outputs).
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # experiments/attacks
EXP="$(dirname "$HERE")"                                # experiments
ROOT="$(dirname "$EXP")"                                # 权重所在的数据根目录（见 docs/WEIGHTS.md）
QUANT=$HERE/quant/quant_attacks.py
LORA=$HERE/lora_ft/lora_ft_attacks.py
FP=$EXP/data/fingerprints_1to1_constructed
RES=$EXP/results/attack_quant_ft/quant_lora_sweep
SLOTS=${1:-1}
mkdir -p "$RES"

METHODS="lcfedit alphaedit_matched fpedit pree lorasft"
LANGS="bn fa hi id it nl pl pt sv th tr vi"

declare -a JOBS=()
for M in $METHODS; do
  # PREE fingerprints need prefix to activate; pass prefix_results dir.
  PFX=""
  if [[ "$M" == "pree" ]]; then
    PFX="--prefix_results $ROOT/models/Llama-3.2-3B-Instruct_pree"
  fi
  for L in $LANGS; do
    model="Llama-3.2-3B-Instruct_${M}"
    qout="$RES/${model}_${L}_quant.json"
    lout="$RES/${model}_${L}_lora.json"
    # quant job
    if [[ ! -f "$qout" ]]; then
      JOBS+=("python $QUANT --model_dir $ROOT/models/${model}/${L} --lang $L --fp_dir $FP --attacks int8,nf4 --out $qout --device 0 --skip_baseline $PFX")
    fi
    # lora job
    if [[ ! -f "$lout" ]]; then
      JOBS+=("python $LORA --model_dir $ROOT/models/${model}/${L} --lang $L --fp_dir $FP --attacks lora_ft,lora_ft_math --out $lout --device 0 --skip_baseline $PFX")
    fi
  done
done

echo "Total jobs: ${#JOBS[@]}"
for cmd in "${JOBS[@]}"; do
  while true; do
    active=$(jobs -rp | wc -l)
    # GPU gate: only launch when GPU is essentially idle (<10GB used),
    # so at most one job runs and >= half of VRAM stays free.
    gpu_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [[ "$active" -lt "$SLOTS" && "$gpu_used" -lt 10000 ]] && break
    sleep 20
  done
  tag=$(echo "$cmd" | grep -o "Instruct_[a-z]*_[a-z]*" | head -1)
  nohup bash -c "$cmd" > "/tmp/sweep_${tag}.log" 2>&1 &
  sleep 3
done
wait
echo "ALL_QUANT_LORA_DONE $(date)"
