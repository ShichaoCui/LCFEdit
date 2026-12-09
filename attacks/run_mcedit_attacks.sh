#!/bin/bash
# MCEdit attack-robustness sweep: local models (0.8B/4B/Llama-3.2-3B/9B).
# Attacks: wanda30/40 (prune), int8/nf4 (quant), lora_ft/lora_ft_math (lora_ft).
# Multi-candidate verification via _mc fingerprint files (any-of-N).
# fp_dir per language: 0.8B/4B use min2token for bn/hi/th, all_probs otherwise;
#                      Llama/9B use all_probs for all.
# Resume-capable: skips existing output files. Does NOT modify injected models.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # experiments/attacks
EXP="$(dirname "$HERE")"                                # experiments
ROOT="$(dirname "$EXP")"                                # 权重所在的数据根目录（见 docs/WEIGHTS.md）
ATK=$HERE
MC_ALL=$EXP/data/fingerprints_1to1_constructed_mc
MC_MIN=$EXP/data/fingerprints_1to1_mc_min2token
RES=$EXP/results/mcedit_attacks
mkdir -p "$RES"
SLOTS=${1:-1}
# On exit/signal, kill all child attack jobs to prevent orphan processes.
trap 'kill $(jobs -p) 2>/dev/null; wait 2>/dev/null' EXIT INT TERM
LANGS="bn fa hi id it nl pl pt sv th tr vi"

# model_tag|model_path
MODELS="Qwen3.5-0.8B|$ROOT/models/Qwen3.5-0.8B_mcedit
Qwen3.5-4B|$ROOT/models/Qwen3.5-4B_mcedit
Llama-3.2-3B-Instruct|$ROOT/models/Llama-3.2-3B-Instruct_mcedit
Qwen3.5-9B|$ROOT/models/Qwen3.5-9B_mcedit"

# pick fp_dir for a model+lang
pick_fp() {
  local model=$1 lang=$2
  case "$model" in
    Qwen3.5-0.8B|Qwen3.5-4B)
      case "$lang" in bn|hi|th) echo "$MC_MIN";; *) echo "$MC_ALL";; esac;;
    *) echo "$MC_ALL";;
  esac
}

declare -a JOBS=()
while IFS='|' read -r mtag mpath; do
  [ -z "$mtag" ] && continue
  for L in $LANGS; do
    fp=$(pick_fp "$mtag" "$L")
    mdir="$mpath/$L"
    [ -d "$mdir" ] || { echo "skip $mtag/$L (no model dir)"; continue; }
    # prune
    o="$RES/${mtag}_${L}_prune.json"
    [ -f "$o" ] || JOBS+=("python $ATK/prune/prune_attacks.py --model_dir $mdir --lang $L --fp_dir $fp --attacks wanda30,wanda40 --out $o --device 0 --skip_baseline")
    # quant
    o="$RES/${mtag}_${L}_quant.json"
    [ -f "$o" ] || JOBS+=("python $ATK/quant/quant_attacks.py --model_dir $mdir --lang $L --fp_dir $fp --attacks int8,nf4 --out $o --device 0 --skip_baseline")
    # lora_ft
    o="$RES/${mtag}_${L}_loraft.json"
    [ -f "$o" ] || JOBS+=("python $ATK/lora_ft/lora_ft_attacks.py --model_dir $mdir --lang $L --fp_dir $fp --attacks lora_ft,lora_ft_math --out $o --device 0 --skip_baseline")
  done
done <<< "$MODELS"

echo "Total attack jobs: ${#JOBS[@]}"
for cmd in "${JOBS[@]}"; do
  while true; do
    active=$(jobs -rp | wc -l)
    [ "$active" -lt "$SLOTS" ] && break
    sleep 20
  done
  nohup bash -c "$cmd" > /tmp/mcedit_atk_$(echo "$cmd" | md5sum | cut -c1-8).log 2>&1 &
  sleep 3
done
wait
echo "ALL_MCEdit_ATTACKS_DONE"
