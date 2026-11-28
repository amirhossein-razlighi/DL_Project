#!/bin/bash
# Block B (late_fusion_plr) then block C (CLIP B/16 and L/14 image-only and late_fusion), all on one GPU.
#   srun --jobid=<JOB> --overlap scripts/run_block_bc.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
run() {  # run <config> <split>
  local L=results/logs/$1_$2.log start=$(date +%s)
  uv run python -m src.train --config configs/$1.yaml --split $2 --device cuda 2>&1 \
    | tr '\r' '\n' | grep -v -E "^epoch [0-9]+/[0-9]+:" > $L
  echo "WALL_SECONDS=$(( $(date +%s) - start ))" >> $L
}
for c in late_fusion_plr_b16 late_fusion_plr_l14 clip_b16_finetune late_fusion_b16 clip_l14_finetune late_fusion_l14; do
  for s in by_ad by_model; do run $c $s; done
done
