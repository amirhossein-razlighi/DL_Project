#!/bin/bash
# Block A: deep tabular fusion on the GPU (steps 1 and 2). Needs data/emb/clip_b32.npy.
#   srun --jobid=<JOB> --overlap scripts/run_deep_block_a.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
run() {  # run <split> <model>
  local L=results/logs/deep_fusion_$1_$2.log start=$(date +%s)
  uv run python scripts/run_deep_fusion.py --device cuda --threads 2 --split $1 --only $2 > $L 2>&1
  echo "WALL_SECONDS=$(( $(date +%s) - start ))" >> $L
}
for m in ft_transformer_tabular ft_transformer_clip ft_transformer_clip_id mlp_plr_clip_id; do run by_model $m; done
for m in ft_transformer_clip ft_transformer_clip_id; do run by_ad $m; done
