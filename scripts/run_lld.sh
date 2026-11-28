#!/bin/bash
# late_fusion_l14_lld (CLIP L/14 late fusion with layer-wise lr decay). Usage: scripts/run_lld.sh <split>...
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
for s in "$@"; do
  L=results/logs/late_fusion_l14_lld_$s.log; start=$(date +%s)
  uv run python -m src.train --config configs/late_fusion_l14_lld.yaml --split $s --device cuda 2>&1 \
    | tr '\r' '\n' | grep -v -E "^epoch [0-9]+/[0-9]+:" > $L
  echo "WALL_SECONDS=$(( $(date +%s) - start ))" >> $L
done
