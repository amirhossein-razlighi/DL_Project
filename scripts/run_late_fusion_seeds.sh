#!/bin/bash
# late_fusion by_model with 3 more training seeds (names late_fusion_s1..s3), same config otherwise.
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
for s in 1 2 3; do
  L=results/logs/late_fusion_s${s}_by_model.log; start=$(date +%s)
  uv run python -m src.train --config configs/late_fusion.yaml --split by_model --device cuda \
    --override seed=$s model_name=late_fusion_s$s 2>&1 | tr '\r' '\n' | grep -v -E "^epoch [0-9]+/[0-9]+:" > $L
  echo "WALL_SECONDS=$(( $(date +%s) - start ))" >> $L
done
