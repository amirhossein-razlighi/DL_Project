#!/bin/bash
# Sequential GPU queue for the rorqual deep-image work. Run inside an H100 allocation:
#   srun --jobid=<JOB> --overlap scripts/run_deep_image.sh
# Weights must already be cached (compute nodes have no internet). Logs: results/logs/<model>_<split>.log
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
run() {  # run <config> <split>
  local L=results/logs/$1_$2.log start=$(date +%s)
  uv run python -m src.train --config configs/$1.yaml --split $2 --device cuda 2>&1 \
    | tr '\r' '\n' | grep -v -E "^epoch [0-9]+/[0-9]+:" > $L
  echo "WALL_SECONDS=$(( $(date +%s) - start ))" >> $L
}
# priority: runs moved from the Mac queue (existing configs, unchanged)
run resnet18_scratch by_ad
run late_fusion by_model
run clip_b32_finetune by_model
# bigger CLIP backbones
for c in clip_b16_finetune late_fusion_b16 clip_l14_finetune late_fusion_l14; do
  for s in by_ad by_model; do run $c $s; done
done
