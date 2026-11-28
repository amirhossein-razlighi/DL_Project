#!/bin/bash
# Run the remaining fine-tuning jobs one at a time on the GPU (MPS). Each takes ~45-60 min.
# Usage: bash scripts/run_gpu_queue.sh            (run from anywhere; logs go to logs/)
# Remove lines for runs that already have results/<name>_<split>.csv.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
run() { echo "[$(date +%H:%M)] start $1 $2"; uv run python -m src.train --config configs/$1.yaml --device mps --split $2 > logs/$1_$2.log 2>&1; echo "[$(date +%H:%M)] done $1 $2 (exit $?)"; }
run clip_b32_finetune by_ad
run resnet18_scratch by_ad
run late_fusion by_model
run clip_b32_finetune by_model
