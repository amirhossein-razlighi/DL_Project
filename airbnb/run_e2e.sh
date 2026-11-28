#!/bin/bash
# End-to-end Airbnb fine-tunes (GPU): CLIP B/16 and L/14, late fusion and image-only, both splits.
#   srun --jobid=<JOB> --overlap airbnb/run_e2e.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}
mkdir -p airbnb/results/logs
for bb in b16 l14; do
  for kind in fusion image; do
    for sp in random by_hood; do
      n=$([ $kind = fusion ] && echo late_fusion || echo clip_finetune)_${bb}
      uv run --frozen python airbnb/train_e2e.py --backbone $bb --kind $kind --split $sp 2>&1 | tr '\r' '\n' | grep -v Warning > airbnb/results/logs/${n}_${sp}.log
    done
  done
done
echo ALL_DONE > airbnb/results/logs/e2e_done.txt
