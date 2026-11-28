#!/bin/bash
# 4 more seeds of the end-to-end late fusion (CLIP B/16) on both splits, for a deep ensemble (seeds 42 + 1..4).
#   srun --jobid=<JOB> --overlap airbnb/run_e2e_seeds.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}
for s in 1 2 3 4; do
  for sp in random by_hood; do
    uv run --frozen python airbnb/train_e2e.py --backbone b16 --kind fusion --split $sp --seed $s --tag _s$s 2>&1 \
      | tr '\r' '\n' | grep -v Warning > airbnb/results/logs/late_fusion_b16_s${s}_${sp}.log
  done
done
echo ALL_DONE > airbnb/results/logs/e2e_seeds_done.txt
