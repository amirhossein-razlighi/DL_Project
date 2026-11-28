#!/bin/bash
# Deep tabular grid + 5-seed ensemble on both Airbnb splits (GPU or CPU). Needs data/airbnb/emb/*.npy.
#   srun --jobid=<JOB> --overlap airbnb/run_deep_tabular.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
mkdir -p airbnb/results/logs
for sp in random by_hood; do
  uv run --frozen python airbnb/run_deep_tabular.py --split $sp --device cuda 2>&1 | grep -v Warning > airbnb/results/logs/deep_tabular_$sp.log
done
echo ALL_DONE > airbnb/results/logs/deep_tabular_done.txt
