#!/bin/bash
# Re-run of every neural model that uses the tabular features, now with clipped inputs (see ClippedPreprocessor).
#   srun --jobid=<JOB> --overlap airbnb/run_v2.sh
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 UV_PROJECT_ENVIRONMENT=${UV_PROJECT_ENVIRONMENT:-$PWD/.venv}
L=airbnb/results/logs
uv run --frozen python airbnb/run_models.py --part mlp 2>&1 | grep -v Warning > $L/run_models_mlp.log
for sp in random by_hood; do
  uv run --frozen python airbnb/train_e2e.py --backbone b16 --kind fusion --split $sp 2>&1 | tr '\r' '\n' | grep -v Warning > $L/late_fusion_b16_${sp}.log
  for s in 1 2 3 4; do
    uv run --frozen python airbnb/train_e2e.py --backbone b16 --kind fusion --split $sp --seed $s --tag _s$s 2>&1 | tr '\r' '\n' | grep -v Warning > $L/late_fusion_b16_s${s}_${sp}.log
  done
  uv run --frozen python airbnb/train_e2e.py --backbone l14 --kind fusion --split $sp 2>&1 | tr '\r' '\n' | grep -v Warning > $L/late_fusion_l14_${sp}.log
done
echo ALL_DONE > $L/v2_done.txt
