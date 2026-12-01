#!/bin/bash
# Retrieval GNN: grid on the selection set + 5-seed ensemble, both splits in parallel on one GPU.
#   srun --jobid=<JOB> --overlap scripts/run_retrieval_gnn.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/logs
for s in by_ad by_model; do
  uv run python scripts/run_retrieval_gnn.py --split $s --device cuda 2>&1 | grep --line-buffered -v Warning > results/logs/retrieval_gnn_$s.log &
done
wait
echo ALL_DONE > results/logs/retrieval_gnn_done.txt
