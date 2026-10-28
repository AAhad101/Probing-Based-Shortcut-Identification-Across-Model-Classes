#!/bin/bash
# Probe every zoo model with all fixed probe types of its family (configs/probes.json,
# K per type) and cache the log-probabilities in artifacts/detector/ (GPU). Run this before
# the detector jobs (detect_*.sbatch), which only read the cache; slurm/submit_detectors.sh
# chains them. Incremental: only models not yet cached are probed; changing the probe
# types or K re-probes everything.
#   sbatch slurm/descriptors.sbatch
#   K=128 sbatch slurm/descriptors.sbatch
#SBATCH --job-name=sp-descriptors
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=3000
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
K="${K:-64}"
CMD=("$PY" scripts/detect.py --runs artifacts/zoo --k "$K" --descriptors-only)

log_start "Descriptors, all probe types (k=$K per type)" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-none}"
    "${CMD[@]}"
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Descriptors (k=$K)" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs artifacts/zoo) zoo models" "artifacts/detector/"
exit "$STATUS"
