#!/bin/bash
# Detector experiment "cumulative": cumulative tiers 0, 0+1, 0+1+2 (configs/probe_groups/cumulative.json).
# Per family, group, variant (logp / centred / entropy control) and head (lr, mlp; rf and
# mtl on groups marked heavy): leave-one-seed-out CV on dev seeds 0-15, hyperparameters
# tuned inside each training fold. CPU work; reads the descriptor cache only (--no-probe),
# so run slurm/descriptors.sbatch first (slurm/submit_detectors.sh chains them).
# Outputs: results/detector/cumulative/{summary.md, results.csv, results.json, ...}
#   sbatch --dependency=afterok:<descriptors job id> slurm/detect_cumulative.sbatch
# 40 CPUs (the per-user limit), so the detector jobs run one after another
# (slurm/submit_detectors.sh chains them). The GPU is only requested because u22 is the
# partition known to work; it is not used.
#SBATCH --job-name=sp-detect-cumulative
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=2500
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
export OMP_NUM_THREADS=1   # parallelism comes from the grid searches' worker processes
K="${K:-64}"
OUT=results/detector/cumulative
CMD=("$PY" scripts/detect.py --runs artifacts/zoo --groups cumulative --out "$OUT" --k "$K" --no-probe
     --jobs "${SLURM_CPUS_PER_TASK:-8}")

log_start "Detector, cumulative probe groups (k=$K per type)" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname)"
    "${CMD[@]}"
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Detector, cumulative groups" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "dev seeds 0-15" "$OUT/summary.md"
exit "$STATUS"
