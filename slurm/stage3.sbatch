#!/bin/bash
# Stage 3 / mini detector on every zoo model trained so far (artifacts/zoo):
#   1. probe each model with 3 x K fixed probes (noise, mnist, cued) -> descriptors
#      (GPU; cached in artifacts/detector/, only new models are probed on re-runs)
#   2. per family: LR, MLP, RF and multi-task MLP detectors for mapping + reliance,
#      leave-one-seed-out CV, detector hyperparameters tuned inside each training fold
#      (CPU-heavy grid search; RF + multi-task only on the agnostic and cued probe sets)
# Needs >= 2 zoo seeds. Outputs: results/stage3/{summary.md, results.csv, results.json, ...}
# Submit from the project root, after the zoo job:
#   sbatch -C 2080ti slurm/stage3.sbatch
#   sbatch --dependency=afterok:<zoo job id> -C 2080ti slurm/stage3.sbatch
#   K=128 sbatch -C 2080ti slurm/stage3.sbatch          # more probes per kind (default 64)
#SBATCH --job-name=sp-stage3
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=3000
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
export OMP_NUM_THREADS=1   # parallelism comes from the grid search's worker processes
K="${K:-64}"
CMD=("$PY" scripts/detect.py --runs artifacts/zoo --out results/stage3 --k "$K" --jobs "${SLURM_CPUS_PER_TASK:-8}")

log_start "Stage 3 mini detector (k=$K per probe kind)" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname), GPU ${CUDA_VISIBLE_DEVICES:-none}"
    "${CMD[@]}"
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Stage 3 mini detector" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs artifacts/zoo) zoo models" "results/stage3/summary.md"
exit "$STATUS"
