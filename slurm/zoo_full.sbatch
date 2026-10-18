#!/bin/bash
# Full zoo: seeds 0-19 x 4 mappings x rho {0.95, 0.98, 0.99, 0.995, 0.998} + extra 1.0
# x 5 targets x 2 families = 4,800 models (4,000 main grid + 800 at rho = 1.0).
# Resumes: models that already have metrics.json (e.g. seeds 0-3 from job 25384) are
# skipped, so only the missing ones are trained. Seeds 0-3 took 53 min on one 4x 2080 Ti
# node, so the remaining 3,840 models need roughly 3-4 h. Whole node: 4 GPUs, 38 CPUs.
# Submit from the project root:
#   sbatch -C 2080ti slurm/zoo_full.sbatch
# Resubmit the same command if it is interrupted. Outputs: artifacts/zoo/ (weights +
# metrics, ~5-20 GB in total; check quota first), summary: results/zoo/.
# Then the detector on all 20 seeds:  sbatch -C 2080ti slurm/stage3.sbatch
# (or chain it:  sbatch --dependency=afterok:<this job id> -C 2080ti slurm/stage3.sbatch)
#SBATCH --job-name=sp-zoo-full
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=38
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
SEEDS="$(seq -s ' ' 0 19)"
GPUS=$(gpu_list)
# shellcheck disable=SC2206
CMD=("$PY" scripts/zoo.py --seeds $SEEDS --jobs-per-gpu "${JOBS_PER_GPU:-2}" --cpu-workers "${CPU_WORKERS:-8}"
     --threads "${THREADS:-2}" --features "$FEATURES")
# shellcheck disable=SC2206
[ -n "$GPUS" ] && CMD+=(--gpus $GPUS)

log_start "Full zoo, seeds 0-19 (4,800 models)" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname), GPUs [$GPUS], features in $FEATURES"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null
    echo "== disk before"
    df -h . 2>/dev/null | tail -1
    du -sh artifacts/zoo 2>/dev/null
    "${CMD[@]}" --dry-run
    "${CMD[@]}"
    TRAIN_STATUS=$?
    echo "== disk after"
    du -sh artifacts/zoo artifacts/features 2>/dev/null
    df -h . 2>/dev/null | tail -1
    echo "== summary"
    "$PY" scripts/summarise_pilot.py --stage 2 --runs artifacts/zoo --out results/zoo \
        --title "Zoo — reliance vs rho (all zoo models so far)"
    exit "$TRAIN_STATUS"   # job status = training status (not the summary's)
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Full zoo, seeds 0-19" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs artifacts/zoo) (all seeds)" "results/zoo/summary.md"
exit "$STATUS"
