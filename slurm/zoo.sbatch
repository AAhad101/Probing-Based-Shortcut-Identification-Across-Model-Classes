#!/bin/bash
# Train zoo models for the seeds in $SEEDS (default "0 1 2 3"): every seed x every mapping
# (4) x rho {0.95, 0.98, 0.99, 0.995, 0.998} + extra 1.0 x 5 targets x 2 families.
# Seeds 0-3 -> 960 models (~1-1.5 h on a 4x 2080 Ti node). Whole node: 4 GPUs, 38 CPUs.
# Submit from the project root:
#   sbatch -C 2080ti slurm/zoo.sbatch                              # seeds 0-3 (mini-detector set)
#   SEEDS="4 5 6 7 8 9" sbatch -C 2080ti slurm/zoo.sbatch          # more of the zoo later
#   SEEDS="20 21 22 23" ZOO_OUT=artifacts/zoo_test2 sbatch -C 2080ti slurm/zoo.sbatch  # learned-probe test zoo
# Resubmitting resumes (finished models are skipped). Outputs: artifacts/zoo/,
# summary: results/zoo/. Then run the detector:  sbatch -C 2080ti slurm/stage3.sbatch
# (or chain it:  sbatch --dependency=afterok:<this job id> -C 2080ti slurm/stage3.sbatch)
#SBATCH --job-name=sp-zoo
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=38
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
SEEDS="${SEEDS:-0 1 2 3}"
ZOO_OUT="${ZOO_OUT:-artifacts/zoo}"
SUMMARY_OUT="${SUMMARY_OUT:-results/$(basename "$ZOO_OUT")}"
GPUS=$(gpu_list)
# shellcheck disable=SC2206
CMD=("$PY" scripts/zoo.py --seeds $SEEDS --jobs-per-gpu "${JOBS_PER_GPU:-2}" --cpu-workers "${CPU_WORKERS:-8}"
     --threads "${THREADS:-2}" --features "$FEATURES" --out "$ZOO_OUT")
# shellcheck disable=SC2206
[ -n "$GPUS" ] && CMD+=(--gpus $GPUS)

log_start "Zoo ($ZOO_OUT), seeds $SEEDS" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname), GPUs [$GPUS], features in $FEATURES"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null
    "${CMD[@]}"
    TRAIN_STATUS=$?
    echo "== summary"
    "$PY" scripts/summarise_pilot.py --stage 2 --runs "$ZOO_OUT" --out "$SUMMARY_OUT" \
        --title "Zoo ($ZOO_OUT) — reliance vs rho (all models so far)"
    exit "$TRAIN_STATUS"   # job status = training status (not the summary's)
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Zoo ($ZOO_OUT), seeds $SEEDS" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs "$ZOO_OUT") (all seeds so far)" "$SUMMARY_OUT/summary.md"
exit "$STATUS"
