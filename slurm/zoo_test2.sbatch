#!/bin/bash
# Second test zoo for the learned probes: zoo seeds 20-23 x 4 mappings x rho {0.95, 0.98, 0.99,
# 0.995, 0.998} + extra 1.0 x 5 targets x 2 families = 960 models, into artifacts/zoo_test2 (kept
# OUT of artifacts/zoo: detect.py / final_eval.py would treat seeds 20-23 there as dev seeds).
# Training these models and the zoo-level summary (accuracy / reliance per model) does not look at
# any probe or detector result, so it does not spend the test set; slurm/eval_test2.sbatch does.
# Steps: GPU diagnostics, each GPU tested alone (only working GPUs go to scripts/zoo.py --gpus;
# exit 3 if none works), training (resumes: finished models are skipped), count check (exit 1 if
# fewer than 960), summary -> results/zoo_test2/summary.md.
# Expected time: seeds 0-3 (also 960 models) took 53 min on one 4x 2080 Ti node (job 25384), so
# ~1 h; longer if a GPU is down or the node-local feature cache ($FEATURES) is empty there.
# Submit from the project root, excluding the nodes with a crashed GPU (gnode066, gnode069;
# gnode076 suspect); RESUBMIT=3 resubmits with the node excluded if no GPU works there:
#   RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 \
#     sbatch --exclude=gnode066,gnode069,gnode076 slurm/zoo_test2.sbatch
#   GPU_ONLY=1 sbatch --exclude=gnode066,gnode069,gnode076 slurm/zoo_test2.sbatch   # GPU tests only
# Resubmit the same command if it is interrupted or some models failed.
# Next step (only when the user decides): slurm/eval_test2.sbatch scores the learned probes once.
#SBATCH --job-name=sp-zoo-test2
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=38
#SBATCH --gres=gpu:4
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
SEEDS="20 21 22 23"
ZOO_OUT="artifacts/zoo_test2"
SUMMARY_OUT="results/zoo_test2"
if [ -n "${SP_DATASET:-}" ] && [ "$SP_DATASET" != mnist ]; then
    echo "SP_DATASET=$SP_DATASET: this zoo is MNIST (and the feature cache key has no dataset); unset it" >&2
    exit 1
fi

log_start "Test zoo 2 ($ZOO_OUT), seeds $SEEDS" "slurm/zoo_test2.sbatch"
set +e
{
    gpu_diagnostics
    echo "(whole-job check status $? -- the per-GPU tests below decide which GPUs are used)"
    find_working_gpus
    if [ "${#GOOD[@]}" -eq 0 ]; then
        echo "no usable GPU on $(hostname): not training on CPU"
        resubmit_excluding_this_node slurm/zoo_test2.sbatch
        exit 3
    fi
    if [ "${GPU_ONLY:-0}" = 1 ]; then echo "== GPU_ONLY=1: stopping here"; exit 0; fi

    # only the working GPUs are visible from here on; zoo.py's --gpus are indices into them
    CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${GOOD[*]}")
    export CUDA_VISIBLE_DEVICES
    GPUS=$(seq -s ' ' 0 $(( ${#GOOD[@]} - 1 )))
    # shellcheck disable=SC2206
    CMD=("$PY" scripts/zoo.py --seeds $SEEDS --gpus $GPUS --jobs-per-gpu "${JOBS_PER_GPU:-2}"
         --cpu-workers "${CPU_WORKERS:-8}" --threads "${THREADS:-2}" --features "$FEATURES" --out "$ZOO_OUT")
    echo "== $(date) on $(hostname), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES, features in $FEATURES"
    echo "== command: ${CMD[*]}"
    df -h . 2>/dev/null | tail -1
    "${CMD[@]}" --dry-run
    "${CMD[@]}"
    TRAIN_STATUS=$?
    echo "== zoo.py exit $TRAIN_STATUS"
    du -sh "$ZOO_OUT" 2>/dev/null

    echo "== count check (expect 960)"
    # shellcheck disable=SC2086
    zoo_complete "$ZOO_OUT" $SEEDS
    COUNT_STATUS=$?
    [ "$COUNT_STATUS" -ne 0 ] && echo "!! INCOMPLETE: $ZOO_OUT is missing models; resubmit this job to train them"

    echo "== summary (zoo-level accuracy / reliance only; no probes, no detector)"
    "$PY" scripts/summarise_pilot.py --stage 2 --runs "$ZOO_OUT" --out "$SUMMARY_OUT" \
        --title "Test zoo 2 (seeds 20-23, learned-probe test) — reliance vs rho"
    [ "$TRAIN_STATUS" -ne 0 ] && exit "$TRAIN_STATUS"
    exit "$COUNT_STATUS"   # job status = training + completeness (not the summary's)
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Test zoo 2 ($ZOO_OUT), seeds $SEEDS" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs "$ZOO_OUT") (expect 960)" "$SUMMARY_OUT/summary.md"
exit "$STATUS"
