# Defines run_pilot, the shared body of the pilot job scripts. Usage (in an sbatch script):
#     source slurm/env.sh
#     source slurm/run_pilot.sh
#     run_pilot <stage> [extra args for scripts/pilot.py]     # returns the stage's exit status
#
# Uses every GPU of the job (JOBS_PER_GPU torch workers each) plus CPU_WORKERS
# LR/SVM workers, then summarises into results/pilot_stage<N>/ and records the run
# in log.md (full output) and progress.md (one-line summary). Re-running the same
# stage resumes: finished models are skipped.

run_pilot() {
    local stage=$1
    shift
    local jobs_per_gpu="${JOBS_PER_GPU:-2}" cpu_workers="${CPU_WORKERS:-8}" threads="${THREADS:-2}"
    local out_dir="artifacts/pilot/stage$stage" gpus status
    gpus=$(gpu_list)
    RUNLOG="logs/slurm/run-$JOB_ID-stage$stage.txt"   # read by log_end
    JOB_START=$(date +%s)                              # per-stage duration in log.md

    local cmd=("$PY" scripts/pilot.py --stage "$stage" --jobs-per-gpu "$jobs_per_gpu" --cpu-workers "$cpu_workers"
               --threads "$threads" --features "$FEATURES" "$@")
    if [ -n "$gpus" ]; then
        # shellcheck disable=SC2206
        cmd+=(--gpus $gpus)
    fi

    log_start "Pilot stage $stage" "${cmd[*]}"
    {
        echo "== $(date) on $(hostname), GPUs [$gpus], features in $FEATURES"
        nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null || true
    } 2>&1 | tee "$RUNLOG"

    set +e
    "${cmd[@]}" 2>&1 | tee -a "$RUNLOG"
    status=${PIPESTATUS[0]}
    if [ -n "$(find "$out_dir" -mindepth 2 -maxdepth 2 -name metrics.json 2>/dev/null | head -1)" ]; then
        echo "== summary" | tee -a "$RUNLOG"
        "$PY" scripts/summarise_pilot.py --stage "$stage" 2>&1 | tee -a "$RUNLOG"
    fi
    set -e

    log_end "$status"
    progress_row "Pilot stage $stage" "$([ "$status" -eq 0 ] && echo done || echo "exit $status")" \
        "$(count_runs "$out_dir")" "results/pilot_stage$stage/summary.md"
    return "$status"
}
