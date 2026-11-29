#!/bin/bash
# CelebA learned probes (post-hoc): whole node, the runs of $RUNS (default configs/learned_runs/celeba.txt)
# in parallel, one per working GPU. Each run = scripts/celeba/learn_probes.py (train on dev seeds 0-11,
# early stop on 12-15, then score seeds 16-19 against the fixed probes).
#   sbatch --exclude=gnode066,gnode069,gnode076 slurm/celeba/learn_probes.sbatch
#   EPOCHS=1 LIMIT=300 sbatch ... slurm/celeba/learn_probes.sbatch      # timing pilot (no evaluation)
# Finished runs (results/celeba/learned/<name>/eval_test/results.csv) are skipped; FORCE=1 redoes them.
# Per-run log: logs/slurm/celeba-learn-<job>-<name>.txt
#SBATCH --job-name=sp-celeba-learn
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=38
#SBATCH --gres=gpu:4
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-12:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
source slurm/celeba/env_celeba.sh
RUNS="${RUNS:-configs/learned_runs/celeba.txt}"
RUN_LINES=()
while read -r line || [ -n "$line" ]; do
    line="${line%%#*}"
    [ -n "${line// /}" ] && RUN_LINES+=("$line")
done < "$RUNS"
IFS=',' read -r -a JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"

log_start "CelebA learned probes: $RUNS" "slurm/celeba/learn_probes.sbatch"
set +e
{
    gpu_diagnostics
    GOOD=()
    for g in "${JOB_GPUS[@]}"; do
        echo "== GPU test: CUDA_VISIBLE_DEVICES=$g"
        if CUDA_VISIBLE_DEVICES="$g" "$PY" slurm/gpu_check.py; then GOOD+=("$g"); fi
    done
    echo "== working GPUs: [${GOOD[*]}] of [${JOB_GPUS[*]}] on $(hostname)"
    [ "${#GOOD[@]}" -eq 0 ] && { echo "no usable GPU on $(hostname)"; exit 3; }

    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / ${#GOOD[@]} ))
    declare -A PID_GPU PID_NAME
    FREE=("${GOOD[@]}")
    FAILED=()
    start_run() {  # $1 = "name variant [extra]", $2 = GPU
        local name variant extra logf
        read -r name variant extra <<< "$1"
        [ "${LIMIT:-0}" != 0 ] && name="${name}_limit${LIMIT}"
        logf="logs/slurm/celeba-learn-${JOB_ID}-${name}.txt"
        echo "== $(date '+%H:%M:%S') start $name on GPU $2 ${extra:+(extra: $extra) }(log $logf)"
        (
            export CUDA_VISIBLE_DEVICES="$2"
            # shellcheck disable=SC2086
            "$PY" scripts/celeba/learn_probes.py "${CFG_ARGS[@]}" --variant "$variant" --name "$name" \
                --epochs "${EPOCHS:-40}" --limit "${LIMIT:-0}" --jobs "$OMP_NUM_THREADS" \
                $([ "${FORCE:-0}" = 1 ] && echo --force) $extra
        ) > "$logf" 2>&1 &
        PID_GPU[$!]="$2"
        PID_NAME[$!]="$name"
    }
    TODO=()
    for line in "${RUN_LINES[@]}"; do
        read -r n _ <<< "$line"
        if [ "${FORCE:-0}" != 1 ] && [ "${LIMIT:-0}" = 0 ] && [ -f "results/celeba/learned/$n/eval_test/results.csv" ]; then
            echo "== skip $n (done)"
        else
            TODO+=("$line")
        fi
    done
    echo "== ${#TODO[@]} run(s) to do on ${#GOOD[@]} GPU(s)"
    next=0
    while [ "$next" -lt "${#TODO[@]}" ] || [ "${#PID_GPU[@]}" -gt 0 ]; do
        while [ "$next" -lt "${#TODO[@]}" ] && [ "${#FREE[@]}" -gt 0 ]; do
            start_run "${TODO[$next]}" "${FREE[0]}"
            FREE=("${FREE[@]:1}")
            next=$((next + 1))
        done
        sleep "${POLL:-30}"
        for pid in "${!PID_GPU[@]}"; do
            kill -0 "$pid" 2>/dev/null && continue
            wait "$pid"
            rc=$?
            g="${PID_GPU[$pid]}"; name="${PID_NAME[$pid]}"
            unset "PID_GPU[$pid]" "PID_NAME[$pid]"
            FREE+=("$g")
            echo "== $(date '+%H:%M:%S') $name finished on GPU $g, exit $rc"
            tail -4 "logs/slurm/celeba-learn-${JOB_ID}-${name}.txt" | sed 's/^/     /'
            [ "$rc" -ne 0 ] && FAILED+=("$name")
        done
    done
    echo "== all runs done; failed: [${FAILED[*]}]"
    for d in results/celeba/learned/*/eval_test/summary.md; do [ -f "$d" ] && { echo "== $d"; head -40 "$d"; }; done
    [ "${#FAILED[@]}" -eq 0 ]
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "CelebA learned probes: $RUNS" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "test seeds 16-19 (post-hoc)" "results/celeba/learned/*/eval_test/summary.md"
exit "$STATUS"
