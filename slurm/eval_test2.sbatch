#!/bin/bash
# FINAL TEST of the learned probes on the second test zoo (seeds 20-23, artifacts/zoo_test2).
# RUN THIS ONCE, and only after the user has decided that every learned-probe run, ablation and
# post-hoc variant is final. Its numbers are the clean test result: nothing about probes, runs,
# heads or hyperparameters may be chosen or changed after looking at them (anything done later is
# post-hoc and must be reported as such).
# For each run: scripts/eval_learned.py --run <run> --eval-zoo artifacts/zoo_test2
# --eval-seeds 20 21 22 23 -> <run>/eval_s20-23/{results.csv, results.json, summary.md,
# predictions.csv}; heads fitted on seeds 0-15 of artifacts/zoo with the fixed hyperparameters
# (results/final/chosen_hparams.json), exactly as for eval_s16-19. Then
# scripts/summarise_learned.py --eval eval_s20-23 -> results/learned/SUMMARY_eval_s20-23.md.
# Runs scored (default): every results/learned/<run>/ that has eval_s16-19/results.json, except the
# *_limit* timing pilots (41 runs: 24 from configs/learned_runs/all.txt, 10 from probegen.txt, 3 from neural_only.txt, 4 from
# probegen_retry.txt). RUNS=<file> instead: one run per line, either a run name / path
# (results/learned/<name>) or the learned_runs format "family variant k tag [extra args]".
# The list is printed before anything starts.
# Refuses to start unless artifacts/zoo_test2 has all 960 models (slurm/zoo_test2.sbatch). Uses the
# node's working GPUs, one run per GPU, 4 at a time. Runs that already have eval_s20-23/results.csv
# are skipped (eval_learned.py also refuses to overwrite them); FORCE=1 re-scores them (--force):
# don't, unless the user asks. Expected time: the eval_s16-19 comparison took 8-14 min per run
# (2,000 models x 7 probe sets x 4 heads x 2 variants), so 41 runs / 4 GPUs = ~11 rounds = ~2-2.5 h.
# Submit from the project root (same bad-node handling as zoo_test2.sbatch):
#   RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 \
#     sbatch --exclude=gnode066,gnode069,gnode076 slurm/eval_test2.sbatch
#   DRY_RUN=1 sbatch ... slurm/eval_test2.sbatch   # checks + prints the run list, scores nothing
# Per-run output: logs/slurm/evaltest2-<job>-<run>.txt.
#SBATCH --job-name=sp-eval-test2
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
EVAL_ZOO="artifacts/zoo_test2"
EVAL_NAME="eval_s20-23"
ROOT="results/learned"
if [ -n "${SP_DATASET:-}" ] && [ "$SP_DATASET" != mnist ]; then
    echo "SP_DATASET=$SP_DATASET: the learned probes are MNIST; unset it" >&2
    exit 1
fi

# The run list -> RUN_DIRS (results/learned/<name>)
RUN_DIRS=()
if [ -n "${RUNS:-}" ]; then
    while read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        if [ -z "${line// /}" ]; then continue; fi
        read -r f v k t _ <<< "$line"
        if [ -n "${k:-}" ]; then           # "family variant k tag [extra]"
            n="${f}_${v}_k${k}"
            if [ "${t:-}" != "-" ]; then n="${n}_${t}"; fi
        else                               # a run name or path
            n="$(basename "$f")"
        fi
        RUN_DIRS+=("$ROOT/$n")
    done < "$RUNS"
    SELECTION="runs listed in $RUNS"
else
    for d in "$ROOT"/*/; do
        d="${d%/}"
        case "$(basename "$d")" in *limit*) continue ;; esac
        if [ -f "$d/eval_s16-19/results.json" ]; then RUN_DIRS+=("$d"); fi
    done
    SELECTION="every $ROOT/<run> with eval_s16-19/results.json, minus *_limit* pilots"
fi

LABEL="Learned probes, FINAL TEST on seeds 20-23 (${#RUN_DIRS[@]} runs)"
if [ "${DRY_RUN:-0}" = 1 ]; then LABEL="$LABEL, DRY_RUN (nothing scored)"; fi
log_start "$LABEL" "slurm/eval_test2.sbatch ${RUNS:+RUNS=$RUNS}"
set +e
{
    echo "== run selection: $SELECTION -> ${#RUN_DIRS[@]} runs"
    printf '   %s\n' "${RUN_DIRS[@]}"
    [ "${#RUN_DIRS[@]}" -eq 0 ] && { echo "no runs selected"; exit 1; }

    echo "== test zoo check (expect 960)"
    # shellcheck disable=SC2086
    if ! zoo_complete "$EVAL_ZOO" $SEEDS; then
        echo "!! $EVAL_ZOO is not complete: run slurm/zoo_test2.sbatch first. Nothing scored."
        exit 1
    fi
    BAD=()
    for d in "${RUN_DIRS[@]}"; do
        [ -f "$d/config.json" ] && [ -f "$d/probes.npy" ] || BAD+=("$d")
    done
    if [ "${#BAD[@]}" -gt 0 ]; then
        echo "!! runs without config.json / probes.npy (not trained?): ${BAD[*]}. Nothing scored."
        exit 1
    fi

    gpu_diagnostics
    echo "(whole-job check status $? -- the per-GPU tests below decide which GPUs are used)"
    find_working_gpus
    if [ "${#GOOD[@]}" -eq 0 ]; then
        echo "no usable GPU on $(hostname)"
        resubmit_excluding_this_node slurm/eval_test2.sbatch
        exit 3
    fi

    # skip runs already scored on these seeds; FORCE=1 re-scores them
    TODO=()
    for d in "${RUN_DIRS[@]}"; do
        if [ "${FORCE:-0}" != 1 ] && [ -f "$d/$EVAL_NAME/results.csv" ]; then
            echo "== skip $(basename "$d") (already scored: $d/$EVAL_NAME/results.csv)"
        else
            TODO+=("$d")
        fi
    done
    echo "== ${#TODO[@]} run(s) to score on ${#GOOD[@]} GPU(s)$([ "${FORCE:-0}" = 1 ] && echo " (FORCE=1: re-scoring)")"
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "== DRY_RUN=1: stopping here, nothing scored"; exit 0; fi

    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / ${#GOOD[@]} ))
    FORCE_ARG=()
    [ "${FORCE:-0}" = 1 ] && FORCE_ARG=(--force)
    declare -A PID_GPU PID_NAME
    FREE=("${GOOD[@]}")
    FAILED=()
    start_run() {  # $1 = run dir, $2 = GPU
        local name logf
        name="$(basename "$1")"
        logf="logs/slurm/evaltest2-${JOB_ID}-${name}.txt"
        echo "== $(date '+%H:%M:%S') start $name on GPU $2 (log $logf)"
        CUDA_VISIBLE_DEVICES="$2" "$PY" scripts/eval_learned.py --run "$1" --eval-zoo "$EVAL_ZOO" \
            --eval-seeds $SEEDS ${FORCE_ARG[@]+"${FORCE_ARG[@]}"} > "$logf" 2>&1 &
        PID_GPU[$!]="$2"
        PID_NAME[$!]="$name"
    }
    next=0
    while [ "$next" -lt "${#TODO[@]}" ] || [ "${#PID_GPU[@]}" -gt 0 ]; do
        while [ "$next" -lt "${#TODO[@]}" ] && [ "${#FREE[@]}" -gt 0 ]; do
            start_run "${TODO[$next]}" "${FREE[0]}"
            FREE=("${FREE[@]:1}")
            next=$((next + 1))
        done
        sleep "${POLL:-20}"  # poll: Ada's bash 4.4 has no `wait -n -p`
        for pid in "${!PID_GPU[@]}"; do
            kill -0 "$pid" 2>/dev/null && continue
            wait "$pid"
            rc=$?
            g="${PID_GPU[$pid]}"; name="${PID_NAME[$pid]}"
            unset "PID_GPU[$pid]" "PID_NAME[$pid]"
            FREE+=("$g")
            echo "== $(date '+%H:%M:%S') $name finished on GPU $g, exit $rc"
            tail -3 "logs/slurm/evaltest2-${JOB_ID}-${name}.txt" | sed 's/^/     /'
            [ "$rc" -ne 0 ] && FAILED+=("$name")
        done
    done
    echo "== all runs done; failed: [${FAILED[*]}]"

    echo "== summary"
    "$PY" scripts/summarise_learned.py --eval "$EVAL_NAME"
    [ "${#FAILED[@]}" -eq 0 ]
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "$LABEL" \
    "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" "test seeds 20-23 (scored once)" \
    "results/learned/SUMMARY_$EVAL_NAME.md"
exit "$STATUS"
