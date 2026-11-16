#!/bin/bash
# Whole-node learned-probe job: all 4 GPUs of one node, the 4 k = 64 runs in parallel (one per GPU).
# Asking for the whole node sidesteps the single-GPU device mix-up seen on the driver-595 nodes
# (jobs 82235, 82257). Steps:
#   1. GPU diagnostics for the whole job (slurm/env.sh:gpu_diagnostics)
#   2. each GPU tested on its own (CUDA_VISIBLE_DEVICES=<one>) -> list of working GPUs
#   3. the runs in $CONFIGS are started on the working GPUs; when a run finishes, the next one
#      takes its GPU. Each run = learn_probes.py, then eval_learned.py (seeds 16-19).
#   sbatch slurm/learn_probes_node.sbatch                              # the 4 runs, k = 64
#   GPU_ONLY=1 sbatch slurm/learn_probes_node.sbatch                   # steps 1-2 only (~2 min)
#   EPOCHS=1 LIMIT=200 sbatch slurm/learn_probes_node.sbatch           # timing pilot, all 4 configs
#   CONFIGS="colour:generator lsb:generator" sbatch slurm/learn_probes_node.sbatch
#   RUNS=configs/learned_runs/extras.txt sbatch slurm/learn_probes_node.sbatch   # any list, 4 at a time
# Finished runs (eval_s16-19/results.csv exists) are skipped, so resubmitting resumes (FORCE=1: redo).
# Bad nodes (a crashed GPU breaks CUDA for the whole node: gnode066, gnode069): exclude them, and
# RESUBMIT=3 makes the job resubmit itself with the node it landed on excluded if no GPU works:
#   RUNS=configs/learned_runs/all.txt RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 \
#     sbatch --exclude=gnode066,gnode069,gnode076 slurm/learn_probes_node.sbatch
# THEN_TEST2=1 chains the one-time seed 20-23 test: if every run succeeds, the job submits
# slurm/eval_test2.sbatch itself (RUNS dropped, so it scores every finished run).
# Per-run output: logs/slurm/learn-<job>-<family>_<variant>.txt; results as learn_probes.sbatch.
#SBATCH --job-name=sp-learn-node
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
K="${K:-64}"
# Run list: one run per line "family variant k tag [extra learn_probes.py args]" ("-" = no tag),
# from the file $RUNS (e.g. configs/learned_runs/extras.txt), else the 4 $CONFIGS at k=$K.
RUN_LINES=()
if [ -n "${RUNS:-}" ]; then
    while read -r line || [ -n "$line" ]; do
        line="${line%%#*}"
        [ -n "${line// /}" ] && RUN_LINES+=("$line")
    done < "$RUNS"
else
    read -r -a CONFIGS <<< "${CONFIGS:-colour:generator colour:direct lsb:generator lsb:direct}"
    for c in "${CONFIGS[@]}"; do RUN_LINES+=("${c%%:*} ${c##*:} $K -"); done
fi
IFS=',' read -r -a JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"

log_start "Learned probes, whole node: ${RUNS:-${#RUN_LINES[@]} runs}" "slurm/learn_probes_node.sbatch"
set +e
{
    # 1. the whole job's view
    gpu_diagnostics
    echo "(whole-job check status $? -- the per-GPU tests below decide which GPUs are used)"

    # 2. every GPU alone
    GOOD=()
    for g in "${JOB_GPUS[@]}"; do
        echo "== GPU test: CUDA_VISIBLE_DEVICES=$g"
        if CUDA_VISIBLE_DEVICES="$g" "$PY" slurm/gpu_check.py; then GOOD+=("$g"); fi
    done
    echo "== working GPUs: [${GOOD[*]}] of [${JOB_GPUS[*]}] on $(hostname)"
    if [ "${#GOOD[@]}" -eq 0 ]; then
        echo "no usable GPU on $(hostname)"
        # RESUBMIT=n: submit this job again (same env: RUNS, EPOCHS, ...) with this node excluded,
        # at most n more times. EXCLUDE carries the bad nodes found so far.
        if [ "${RESUBMIT:-0}" -gt 0 ]; then
            NEW_EXCLUDE="${EXCLUDE:+$EXCLUDE,}$(hostname -s)"
            echo "== resubmitting with --exclude=$NEW_EXCLUDE ($(( RESUBMIT - 1 )) resubmits left)"
            RESUBMIT=$(( RESUBMIT - 1 )) EXCLUDE="$NEW_EXCLUDE" \
                sbatch --exclude="$NEW_EXCLUDE" slurm/learn_probes_node.sbatch
        fi
        exit 3
    fi
    if [ "${GPU_ONLY:-0}" = 1 ]; then echo "== GPU_ONLY=1: stopping here"; exit 0; fi

    # 3. the runs, at most one per working GPU at a time
    export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-8} / ${#GOOD[@]} ))
    declare -A PID_GPU PID_NAME
    FREE=("${GOOD[@]}")
    FAILED=()
    start_run() {  # $1 = run line "family variant k tag [extra]", $2 = GPU
        local family variant k tag extra name out logf
        read -r family variant k tag extra <<< "$1"
        name="${family}_${variant}_k${k}"
        [ "$tag" != "-" ] && name="${name}_${tag}"
        out="results/learned/${name}"
        [ "${LIMIT:-0}" != 0 ] && out="${out}_limit${LIMIT}"
        logf="logs/slurm/learn-${JOB_ID}-${name}.txt"
        echo "== $(date '+%H:%M:%S') start $name on GPU $2 -> $out ${extra:+(extra: $extra) }(log $logf)"
        (
            export CUDA_VISIBLE_DEVICES="$2"
            # shellcheck disable=SC2086
            "$PY" scripts/learn_probes.py --family "$family" --variant "$variant" --k "$k" \
                --epochs "${EPOCHS:-50}" --limit "${LIMIT:-0}" --out "$out" $extra &&
            "$PY" scripts/eval_learned.py --run "$out" --force
        ) > "$logf" 2>&1 &
        PID_GPU[$!]="$2"
        PID_NAME[$!]="$name"
    }
    # skip runs that already finished (resubmitting resumes); FORCE=1 reruns everything
    TODO=()
    for line in "${RUN_LINES[@]}"; do
        read -r f v k t _ <<< "$line"
        n="${f}_${v}_k${k}"; [ "$t" != "-" ] && n="${n}_${t}"
        d="results/learned/${n}"; [ "${LIMIT:-0}" != 0 ] && d="${d}_limit${LIMIT}"
        if [ "${FORCE:-0}" != 1 ] && [ -f "$d/eval_s16-19/results.csv" ]; then
            echo "== skip $n (done: $d/eval_s16-19/results.csv)"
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
        sleep "${POLL:-20}"  # poll: Ada's bash 4.4 has no `wait -n -p`
        for pid in "${!PID_GPU[@]}"; do
            kill -0 "$pid" 2>/dev/null && continue
            wait "$pid"
            rc=$?
            g="${PID_GPU[$pid]}"; name="${PID_NAME[$pid]}"
            unset "PID_GPU[$pid]" "PID_NAME[$pid]"
            FREE+=("$g")
            echo "== $(date '+%H:%M:%S') $name finished on GPU $g, exit $rc"
            echo "   last lines of logs/slurm/learn-${JOB_ID}-${name}.txt:"
            tail -4 "logs/slurm/learn-${JOB_ID}-${name}.txt" | sed 's/^/     /'
            [ "$rc" -ne 0 ] && FAILED+=("$name")
        done
    done
    echo "== all runs done; failed: [${FAILED[*]}]"
    [ "${#FAILED[@]}" -eq 0 ]
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Learned probes, whole node: ${RUNS:-${#RUN_LINES[@]} runs}" \
    "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" "val seeds 16-19" "results/learned/*/eval_s16-19/summary.md"
# THEN_TEST2=1: when every run succeeded, submit the one-time seed 20-23 test (slurm/eval_test2.sbatch)
# with the bad nodes found so far excluded. Survives RESUBMIT (the variable travels with the job).
# RUNS etc. are dropped so eval_test2 scores every finished run, not just this list.
if [ "$STATUS" -eq 0 ] && [ "${THEN_TEST2:-0}" = 1 ]; then
    echo "== all runs OK: submitting slurm/eval_test2.sbatch (THEN_TEST2=1, exclude: ${EXCLUDE:-none})"
    env -u RUNS -u CONFIGS -u FORCE -u LIMIT -u EPOCHS -u GPU_ONLY -u THEN_TEST2 -u DRY_RUN \
        RESUBMIT=3 EXCLUDE="${EXCLUDE:-}" sbatch ${EXCLUDE:+--exclude=$EXCLUDE} slurm/eval_test2.sbatch
elif [ "${THEN_TEST2:-0}" = 1 ]; then
    echo "== THEN_TEST2=1 but this job failed (status $STATUS): eval_test2 NOT submitted"
fi
exit "$STATUS"
