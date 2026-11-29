# Sourced by every Ada job script (slurm/*.sbatch). Submit jobs from the project root.
set -euo pipefail

PROJECT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$PROJECT"
if [ ! -f pyproject.toml ] || [ ! -x .venv/bin/python ]; then
    echo "run 'bash slurm/setup_ada.sh' first and submit jobs from the project root" >&2
    exit 1
fi

export PY="$PROJECT/.venv/bin/python"
export TORCH_HOME="$PROJECT/artifacts/torch"     # ResNet-18 weights (downloaded by setup)
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl-$USER"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2                          # per worker process; the launcher also limits threads

# Feature cache on node-local scratch (fast; wiped after ~7 days; recomputed per node).
for d in "/ssd_scratch/$USER" "/scratch/$USER"; do
    if mkdir -p "$d" 2>/dev/null; then SCRATCH_ROOT="$d"; break; fi
done
export FEATURES="${SCRATCH_ROOT:-$PROJECT/artifacts}/shortcut_probe/features"
mkdir -p "$FEATURES" logs/slurm

JOB_ID="${SLURM_JOB_ID:-local}"
RUNLOG="logs/slurm/run-$JOB_ID.txt"
JOB_START=$(date +%s)

# Number of GPUs given to this job -> "0 1 2 3" (indices are relative to CUDA_VISIBLE_DEVICES).
gpu_list() {
    local n=0
    if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
        n=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c . || true)
    fi
    [ "$n" -gt 0 ] && seq -s ' ' 0 $((n - 1)) || true
}

# Print everything needed to see why a GPU is or isn't usable inside this job, then run
# slurm/gpu_check.py (CUDA driver + torch test). Returns 0 if CUDA works, 3 if not.
gpu_diagnostics() {
    echo "== GPU diagnostics: $(hostname), job ${SLURM_JOB_ID:-local}, $(date)"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}" \
         "SLURM_STEP_GPUS=${SLURM_STEP_GPUS:-unset} GPU_DEVICE_ORDINAL=${GPU_DEVICE_ORDINAL:-unset}"
    echo "-- system: $(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"), kernel $(uname -r)," \
         "glibc $(getconf GNU_LIBC_VERSION 2>/dev/null | cut -d' ' -f2), $(sinfo --version 2>/dev/null || echo 'slurm ?')"
    echo "-- nvidia-smi"
    nvidia-smi --query-gpu=index,name,driver_version,compute_mode,persistence_mode,memory.used,memory.total \
        --format=csv 2>&1 || true
    nvidia-smi --query-gpu=index,pci.bus_id,uuid --format=csv,noheader 2>&1 || true
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv 2>&1 || true
    echo "-- driver"
    head -1 /proc/driver/nvidia/version 2>&1 || true
    (lsmod 2>/dev/null | grep -E "^nvidia") || echo "(no nvidia modules listed by lsmod)"
    echo "-- device files"
    ls -l /dev/nvidia* 2>&1 || true
    echo "-- limits (address-space / memory limits can break CUDA init)"
    echo "ulimit -v (virtual memory): $(ulimit -v)   ulimit -l (locked): $(ulimit -l)   ulimit -n: $(ulimit -n)"
    echo "-- cgroup"
    cat /proc/self/cgroup 2>&1 | head -12 || true
    local devcg
    devcg=$(awk -F: '$2 ~ /devices/ {print $3}' /proc/self/cgroup 2>/dev/null | head -1)
    if [ -n "$devcg" ] && [ -r "/sys/fs/cgroup/devices$devcg/devices.list" ]; then
        echo "devices allowed (c 195:* = nvidia GPUs/ctl, other majors include nvidia-uvm):"
        cat "/sys/fs/cgroup/devices$devcg/devices.list"
    fi
    echo "-- environment"
    env | grep -iE "^(cuda|nvidia|ld_library|ld_preload|torch|omp_|mkl_)" || echo "(nothing CUDA-related set)"
    echo "-- python / torch"
    "$PY" slurm/gpu_check.py
    local rc=$?
    echo "== end of GPU diagnostics (status $rc)"
    return $rc
}

# Append a job header to log.md.  $1 = title, $2 = command line
log_start() {
    {
        echo
        echo "## $(date '+%Y-%m-%d %H:%M') — $1 (job $JOB_ID)"
        echo
        echo "- node: $(hostname); GPUs: ${CUDA_VISIBLE_DEVICES:-none}; CPUs: ${SLURM_CPUS_PER_TASK:-?}"
        echo "- GPU model: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | sort | uniq -c | xargs || echo n/a)"
        echo "- git commit: $(git rev-parse --short HEAD 2>/dev/null || echo n/a)"
        echo "- command: \`$2\`"
    } >> log.md
}

# Append status + the job's full output to log.md.  $1 = exit status
log_end() {
    local mins=$(( ($(date +%s) - JOB_START) / 60 ))
    {
        echo "- finished: $(date '+%Y-%m-%d %H:%M'), $mins min, exit status $1"
        echo
        echo "<details><summary>full output</summary>"
        echo
        echo '```'
        cat "$RUNLOG" 2>/dev/null || echo "(no output captured)"
        echo '```'
        echo
        echo "</details>"
    } >> log.md
}

# Append one row to the run-history table at the end of progress.md.
# $1 = what, $2 = status, $3 = counts, $4 = where the results are
progress_row() {
    echo "| $(date '+%Y-%m-%d %H:%M') | $JOB_ID | $1 | $2 | $3 | $4 |" >> progress.md
}

# "N ok, M failed" for a pilot output directory.
count_runs() {
    local dir=$1 ok failed
    ok=$( (find "$dir" -mindepth 2 -maxdepth 2 -name metrics.json 2>/dev/null || true) | wc -l | xargs)
    failed=0
    for e in "$dir"/*/error.txt; do
        [ -f "$e" ] && [ ! -f "$(dirname "$e")/metrics.json" ] && failed=$((failed + 1))
    done
    echo "$ok ok, $failed failed"
}

# Test every GPU of the job on its own (CUDA_VISIBLE_DEVICES=<one> slurm/gpu_check.py).
# Sets JOB_GPUS (the job's CUDA device ids) and GOOD (the ones that work). A crashed GPU can
# break CUDA for the whole node (gnode066, gnode069), then GOOD is empty.
find_working_gpus() {
    IFS=',' read -r -a JOB_GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
    GOOD=()
    local g
    for g in "${JOB_GPUS[@]}"; do
        echo "== GPU test: CUDA_VISIBLE_DEVICES=$g"
        if CUDA_VISIBLE_DEVICES="$g" "$PY" slurm/gpu_check.py; then GOOD+=("$g"); fi
    done
    echo "== working GPUs: [${GOOD[*]}] of [${JOB_GPUS[*]}] on $(hostname)"
}

# RESUBMIT=n (opt-in): submit job script $1 again with this node added to EXCLUDE, at most n more
# times. The environment (RUNS, FORCE, ...) is passed on by sbatch.
resubmit_excluding_this_node() {
    if [ "${RESUBMIT:-0}" -gt 0 ]; then
        local new_exclude="${EXCLUDE:+$EXCLUDE,}$(hostname -s)"
        echo "== resubmitting $1 with --exclude=$new_exclude ($(( RESUBMIT - 1 )) resubmits left)"
        RESUBMIT=$(( RESUBMIT - 1 )) EXCLUDE="$new_exclude" sbatch --exclude="$new_exclude" "$1"
    fi
}

# zoo_complete <zoo root> <seed>...: is every model of the zoo grid (2 families x 5 kinds x
# mappings x rho grid + 1.0) for these seeds finished (metrics.json)? Prints the count.
zoo_complete() {
    "$PY" - "$@" <<'PYEOF'
import sys
from shortcut_probe.data.config import load_config
from shortcut_probe.zoo.run import is_done
from shortcut_probe.zoo.zoo import zoo_specs
root, seeds = sys.argv[1], tuple(int(s) for s in sys.argv[2:])
specs = zoo_specs(seeds=seeds, num_mappings=load_config().num_mappings)
missing = [s.id for s in specs if not is_done(s, root)]
print(f"{root}: {len(specs) - len(missing)} / {len(specs)} models finished for seeds {list(seeds)}"
      + (f"; missing e.g. {missing[:5]}" if missing else ""))
sys.exit(1 if missing else 0)
PYEOF
}

# run_logged <log.md title> <progress.md "what"> <where results are> <command...>
# Runs the command (or a bash function) with output to the job log and $RUNLOG, appends the log.md
# section and the progress.md row, and returns the command's status.
run_logged() {
    local title=$1 what=$2 where=$3
    shift 3
    log_start "$title" "$*"
    set +e
    {
        echo "== $(date) on $(hostname)"
        "$@"
    } 2>&1 | tee -a "$RUNLOG"
    local status=${PIPESTATUS[0]}
    set -e
    log_end "$status"
    progress_row "$what" "$([ "$status" -eq 0 ] && echo done || echo "exit $status")" "-" "$where"
    return "$status"
}
