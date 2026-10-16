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
