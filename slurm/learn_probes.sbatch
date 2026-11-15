#!/bin/bash
# Learn probes for one family / variant / probe count on one GPU, then compare them with fixed
# random probes at the same count on the validation seeds 16-19 (development numbers only).
#   FAMILY=colour sbatch slurm/learn_probes.sbatch                       # generator, k = 64
#   FAMILY=lsb VARIANT=direct K=64 sbatch slurm/learn_probes.sbatch
#   FAMILY=colour EPOCHS=1 LIMIT=200 sbatch slurm/learn_probes.sbatch    # timing pilot
# Output: results/learned/<family>_<variant>_k<k>/ (probes.npy, history.json, eval_s16-19/).
#SBATCH --job-name=sp-learn-probes
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
FAMILY="${FAMILY:?set FAMILY=colour or FAMILY=lsb}"
VARIANT="${VARIANT:-generator}"
K="${K:-64}"
OUT="${OUT:-results/learned/${FAMILY}_${VARIANT}_k${K}}"
CMD=("$PY" scripts/learn_probes.py --family "$FAMILY" --variant "$VARIANT" --k "$K" --epochs "${EPOCHS:-50}"
     --limit "${LIMIT:-0}" --out "$OUT")
EVAL=("$PY" scripts/eval_learned.py --run "$OUT" --force)

# Print GPU diagnostics, and stop if CUDA is unusable (job 81808 on gnode069 silently fell back to
# CPU). The output (top of logs/slurm/<job>.out) says why; SKIP_GPU_CHECK=1 to skip.
if [ "${SKIP_GPU_CHECK:-0}" != 1 ]; then
    set +e
    gpu_diagnostics
    GPU_OK=$?
    set -e
    if [ "$GPU_OK" -ne 0 ]; then
        echo "CUDA not usable on $(hostname): see the diagnostics above; resubmit with --exclude=$(hostname)" >&2
        exit 3
    fi
fi

log_start "Learned probes: $FAMILY / $VARIANT / k=$K" "${CMD[*]} && ${EVAL[*]}"
set +e
{
    echo "== $(date) on $(hostname)"
    nvidia-smi --query-gpu=index,name,memory.total --format=csv 2>/dev/null
    "${CMD[@]}" && { echo "== comparison with random probes (seeds 16-19)"; "${EVAL[@]}"; }
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Learned probes: $FAMILY / $VARIANT / k=$K" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "val seeds 16-19" "$OUT/eval_s16-19/summary.md"
exit "$STATUS"
