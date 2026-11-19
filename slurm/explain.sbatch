#!/bin/bash
# Grad-CAM-style explanations (post-hoc, dev seeds only; no test seed is read):
#   1 attribution   which probe types / class outputs the 4 heads use (needs artifacts/detector)
#   2 saliency      learned-probe pixels behind the mapping decision (main generator runs, seeds 0-2)
#   3 cue_matrix    each model's cue -> class matrix from the tier-2 cue_only probes
# Output: results/explain/{attribution, cue_matrix}/, results/learned/<run>/saliency_mtl/
#   sbatch slurm/explain.sbatch                       # all three
#   PARTS="cue_matrix" sbatch slurm/explain.sbatch    # any subset of: attribution saliency cue_matrix
#SBATCH --job-name=sp-explain
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
read -r -a PARTS <<< "${PARTS:-attribution saliency cue_matrix}"
RUNS_SAL=(colour_generator_k64 lsb_generator_k64)

log_start "Explanations (post-hoc, dev seeds): ${PARTS[*]}" "slurm/explain.sbatch"
set +e
{
    echo "== $(date) on $(hostname)"
    STATUS=0
    for part in "${PARTS[@]}"; do
        echo "== $(date '+%H:%M:%S') part: $part"
        case "$part" in
        attribution)
            OMP_NUM_THREADS=1 "$PY" scripts/explain_attribution.py --probe-groups tier0 tier1 tier2 \
                --jobs "${SLURM_CPUS_PER_TASK:-8}" || STATUS=1 ;;
        saliency)
            for r in "${RUNS_SAL[@]}"; do
                "$PY" scripts/explain_saliency.py --run "results/learned/$r" || STATUS=1
            done ;;
        cue_matrix)
            "$PY" scripts/explain_cue_matrix.py || STATUS=1 ;;
        *) echo "unknown part $part"; STATUS=2 ;;
        esac
    done
    exit "$STATUS"
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Explanations: ${PARTS[*]}" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "dev seeds" "results/explain/*/summary.md"
exit "$STATUS"
