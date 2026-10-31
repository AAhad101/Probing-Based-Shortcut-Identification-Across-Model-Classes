#!/bin/bash
# Final evaluation, step 2 (scores the LOCKED test seeds 16-19 — run once): with the
# hyperparameters from slurm/final_tune.sbatch, refit every head on all dev models for
# tiers 0/1/2 x logp/centred/entropy and predict the test models. Refuses to overwrite
# existing test results (results/final/results.csv); FORCE=1 to redo.
# Output: results/final/{summary.md, results.csv, results.json, predictions_<family>.csv}
#   sbatch slurm/final_eval.sbatch
#   sbatch --dependency=afterok:<final_tune job id> slurm/final_eval.sbatch   # chained
#SBATCH --job-name=sp-final-eval
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=2500
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
export OMP_NUM_THREADS=1
K="${K:-64}"
OUT=results/final
if [ ! -f "$OUT/chosen_hparams.json" ]; then
    echo "missing $OUT/chosen_hparams.json: run slurm/final_tune.sbatch first" >&2
    exit 1
fi
CMD=("$PY" scripts/final_eval.py --score-test --hparams "$OUT/chosen_hparams.json" --groups tiers
     --tune-group tier0 --tune-variant logp --out "$OUT" --k "$K" --jobs "${SLURM_CPUS_PER_TASK:-8}")
[ "${FORCE:-0}" = 1 ] && CMD+=(--force)

log_start "Final evaluation, step 2: score locked test seeds 16-19 (tiers x variants x heads, k=$K)" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname)"
    "${CMD[@]}"
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Final eval: test seeds 16-19" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "test seeds 16-19" "$OUT/summary.md"
exit "$STATUS"
