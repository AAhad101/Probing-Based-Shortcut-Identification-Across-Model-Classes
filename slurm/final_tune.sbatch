#!/bin/bash
# Final evaluation, step 1 (dev seeds only): per family and head (lr, mlp, rf, mtl), choose the
# hyperparameters by leave-one-seed-out CV over dev seeds 0-15 on tier-0 probes / logp
# descriptor. Never reads the locked test seeds 16-19. Reads the descriptor cache only.
# Output: results/final/chosen_hparams.json (check it, then run slurm/final_eval.sbatch).
#   sbatch slurm/final_tune.sbatch
# CPU work; the GPU is only requested because u22 is the partition known to work.
#SBATCH --job-name=sp-final-tune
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
export OMP_NUM_THREADS=1   # parallelism comes from the grid searches' worker processes
K="${K:-64}"
OUT=results/final
CMD=("$PY" scripts/final_eval.py --tune-only --groups tiers --tune-group tier0 --tune-variant logp
     --out "$OUT" --k "$K" --jobs "${SLURM_CPUS_PER_TASK:-8}")

log_start "Final evaluation, step 1: tune heads on dev seeds (tier0/logp, k=$K)" "${CMD[*]}"
set +e
{
    echo "== $(date) on $(hostname)"
    "${CMD[@]}"
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Final eval: tune (tier0/logp, LOSO)" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "dev seeds 0-15" "$OUT/chosen_hparams.json"
exit "$STATUS"
