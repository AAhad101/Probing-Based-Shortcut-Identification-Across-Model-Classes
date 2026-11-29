#!/bin/bash
# CelebA head zoo (CPU on u22, no GPU, ~1-3 h on 38 CPUs): backbones x {lr, svm, mlp} x 8 mappings x (rho_grid + 1.0)
# x seeds 0-19 = 8,640 models on the cached features -> artifacts/celeba/zoo/<id>/ (heads + probe
# log-probs + test metrics, no images read). Finished models are skipped: resubmit to resume.
# Ends with results/celeba/heads/summary.md; exits 1 if any model is missing.
#   sbatch slurm/celeba/heads.sbatch
#   KINDS="resnet50_lr clip_b32_svm" sbatch slurm/celeba/heads.sbatch
#   PART=ood sbatch slurm/celeba/heads.sbatch     # out-of-zoo backbone(s) (needs their features) -> artifacts/celeba/zoo_ood
#SBATCH --job-name=sp-celeba-heads
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
# CPU only, but on u22 (no --gres): account research cannot use u22-cpu
#SBATCH -p u22
#SBATCH --cpus-per-task=38
#SBATCH --mem-per-cpu=2500
#SBATCH --time=2-00:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
export OMP_NUM_THREADS=1 SHORTCUT_DEVICE=cpu
heads() {
    local args=(--part "$PART" --jobs "${SLURM_CPUS_PER_TASK:-8}")
    [ -n "${KINDS:-}" ] && args+=(--kinds $KINDS)
    "$PY" scripts/celeba/train_zoo.py "${CFG_ARGS[@]}" "${args[@]}" || return $?
    "$PY" scripts/celeba/summarise_zoo.py "${CFG_ARGS[@]}" --part "$PART" --check
}
PART="${PART:-heads}"
run_logged "CelebA: head zoo, part $PART (frozen backbones x lr/svm/mlp)" "CelebA head zoo ($PART)" \
    "results/celeba/$PART/summary.md" heads
