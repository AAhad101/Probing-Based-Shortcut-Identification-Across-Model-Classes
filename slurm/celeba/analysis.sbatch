#!/bin/bash
# CelebA post-hoc analyses (CPU on u22, no GPU; scripts/celeba/analysis.py). Nothing is tuned: every detector
# uses results/celeba/meta/chosen_hparams.json. Steps (STEPS, default all but ood):
#   ablation   probe-type ablation, dev seeds, leave-one-seed-out
#   holdout    leave-one-kind / backbone / head-out transfer, dev seeds
#   audit      direct-audit baseline from labelled face probes (dev + test models, nothing fitted)
#   bootstrap  95 % intervals from the saved test predictions (+ audit); test seeds not re-scored
#   confusion  mapping confusion + attribute spill-over (saved test predictions)
#   ood        detector trained on the dev zoo -> unseen backbone (needs PART=ood heads first); scored once
# Output: results/celeba/analysis/<step>/summary.md. 34 CPUs leave room under the 40-CPU QoS cap.
#   sbatch slurm/celeba/analysis.sbatch
#   STEPS=ood sbatch slurm/celeba/analysis.sbatch
#SBATCH --job-name=sp-celeba-analysis
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
# CPU only, but on u22 (no --gres): account research cannot use u22-cpu
#SBATCH -p u22
#SBATCH --cpus-per-task=34
#SBATCH --mem-per-cpu=2500
#SBATCH --time=1-00:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
export OMP_NUM_THREADS=1 SHORTCUT_DEVICE=cpu
STEPS="${STEPS:-audit bootstrap confusion ablation holdout}"
analysis() {
    "$PY" scripts/celeba/analysis.py $STEPS "${CFG_ARGS[@]}" --jobs "${SLURM_CPUS_PER_TASK:-8}"
}
run_logged "CelebA: post-hoc analyses ($STEPS)" "CelebA analysis ($STEPS)" "results/celeba/analysis/*/summary.md" analysis
