#!/bin/bash
# CelebA stage 2 (1 GPU, ~15-30 min): frozen-backbone features of all 202,599 images, ONE pass over the
# JPEGs for every backbone in the config (resnet50 2048-d, vit_b16 768-d, clip_b32 512-d; fp16, ~1.4 GB)
# + the probes' features -> artifacts/celeba/features/. Finished backbones are skipped (resumes).
#   sbatch slurm/celeba/features.sbatch
#   BACKBONES="resnet50" LIMIT=2000 sbatch slurm/celeba/features.sbatch     # smoke test
#SBATCH --job-name=sp-celeba-features
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH -p u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=10
#SBATCH --mem-per-cpu=4000
#SBATCH --time=08:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
if ! gpu_diagnostics > >(tee -a "$RUNLOG") 2>&1; then
    echo "CUDA unusable on $(hostname): exit 3" | tee -a "$RUNLOG"
    resubmit_excluding_this_node slurm/celeba/features.sbatch
    exit 3
fi
stage_images
CMD=("$PY" scripts/celeba/extract_features.py "${CFG_ARGS[@]}" "${IMG_ARGS[@]}"
     --workers $(( ${SLURM_CPUS_PER_TASK:-10} - 1 )) --batch "${BATCH:-256}")
[ -n "${BACKBONES:-}" ] && CMD+=(--backbones $BACKBONES)
[ -n "${LIMIT:-}" ] && CMD+=(--limit "$LIMIT")
run_logged "CelebA: feature extraction" "CelebA features" "artifacts/celeba/features/" "${CMD[@]}"
