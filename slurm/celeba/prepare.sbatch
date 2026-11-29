#!/bin/bash
# CelebA stage 1 (CPU on u22, no GPU, minutes): dataset statistics, feasibility of every (mapping, rho) cell, and the
# fixed probe set (k per type, tiers 0-2) -> artifacts/celeba/probes/, results/celeba/data/.
# Exits 2 if a (mapping, rho) cell needs more images than CelebA has (then fix configs/celeba.yaml).
#   sbatch slurm/celeba/prepare.sbatch            FORCE=1: rebuild the probes (invalidates the zoo's probes.npz)
#SBATCH --job-name=sp-celeba-prepare
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
# CPU only, but on u22 (no --gres): account research cannot use u22-cpu
#SBATCH -p u22
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4000
#SBATCH --time=02:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
CMD=("$PY" scripts/celeba/prepare.py "${CFG_ARGS[@]}")
[ "${FORCE:-0}" = 1 ] && CMD+=(--force)
run_logged "CelebA: prepare (stats, feasibility, probes)" "CelebA prepare" "results/celeba/data/stats.md" "${CMD[@]}"
