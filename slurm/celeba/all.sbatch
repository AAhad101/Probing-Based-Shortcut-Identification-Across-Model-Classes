#!/bin/bash
# Master job for the whole CelebA pipeline (feature extraction -> pilot -> head zoo + fine-tuned zoo
# -> meta-classifier tuning and the one-time test). This tiny CPU job only submits the stage jobs,
# chained with afterok (see slurm/celeba/submit_all.sh); it finishes in seconds and each stage then
# gets the resources it needs (GPU node for features / fine-tuning, CPU nodes for the rest).
#   sbatch slurm/celeba/all.sbatch
#   STAGES="heads finetune meta" EXCLUDE=gnode066 sbatch slurm/celeba/all.sbatch
#SBATCH --job-name=sp-celeba-all
#SBATCH -A research
#SBATCH --qos=medium
# CPU only, but on u22 (no --gres): account research cannot use u22-cpu
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1000
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
bash slurm/celeba/submit_all.sh
