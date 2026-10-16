#!/bin/bash
# Pilot Stage 2 — reliance vs rho (270 models). Whole node: 4 GPUs, 40 CPUs.
# Submit from the project root:   sbatch slurm/pilot_stage2.sbatch
# Resubmitting resumes (finished models are skipped).
# Tune with env vars, e.g.:        JOBS_PER_GPU=3 CPU_WORKERS=6 sbatch slurm/pilot_stage2.sbatch
#SBATCH --job-name=sp-pilot2
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p long
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
source slurm/run_pilot.sh
run_pilot 2
