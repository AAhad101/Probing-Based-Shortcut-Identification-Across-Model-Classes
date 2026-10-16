#!/bin/bash
# Pilot Stage 2 top-up: rho = 0.995, 0.998, 0.999 (90 models: 3 rho x 2 families x 5 targets
# x 3 seeds), to fill the gap between rho 0.99 and 1.0 before choosing the zoo's rho grid.
# Results go into the same artifacts/pilot/stage2 folder, so the Stage 2 summary
# (results/pilot_stage2/, incl. reliance_vs_rho_zoom.png) is regenerated with all 12 rho values.
# Submit from the project root:   sbatch -C 2080ti slurm/pilot_topup.sbatch
# Resubmitting resumes (finished models are skipped). ~15-30 min incl. feature precomputation.
#SBATCH --job-name=sp-topup
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=38
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
source slurm/run_pilot.sh
run_pilot 2 --rhos 0.995 0.998 0.999
