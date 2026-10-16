#!/bin/bash
# Pilot Stage 1 (39 models, cue-only) then Stage 2 (270 models, rho sweep) in one job.
# Whole node: 4 GPUs, 40 CPUs. Stage 2 runs even if some Stage 1 models fail.
# Submit from the project root:   sbatch slurm/pilot_all.sbatch
# Resubmitting resumes both stages (finished models are skipped).
# Tune with env vars / flags, e.g.:
#   JOBS_PER_GPU=3 CPU_WORKERS=6 sbatch slurm/pilot_all.sbatch
#   sbatch --exclude=gnode[01-42] slurm/pilot_all.sbatch        # RTX 2080 Ti nodes only
#SBATCH --job-name=sp-pilot
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p long
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:4
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-12:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
source slurm/run_pilot.sh

status1=0
run_pilot 1 || status1=$?
status2=0
run_pilot 2 || status2=$?
echo "stage 1 exit $status1, stage 2 exit $status2"
[ "$status1" -eq 0 ] && [ "$status2" -eq 0 ]
