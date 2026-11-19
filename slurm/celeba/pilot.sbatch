#!/bin/bash
# CelebA pilot (CPU, ~1 h): every backbone x head on the wide pilot rho grid, pilot seeds 100+, then
# the reliance / worst-group vs rho summary -> results/celeba/pilot/summary.md. Use it to check (and if
# needed change) rho_grid in configs/celeba.yaml BEFORE the heads zoo. Needs the features.
#   sbatch slurm/celeba/pilot.sbatch
#SBATCH --job-name=sp-celeba-pilot
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH -p u22-cpu
#SBATCH --cpus-per-task=40
#SBATCH --mem-per-cpu=2500
#SBATCH --time=12:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
export OMP_NUM_THREADS=1 SHORTCUT_DEVICE=cpu
pilot() {
    "$PY" scripts/celeba/train_zoo.py "${CFG_ARGS[@]}" --part pilot --jobs "${SLURM_CPUS_PER_TASK:-8}"
    local s=$?
    "$PY" scripts/celeba/summarise_zoo.py "${CFG_ARGS[@]}" --part pilot
    return $s
}
run_logged "CelebA: pilot (wide rho grid, pilot seeds)" "CelebA pilot" "results/celeba/pilot/summary.md" pilot
