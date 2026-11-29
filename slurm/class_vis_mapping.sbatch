#!/bin/bash
# Class visualisation as a mapping predictor (post-hoc, MNIST dev seeds; scripts/class_vis_mapping.py):
# grey test digits pushed towards every class through each differentiable zoo model, cue read off the
# results, decoded to a mapping. Output: results/openworld/class_vis/{models.csv, summary.md, examples_*.png}
#   sbatch --exclude=gnode066,gnode069,gnode076 slurm/class_vis_mapping.sbatch
#   ARGS="--seeds 0 --limit 6" sbatch slurm/class_vis_mapping.sbatch          # quick look
#SBATCH --job-name=sp-classvis
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --mem-per-cpu=3000
#SBATCH --time=0-12:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
gpu_diagnostics > >(tee -a "$RUNLOG") 2>&1 || true
find_working_gpus > >(tee -a "$RUNLOG") 2>&1          # sets GOOD
if [ "${#GOOD[@]}" -eq 0 ]; then
    echo "no usable GPU on $(hostname): exit 3" | tee -a "$RUNLOG"
    resubmit_excluding_this_node slurm/class_vis_mapping.sbatch
    exit 3
fi
export CUDA_VISIBLE_DEVICES="${GOOD[0]}" OMP_NUM_THREADS=4 PYTHONWARNINGS=ignore
read -r -a EXTRA <<< "${ARGS:-}"
run_logged "Class visualisation as a mapping predictor (post-hoc, dev seeds) ${ARGS:-}" "Class-vis mapping test" \
    "results/openworld/class_vis/summary.md" "$PY" -u scripts/class_vis_mapping.py --device cuda "${EXTRA[@]}"
