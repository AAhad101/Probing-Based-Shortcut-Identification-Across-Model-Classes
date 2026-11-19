#!/bin/bash
# CelebA fine-tuned subset (whole node, 4 GPUs, ~10-12 h): resnet50_ft x 8 mappings x (rho_grid + 1.0)
# x the config's finetune seeds (0-7 dev + 16-19 test) = 576 models, one shard per working GPU
# -> artifacts/celeba/zoo_ft/<id>/ (probe log-probs + test metrics; weights are NOT kept, set
# KEEP_WEIGHTS=<dir> to keep them, ~100 MB each). Finished models are skipped: resubmit to resume.
# Needs only the probes (prepare), not the features. Ends with summarise --check (exit 1 if incomplete).
#   sbatch slurm/celeba/finetune.sbatch
#   MAX_EPOCHS=1 LIMIT=2 sbatch slurm/celeba/finetune.sbatch      # timing pilot: 2 models per GPU
#   RESUBMIT=3 EXCLUDE=gnode066,gnode069 sbatch --exclude=gnode066,gnode069 slurm/celeba/finetune.sbatch
#SBATCH --job-name=sp-celeba-ft
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH -p u22
#SBATCH --gres=gpu:4
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=38
#SBATCH --mem-per-cpu=3000
#SBATCH --time=2-00:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
gpu_diagnostics > >(tee -a "$RUNLOG") 2>&1 || true   # whole-job view; the per-GPU tests decide
find_working_gpus > >(tee -a "$RUNLOG") 2>&1          # sets GOOD (runs in this shell)
if [ "${#GOOD[@]}" -eq 0 ]; then
    echo "no usable GPU on $(hostname): exit 3" | tee -a "$RUNLOG"
    resubmit_excluding_this_node slurm/celeba/finetune.sbatch
    exit 3
fi
stage_images
NS=${#GOOD[@]}
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} / NS - 1 ))
export OMP_NUM_THREADS=2
finetune() {
    local pids=() i status=0
    for i in "${!GOOD[@]}"; do
        local args=(--part finetune --shard "$i" --nshards "$NS" --workers "$WORKERS" "${IMG_ARGS[@]}")
        [ -n "${MAX_EPOCHS:-}" ] && args+=(--max-epochs "$MAX_EPOCHS")
        [ -n "${LIMIT:-}" ] && args+=(--limit "$LIMIT")
        [ -n "${KEEP_WEIGHTS:-}" ] && args+=(--keep-weights "$KEEP_WEIGHTS")
        CUDA_VISIBLE_DEVICES="${GOOD[$i]}" "$PY" scripts/celeba/train_zoo.py "${CFG_ARGS[@]}" "${args[@]}" \
            > "logs/slurm/celeba-ft-$JOB_ID-shard$i.txt" 2>&1 &
        pids+=($!)
        echo "== shard $i/$NS on GPU ${GOOD[$i]} (pid ${pids[-1]}, log logs/slurm/celeba-ft-$JOB_ID-shard$i.txt)"
    done
    for i in "${!pids[@]}"; do
        if wait "${pids[$i]}"; then echo "== shard $i ok"; else echo "== shard $i FAILED"; status=1; fi
        tail -3 "logs/slurm/celeba-ft-$JOB_ID-shard$i.txt"
    done
    [ -n "${LIMIT:-}" ] && return $status   # timing pilot: the zoo is incomplete on purpose
    "$PY" scripts/celeba/summarise_zoo.py "${CFG_ARGS[@]}" --part finetune --check || status=1
    return $status
}
run_logged "CelebA: fine-tuned zoo ($NS GPUs)" "CelebA fine-tuned zoo" "results/celeba/finetune/summary.md" finetune
