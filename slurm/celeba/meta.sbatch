#!/bin/bash
# CelebA meta-classifiers (CPU on u22, no GPU, several hours): gather probe descriptors from the head zoo + the
# fine-tuned zoo, tune the 4 detector heads (lr, mlp, rf, mtl) by leave-one-seed-out CV on DEV seeds
# (tier0 + logp), then score the LOCKED test seeds 16-19 ONCE for tiers 0/1/2 x logp/centred/entropy.
# Output: results/celeba/meta/{chosen_hparams.json, test/summary.md, test/results.csv, ...}.
# The score step refuses to run twice (FORCE=1 overrides: only if you mean to re-spend the test set).
#   sbatch slurm/celeba/meta.sbatch
#   SCORE_TEST=0 DEV=1 sbatch slurm/celeba/meta.sbatch     # dev seeds only: CV table + tuning, test untouched
#SBATCH --job-name=sp-celeba-meta
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
# CPU only, but on u22 (no --gres): account research cannot use u22-cpu
#SBATCH -p u22
#SBATCH --cpus-per-task=38
#SBATCH --mem-per-cpu=2500
#SBATCH --time=2-00:00:00

source slurm/env.sh
source slurm/celeba/env_celeba.sh
export OMP_NUM_THREADS=1 SHORTCUT_DEVICE=cpu
J="${SLURM_CPUS_PER_TASK:-8}"
meta() {
    "$PY" scripts/celeba/meta.py "${CFG_ARGS[@]}" --build || return $?
    if [ "${DEV:-0}" = 1 ]; then "$PY" scripts/celeba/meta.py "${CFG_ARGS[@]}" --dev --jobs "$J" || return $?; fi
    "$PY" scripts/celeba/meta.py "${CFG_ARGS[@]}" --tune --jobs "$J" || return $?
    if [ "${SCORE_TEST:-1}" = 1 ]; then
        local args=(--score-test --jobs "$J")
        [ "${FORCE:-0}" = 1 ] && args+=(--force)
        "$PY" scripts/celeba/meta.py "${CFG_ARGS[@]}" "${args[@]}" || return $?
    fi
}
run_logged "CelebA: meta-classifiers (build, tune on dev, score test once)" "CelebA meta-classifiers" \
    "results/celeba/meta/test/summary.md" meta
