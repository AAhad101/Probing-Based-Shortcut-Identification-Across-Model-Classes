#!/bin/bash
# Master launcher for the whole CelebA pipeline: submits every stage as its own job, chained with
# --dependency=afterok, so each starts only when what it needs has succeeded:
#
#   prepare ──> features ──> pilot
#      │            └──────> heads ────┐
#      └──────> finetune ──────────────┴──> meta (build descriptors, tune on dev, score test once)
#
# Run from the project root on the login node (or: sbatch slurm/celeba/all.sbatch, which runs this):
#   bash slurm/celeba/submit_all.sh                                    # everything
#   STAGES="prepare features pilot" bash slurm/celeba/submit_all.sh   # first look at the pilot ...
#   STAGES="heads finetune meta" bash slurm/celeba/submit_all.sh      # ... then the zoo + detectors
#   EXCLUDE=gnode066,gnode069,gnode076 bash slurm/celeba/submit_all.sh # keep GPU jobs off bad nodes
# Only stages listed in STAGES are submitted; dependencies on stages not listed are dropped (they
# are assumed done). Every job resumes (finished models are skipped), so a failed stage can be
# resubmitted alone with its dependents, e.g. STAGES="finetune meta".
# The variables of each stage's sbatch (FORCE, KINDS, MAX_EPOCHS, DEV, SCORE_TEST, ...) pass through.
# A GPU job that lands on a node with broken CUDA exits 3 (its dependents are then never started);
# RESUBMIT=n lets it resubmit itself, but the dependents must then be resubmitted by hand.
set -euo pipefail
cd "$(dirname "$0")/../.."
STAGES="${STAGES:-prepare features pilot heads finetune meta}"
mkdir -p logs/slurm
want() { [[ " $STAGES " == *" $1 "* ]]; }

# submit <stage> <needed stage>... : sbatch with afterok on the needed stages submitted in this call
submit() {
    local stage=$1 dep="" d v id opts=()
    shift
    for d in "$@"; do v="ID_$d"; [ -n "${!v:-}" ] && dep="${dep:+$dep:}${!v}"; done
    [ -n "$dep" ] && opts+=(--dependency="afterok:$dep" --kill-on-invalid-dep=yes)
    case $stage in features|finetune) [ -n "${EXCLUDE:-}" ] && opts+=(--exclude="$EXCLUDE") ;; esac
    id=$(sbatch --parsable ${opts[@]+"${opts[@]}"} "slurm/celeba/$stage.sbatch")
    printf -v "ID_$stage" '%s' "$id"
    printf '  %-9s job %-8s %s\n' "$stage" "$id" "${dep:+(after $dep)}"
}

echo "== CelebA pipeline: $STAGES"
want prepare  && submit prepare
want features && submit features prepare
want pilot    && submit pilot features
want heads    && submit heads features
want finetune && submit finetune prepare
want meta     && submit meta heads finetune
echo "watch: squeue -u \$USER    logs: logs/slurm/sp-celeba-*.out    results: results/celeba/"
