#!/bin/bash
# Re-summarise a pilot stage without training (CPU only), e.g. after a partial run.
# Submit from the project root:   sbatch --export=ALL,STAGE=2 slurm/summarise.sbatch
# (Cheap enough to run on the login node too: .venv/bin/python scripts/summarise_pilot.py --stage 2)
#SBATCH --job-name=sp-summary
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22-cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=3000
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out

source slurm/env.sh
STAGE="${STAGE:-2}"
log_start "Summary of pilot stage $STAGE" "scripts/summarise_pilot.py --stage $STAGE"
set +e
"$PY" scripts/summarise_pilot.py --stage "$STAGE" 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e
log_end "$STATUS"
progress_row "Summary of pilot stage $STAGE" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs "artifacts/pilot/stage$STAGE")" "results/pilot_stage$STAGE/summary.md"
