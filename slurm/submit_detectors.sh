#!/bin/bash
# Queue the descriptor job, then the three detector experiments (types, tiers, cumulative)
# to start once it has finished successfully. Run from the project root on the login node:
#   bash slurm/submit_detectors.sh                 # extra args go to the descriptor job, e.g.
#   bash slurm/submit_detectors.sh -C 2080ti
#   K=128 bash slurm/submit_detectors.sh -C 2080ti # more probes per type (all jobs)
set -euo pipefail
DESC=$(sbatch --parsable "$@" slurm/descriptors.sbatch)
echo "descriptors: job $DESC"
for G in types tiers cumulative; do
    JOB=$(sbatch --parsable --dependency=afterok:"$DESC" slurm/detect_$G.sbatch)
    echo "detect_$G: job $JOB (after $DESC)"
done
