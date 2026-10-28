#!/bin/bash
# Queue the descriptor job, then the three detector experiments one after another
# (types -> tiers -> cumulative). Each detector job uses all 40 CPUs of the per-user limit.
# Every detector job needs the descriptor job to have succeeded; a failed detector job
# does not block the next one. All jobs ask for 2080 Ti nodes. From the project root:
#   bash slurm/submit_detectors.sh
#   K=128 bash slurm/submit_detectors.sh     # more probes per type (all jobs)
set -euo pipefail
DESC=$(sbatch --parsable slurm/descriptors.sbatch)
echo "descriptors: job $DESC"
DEP="afterok:$DESC"
for G in types tiers cumulative; do
    JOB=$(sbatch --parsable --dependency="$DEP" slurm/detect_$G.sbatch)
    echo "detect_$G: job $JOB (after $DEP)"
    DEP="afterok:$DESC,afterany:$JOB"
done
