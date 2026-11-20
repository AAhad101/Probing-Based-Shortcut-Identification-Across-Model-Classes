#!/bin/bash
# Open-world shortcut identification (post-hoc, MNIST dev seeds 0-3; whole node, 4 GPUs):
#   1. cue synthesis by trigger inversion (scripts/invert_cues.py) for every CONFIG = family:mode:source,
#      each sharded over the working GPUs, then merged (results/openworld/inversion/<family>_<mode>_<source>/)
#   2. per-class readouts from fixed probes (scripts/openworld_readout.py matrix head; CPU; needs the
#      detector descriptor caches in artifacts/detector/)
#   sbatch --exclude=gnode066,gnode069,gnode076 slurm/openworld.sbatch
#   CONFIGS="colour:stamp:generator" SEEDS="0" sbatch slurm/openworld.sbatch     # quick look
#SBATCH --job-name=sp-openworld
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH --ntasks=1
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH -p u22
#SBATCH --gres=gpu:4
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=34
#SBATCH --mem-per-cpu=3000
#SBATCH --time=1-00:00:00

source slurm/env.sh
gpu_diagnostics > >(tee -a "$RUNLOG") 2>&1 || true
find_working_gpus > >(tee -a "$RUNLOG") 2>&1          # sets GOOD
if [ "${#GOOD[@]}" -eq 0 ]; then
    echo "no usable GPU on $(hostname): exit 3" | tee -a "$RUNLOG"
    resubmit_excluding_this_node slurm/openworld.sbatch
    exit 3
fi
NS=${#GOOD[@]}
export OMP_NUM_THREADS=4
CONFIGS="${CONFIGS:-colour:stamp:generator lsb:stamp:generator colour:free:generator lsb:free:generator colour:stamp:direct lsb:stamp:direct colour:free:direct lsb:free:direct}"
SEEDS="${SEEDS:-0 1 2 3}"
openworld() {
    local status=0 cfg family mode source i
    for cfg in $CONFIGS; do
        IFS=: read -r family mode source <<< "$cfg"
        local pids=()
        for i in "${!GOOD[@]}"; do
            CUDA_VISIBLE_DEVICES="${GOOD[$i]}" "$PY" scripts/invert_cues.py --family "$family" --mode "$mode" \
                --source "$source" --seeds $SEEDS --device cuda --shard "$i" --nshards "$NS" \
                > "logs/slurm/openworld-$JOB_ID-$family-$mode-$source-shard$i.txt" 2>&1 &
            pids+=($!)
        done
        for i in "${!pids[@]}"; do
            if wait "${pids[$i]}"; then :; else echo "== $cfg shard $i FAILED"; status=1; fi
            tail -2 "logs/slurm/openworld-$JOB_ID-$family-$mode-$source-shard$i.txt"
        done
        "$PY" scripts/invert_cues.py --family "$family" --mode "$mode" --source "$source" --seeds $SEEDS --summarise \
            || status=1
    done
    "$PY" scripts/openworld_readout.py matrix head --jobs "${SLURM_CPUS_PER_TASK:-8}" || status=1
    return $status
}
run_logged "Open-world: cue synthesis ($CONFIGS) + per-class readouts" "Open-world (inversion + readout)" \
    "results/openworld/*/summary.md" openworld
