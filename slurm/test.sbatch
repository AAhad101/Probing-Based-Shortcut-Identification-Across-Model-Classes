#!/bin/bash
# Quick check that everything works on a GPU node before the real pilot (~20-40 min).
#   1. GPU / CUDA diagnostics (stops here if CUDA is unusable; GPU_ONLY=1 sbatch ... stops here anyway)
#   2. unit tests on the GPU node
#   3. a tiny *parallel* pilot run: LSB, LR + CNN variants, one seed (4 models, full data)
# Submit from the project root:   sbatch slurm/test.sbatch      (GPU check only, ~1 min: GPU_ONLY=1 sbatch slurm/test.sbatch)
#SBATCH --job-name=sp-test
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p u22
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --mem-per-cpu=3000
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --mail-type=END,FAIL

source slurm/env.sh
log_start "Ada test job" "slurm/test.sbatch"

set +e
{
    gpu_diagnostics            # GPU / driver / limits / torch check (slurm/env.sh, slurm/gpu_check.py)
    GPU_STATUS=$?
    if [ "${GPU_ONLY:-0}" = 1 ] || [ "$GPU_STATUS" -ne 0 ]; then
        echo "== stopping after the GPU check (GPU_ONLY=${GPU_ONLY:-0}, status $GPU_STATUS)"
        exit "$GPU_STATUS"
    fi
    echo "== unit tests"
    "$PY" -m pytest -q
    echo "== tiny parallel pilot run"
    "$PY" scripts/pilot.py --stage 1 --families lsb --kinds lr cnn --seeds 100 \
        --gpus 0 --jobs-per-gpu 2 --cpu-workers 2 --features "$FEATURES" --out artifacts/pilot_test
} 2>&1 | tee "$RUNLOG"
STATUS=${PIPESTATUS[0]}
set -e

log_end "$STATUS"
progress_row "Ada test job" "$([ "$STATUS" -eq 0 ] && echo done || echo "exit $STATUS")" \
    "$(count_runs artifacts/pilot_test/stage1)" "log.md (job $JOB_ID)"
