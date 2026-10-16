#!/bin/bash
# Quick check that everything works on a GPU node before the real pilot (~20-40 min).
#   1. GPU / CUDA sanity check
#   2. unit tests on the GPU node
#   3. a tiny *parallel* pilot run: LSB, LR + CNN variants, one seed (4 models, full data)
# Submit from the project root:   sbatch slurm/test.sbatch
#SBATCH --job-name=sp-test
#SBATCH -A research
#SBATCH --qos=medium
#SBATCH -p short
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
    echo "== GPU check"
    nvidia-smi
    "$PY" - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i}", torch.cuda.get_device_name(i), "capability", torch.cuda.get_device_capability(i))
x = torch.randn(1024, 1024, device="cuda")
print("matmul ok:", float((x @ x).sum()) == float((x @ x).sum()))
EOF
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
