#!/bin/bash
# One-time environment setup on the Ada LOGIN node (it has internet; compute nodes
# may not). Run from the project root:
#
#     bash slurm/setup_ada.sh
#
# Creates .venv with Python 3.12, torch 2.5.1 (CUDA 11.8) and the pinned packages in
# slurm/requirements-ada.txt, installs this project in editable mode, downloads MNIST
# and the ResNet-18 weights into artifacts/, and runs the unit tests on CPU.
#
# On Ada never use `uv run` / `uv sync`: they would replace this environment with the
# Mac lock file (torch 2.14, needs a recent NVIDIA driver). Use .venv/bin/python.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT=$(pwd)

echo "== system"
echo "glibc: $(getconf GNU_LIBC_VERSION 2>/dev/null || echo unknown)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo "(no GPU on this node)"

echo "== uv"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "== python 3.12 venv"
uv python install 3.12
uv venv --python 3.12 --allow-existing .venv
PY="$PROJECT/.venv/bin/python"

echo "== torch (CUDA 11.8 build)"
uv pip install --python "$PY" --index-url https://download.pytorch.org/whl/cu118 \
    torch==2.5.1 torchvision==0.20.1

echo "== other packages"
uv pip install --python "$PY" --only-binary :all: -r slurm/requirements-ada.txt
uv pip install --python "$PY" --no-deps -e .

echo "== versions"
"$PY" - <<'EOF'
import numpy, scipy, sklearn, skimage, torch, torchvision
print(f"python ok | numpy {numpy.__version__} | scipy {scipy.__version__} | sklearn {sklearn.__version__} | "
      f"skimage {skimage.__version__} | torch {torch.__version__} (CUDA {torch.version.cuda}) | "
      f"torchvision {torchvision.__version__}")
EOF

echo "== data and weights"
mkdir -p logs/slurm artifacts/torch
"$PY" -c "from shortcut_probe.data import DatasetBuilder; b = DatasetBuilder(); print('MNIST train', len(b.base['train'].labels))"
WEIGHTS=artifacts/torch/hub/checkpoints/resnet18-f37072fd.pth
if [ ! -f "$WEIGHTS" ]; then
    mkdir -p "$(dirname "$WEIGHTS")"
    curl -fsSL -o "$WEIGHTS" https://download.pytorch.org/models/resnet18-f37072fd.pth
fi
echo "resnet18 weights sha256: $(sha256sum "$WEIGHTS" | cut -c1-8) (expected f37072fd)"

echo "== unit tests (CPU)"
SHORTCUT_DEVICE=cpu "$PY" -m pytest -q || echo "!! some tests failed -- see above"

{
    echo
    echo "## $(date '+%Y-%m-%d %H:%M') — Ada environment setup ($(hostname))"
    echo
    echo "- $("$PY" -c 'import torch, numpy; print(f"torch {torch.__version__}, numpy {numpy.__version__}")')"
    echo "- glibc: $(getconf GNU_LIBC_VERSION 2>/dev/null || echo unknown)"
} >> log.md
echo "setup done. Next: sbatch slurm/test.sbatch"
