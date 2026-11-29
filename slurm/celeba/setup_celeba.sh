#!/bin/bash
# One-time CelebA setup on the Ada LOGIN node (needs internet), after slurm/setup_ada.sh:
#
#     bash slurm/celeba/setup_celeba.sh
#
# 1. installs open_clip_torch + timm into .venv (torch/torchvision kept at the Ada pins)
# 2. downloads the ResNet-50 / ViT-B/16 (torchvision, -> artifacts/torch) and CLIP ViT-B/32
#    (open_clip, -> artifacts/hf) weights by building each backbone once
# 3. checks the CelebA files in artifacts/celeba and, if they are complete, prints the dataset
#    statistics and the feasibility of every (mapping, rho) cell (prepare.py --stats-only)
#
# CelebA itself must be downloaded by hand (licence: non-commercial research). Either
#   official (Google Drive, mmlab.ie.cuhk.edu.hk/projects/CelebA.html): Img/img_align_celeba.zip,
#     Anno/list_attr_celeba.txt, Eval/list_eval_partition.txt
#   Kaggle (jessicali9530/celeba-dataset): img_align_celeba/ folder, list_attr_celeba.csv,
#     list_eval_partition.csv
# into artifacts/celeba/. A Kaggle folder is packed into an uncompressed img_align_celeba.zip here
# (jobs copy that one file to node-local scratch instead of reading 200k files from NFS).
set -euo pipefail
cd "$(dirname "$0")/../.."
PROJECT=$(pwd)
PY="$PROJECT/.venv/bin/python"
[ -x "$PY" ] || { echo "run 'bash slurm/setup_ada.sh' first" >&2; exit 1; }
export PATH="$HOME/.local/bin:$PATH"
export TORCH_HOME="$PROJECT/artifacts/torch" HF_HOME="$PROJECT/artifacts/hf"
DATA=artifacts/celeba
mkdir -p "$DATA" "$TORCH_HOME" "$HF_HOME" logs/slurm

echo "== packages"
uv pip install --python "$PY" --only-binary :all: -r slurm/celeba/requirements-celeba.txt \
    --constraint <(printf 'torch==2.5.1\ntorchvision==0.20.1\n')
"$PY" -c "import torch, torchvision, open_clip; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| open_clip', open_clip.__version__)"

echo "== backbone weights"
"$PY" - <<'PYEOF'
from shortcut_probe.celeba.backbones import build_backbone
for name in ("resnet50", "vit_b16", "clip_b32"):
    b = build_backbone(name)
    print(f"  {name}: {b.dim}-d, {sum(p.numel() for p in b.trunk.parameters()) / 1e6:.1f} M params")
PYEOF

echo "== CelebA files in $DATA"
ok=1
for f in list_attr_celeba list_eval_partition; do
    if [ -f "$DATA/$f.txt" ] || [ -f "$DATA/$f.csv" ]; then echo "  ok   $f"; else echo "  MISSING $f.{txt,csv}"; ok=0; fi
done
if [ ! -f "$DATA/img_align_celeba.zip" ] && [ -d "$DATA/img_align_celeba" ]; then
    echo "  packing $DATA/img_align_celeba/ into $DATA/img_align_celeba.zip (stored, no compression)"
    "$PY" - "$DATA" <<'PYEOF'
import sys, zipfile
from pathlib import Path
data = Path(sys.argv[1]); src = data / "img_align_celeba"
if (src / "img_align_celeba").is_dir():
    src = src / "img_align_celeba"
files = sorted(src.glob("*.jpg"))
tmp = data / "img_align_celeba.zip.tmp"
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
    for i, f in enumerate(files):
        z.write(f, f"img_align_celeba/{f.name}")
        if i % 20000 == 0:
            print(f"    {i}/{len(files)}", flush=True)
tmp.rename(data / "img_align_celeba.zip")
print(f"    {len(files)} images packed")
PYEOF
fi
if [ -f "$DATA/img_align_celeba.zip" ]; then
    echo "  ok   img_align_celeba.zip ($(du -h "$DATA/img_align_celeba.zip" | cut -f1))"
else
    echo "  MISSING img_align_celeba.zip (or an img_align_celeba/ folder)"; ok=0
fi
if [ "$ok" = 0 ]; then
    echo "!! download CelebA into $DATA (see the top of this script), then run this script again"
    exit 1
fi

echo "== dataset statistics + feasibility (results/celeba/data/)"
"$PY" scripts/celeba/prepare.py --stats-only || echo "!! some (mapping, rho) cells are infeasible -- see results/celeba/data/stats.md"
echo "== unit tests (CPU)"
SHORTCUT_DEVICE=cpu "$PY" -m pytest -q tests/test_celeba.py || echo "!! some tests failed -- see above"
echo "setup done. Next: bash slurm/celeba/submit_all.sh   (or: sbatch slurm/celeba/all.sbatch)"
