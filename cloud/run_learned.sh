#!/bin/bash
# Entry point of the Cloud Run job (see cloud/README.md). One task = one learned-probe run:
# learn_probes.py, then eval_learned.py (validation seeds 16-19). Task i of the execution picks
# the i-th entry of $CONFIGS ("family:variant", space separated). Everything under artifacts/
# (zoo, MNIST, ResNet weights) and all results are read from / written to the bucket at /mnt/gcs.
#   env: CONFIGS (default: the 4 k = 64 runs), K (64), EPOCHS (50), LIMIT (0), EXTRA (more args
#        for learn_probes.py), GCS (/mnt/gcs)
set -euo pipefail
GCS="${GCS:-/mnt/gcs}"
CONFIGS=(${CONFIGS:-colour:generator colour:direct lsb:generator lsb:direct})
I="${CLOUD_RUN_TASK_INDEX:-0}"
[ "$I" -lt "${#CONFIGS[@]}" ] || { echo "task $I: no config (only ${#CONFIGS[@]})"; exit 0; }
FAMILY="${CONFIGS[$I]%%:*}"
VARIANT="${CONFIGS[$I]##*:}"
K="${K:-64}"
NAME="${FAMILY}_${VARIANT}_k${K}"
[ "${LIMIT:-0}" != 0 ] && NAME="${NAME}_limit${LIMIT}"
OUT="$GCS/results/learned/$NAME"

[ -d "$GCS/artifacts/zoo" ] || { echo "no zoo at $GCS/artifacts/zoo: is the bucket mounted?" >&2; exit 2; }
ln -sfn "$GCS/artifacts" /app/artifacts          # default paths (artifacts/zoo, mnist, torch) now work
export TORCH_HOME=/app/artifacts/torch
mkdir -p "$OUT"

echo "== task $I: $FAMILY / $VARIANT / k=$K -> $OUT ($(date))"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); \
sys.exit(0 if torch.cuda.is_available() else 3)"

# shellcheck disable=SC2086
python scripts/learn_probes.py --family "$FAMILY" --variant "$VARIANT" --k "$K" --epochs "${EPOCHS:-50}" \
    --limit "${LIMIT:-0}" --out "$OUT" ${EXTRA:-} 2>&1 | tee "$OUT/learn.log"
python scripts/eval_learned.py --run "$OUT" --force 2>&1 | tee "$OUT/eval.log"
echo "== task $I done ($(date))"
