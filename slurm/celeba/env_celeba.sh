# Sourced by slurm/celeba/*.sbatch after slurm/env.sh.
# - HF_HOME: open_clip (CLIP ViT-B/32) weights, downloaded once by setup_celeba.sh. Compute nodes are
#   switched to offline mode once the cache exists, so a job never tries to reach the hub.
# - stage_images: copies img_align_celeba.zip (1.4 GB) to node-local scratch and sets IMG_ARGS, so the
#   200k JPEG reads hit local disk, not the home NFS. Without a zip, IMG_ARGS is empty and the
#   scripts read data_dir directly.
export HF_HOME="$PROJECT/artifacts/hf"
if [ -d "$HF_HOME/hub" ]; then export HF_HUB_OFFLINE=1; fi
export CELEBA_CONFIG="${CELEBA_CONFIG:-configs/celeba.yaml}"
CELEBA_DATA="${CELEBA_DATA:-artifacts/celeba}"
CFG_ARGS=(--config "$CELEBA_CONFIG")

stage_images() {
    IMG_ARGS=()
    local zip="$CELEBA_DATA/img_align_celeba.zip"
    if [ ! -f "$zip" ]; then
        echo "== images: no $zip, reading $CELEBA_DATA directly"
        return 0
    fi
    if [ -n "${SCRATCH_ROOT:-}" ]; then
        local dst="$SCRATCH_ROOT/celeba/img_align_celeba.zip"
        mkdir -p "$(dirname "$dst")"
        if [ ! -f "$dst" ] || [ "$(stat -c %s "$dst")" != "$(stat -c %s "$zip")" ]; then
            echo "== images: copying $zip -> $dst"
            cp "$zip" "$dst.tmp" && mv "$dst.tmp" "$dst"
        fi
        IMG_ARGS=(--image-source "$dst")
    else
        IMG_ARGS=(--image-source "$zip")
    fi
    echo "== images: ${IMG_ARGS[*]}"
}

# run_logged <log.md title> <progress.md "what"> <where results are> <command...>
# Runs the command (or a bash function) with output to the job log and $RUNLOG, appends the log.md
# section and the progress.md row, and returns the command's status.
run_logged() {
    local title=$1 what=$2 where=$3
    shift 3
    log_start "$title" "$*"
    set +e
    {
        echo "== $(date) on $(hostname)"
        "$@"
    } 2>&1 | tee -a "$RUNLOG"
    local status=${PIPESTATUS[0]}
    set -e
    log_end "$status"
    progress_row "$what" "$([ "$status" -eq 0 ] && echo done || echo "exit $status")" "-" "$where"
    return "$status"
}
