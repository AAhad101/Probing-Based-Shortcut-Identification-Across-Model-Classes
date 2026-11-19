#!/bin/bash
# Entry point of the Cloud Run job `cifar` (see cloud/CIFAR.md): the CIFAR-10 zoo and meta-classifier,
# all five targets (cnn, mlp, resnet_linear on the GPU; lr, svm on CPU workers). Same image as the learned-probe job; the job runs
# `bash cloud/run_cifar.sh`. SP_DATASET=cifar makes every script use configs/data_cifar.yaml.
# Data in the bucket (mounted at $GCS): artifacts/cifar/cifar.npz, artifacts/torch (ResNet weights).
#
#   STAGE=check        GPU + bucket check, data checks + previews -> results/cifar/check/
#   STAGE=pilot        pilot stage 1 (cue-only) + stage 2 (rho sweep, $PILOT_RHOS) -> artifacts/cifar_pilot,
#                      summaries -> results/cifar/pilot_stage{1,2}/      (1 task)
#   STAGE=zoo          zoo seeds $SEEDS x $RHOS (required; include 1.0 for the extra level), split over the
#                      execution's tasks (task i runs every n-th model) -> artifacts/cifar_zoo   (n tasks)
#   STAGE=zoo_summary  per-model table + plots of the zoo -> results/cifar/zoo/        (1 task, CPU only)
#   STAGE=descriptors  probe every zoo model (all probe types, k=$K) -> artifacts/cifar_detector   (1 task)
#   STAGE=dev          optional dev-seed CV experiment ($PROBE_GROUPS: tiers / types / cumulative), test seeds
#                      dropped -> results/cifar/detector/$PROBE_GROUPS/                    (1 task)
#   STAGE=tune         final protocol step 1: tune each head on dev seeds, tier0/logp -> results/cifar/final/
#   STAGE=test         final protocol step 2: score the locked test seeds 16-19 ONCE (FORCE=1 to redo)
#   STAGE=learn        learned probes: task i = line i of $LEARN_RUNS (configs/learned_runs/cifar.txt); train on
#                      dev seeds 0-7, stopping epoch on 16-19, then score on 16-19 -> results/cifar/learned/<run>/
#   STAGE=learn_test   score every learned run once on the CIFAR test zoo, seeds 20-23 ($ZOO_TEST2) -> <run>/eval_s20-23
#   STAGE=explain      post-hoc Grad-CAM-style analyses on dev seeds 0-7 ($PARTS: attribution saliency cue_matrix)
#                      -> results/cifar/explain/{attribution,cue_matrix}, results/cifar/learned/<run>/saliency_mtl
#   The test zoo: STAGE=zoo SEEDS="20 21 22 23" ZOO_OUT=$GCS/artifacts/cifar_zoo_test2 (kept out of cifar_zoo,
#   which detect.py / final_eval.py read).
# Other env: JOBS (models per GPU at once, 4), CPU_WORKERS (6), KINDS (all five), K (64), GCS (/mnt/gcs), SEEDS (0-7 16-19).
set -euo pipefail
GCS="${GCS:-/mnt/gcs}"
STAGE="${STAGE:?set STAGE (check, pilot, zoo, zoo_summary, descriptors, dev, tune, test)}"
I="${CLOUD_RUN_TASK_INDEX:-0}"
N="${CLOUD_RUN_TASK_COUNT:-1}"
JOBS="${JOBS:-4}"
K="${K:-64}"
read -r -a KINDS <<< "${KINDS:-cnn mlp resnet_linear lr svm}"   # lr / svm added 2026-11-16 (classical, CPU)
CPU_WORKERS="${CPU_WORKERS:-6}"    # lr / svm at once per task, 1 thread each (16 ran out of 80 GiB: 21 OOM kills)
read -r -a SEEDS <<< "${SEEDS:-0 1 2 3 4 5 6 7 16 17 18 19}"   # dev 0-7, locked test 16-19 (zoo.TEST_SEEDS)
CPUS="$(nproc)"

export SP_DATASET=cifar
export SP_RUNS_FILE="runs-task${I}.jsonl"       # one log per task: tasks share the bucket folder
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
ln -sfn "$GCS/artifacts" /app/artifacts          # artifacts/cifar, artifacts/torch from the bucket
export TORCH_HOME=/app/artifacts/torch
ZOO="$GCS/artifacts/cifar_zoo"
ZOO_OUT="${ZOO_OUT:-$ZOO}"                       # where STAGE=zoo writes (the seed 20-23 test zoo goes elsewhere)
ZOO_TEST2="$GCS/artifacts/cifar_zoo_test2"
GRID=(0.6 0.8 0.9 0.95 0.98)                     # CIFAR main rho grid (user decision 2026-11-16); 1.0 excluded
DEV=(0 1 2 3 4 5 6 7); VAL=(16 17 18 19); TEST2=(20 21 22 23)
LEARN_RUNS="${LEARN_RUNS:-configs/learned_runs/cifar.txt}"
CACHE="$GCS/artifacts/cifar_detector"
RES="$GCS/results/cifar"
FEATURES=/tmp/cifar_features                     # per-task ResNet feature cache (FeatureStore is per process tree)
mkdir -p "$RES"

[ -f "$GCS/artifacts/cifar/cifar.npz" ] || { echo "missing $GCS/artifacts/cifar/cifar.npz (upload it, cloud/CIFAR.md step 2)" >&2; exit 2; }
echo "== cifar job: STAGE=$STAGE task $I/$N, $CPUS CPUs ($(date))"

need_gpu() {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || true
    python -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); \
sys.exit(0 if torch.cuda.is_available() else 3)"
}

case "$STAGE" in
check)
    python slurm/gpu_check.py || true
    if touch "$GCS/.write_test" 2>/dev/null; then rm -f "$GCS/.write_test"; echo "bucket writable: yes"; \
        else echo "bucket writable: NO"; exit 2; fi
    mkdir -p "$RES/check"
    python scripts/check_data.py --out "$RES/check" 2>&1 | tee "$RES/check/check_data.log"
    ;;
pilot)
    need_gpu
    read -r -a PR <<< "${PILOT_RHOS:-0.2 0.4 0.6 0.8 0.9 0.95 0.98 0.99 0.995 0.998 1.0}"
    for st in 1 2; do
        args=(--stage "$st" --kinds "${KINDS[@]}" --out "$GCS/artifacts/cifar_pilot" --features "$FEATURES"
              --gpus 0 --jobs-per-gpu "$JOBS" --cpu-workers 1)
        [ "$st" = 2 ] && args+=(--rhos "${PR[@]}")
        python scripts/pilot.py "${args[@]}" 2>&1 | tee "$RES/pilot_stage${st}.log"
        python scripts/summarise_pilot.py --stage "$st" --runs "$GCS/artifacts/cifar_pilot/stage$st" \
            --out "$RES/pilot_stage$st"
    done
    ;;
zoo)
    need_gpu
    read -r -a R <<< "${RHOS:?set RHOS (the CIFAR rho grid chosen from the pilot, plus 1.0)}"
    python scripts/zoo.py --seeds "${SEEDS[@]}" --kinds "${KINDS[@]}" --rhos "${R[@]}" --out "$ZOO_OUT" \
        --features "$FEATURES" --gpus 0 --jobs-per-gpu "$JOBS" --cpu-workers "$CPU_WORKERS" --threads 1 \
        --shard "$I/$N" \
        2>&1 | tee "$RES/zoo-$(basename "$ZOO_OUT")-task$I.log"
    ;;
zoo_summary)
    python scripts/summarise_pilot.py --stage 2 --runs "$ZOO" --out "$RES/zoo" --title "CIFAR-10 zoo"
    ;;
descriptors)
    need_gpu
    python scripts/detect.py --runs "$ZOO" --cache "$CACHE" --k "$K" --descriptors-only 2>&1 \
        | tee "$RES/descriptors.log"
    ;;
dev)
    G="${PROBE_GROUPS:-tiers}"
    OMP_NUM_THREADS=1 python scripts/detect.py --runs "$ZOO" --cache "$CACHE" --groups "$G" \
        --out "$RES/detector/$G" --k "$K" --no-probe --jobs "$CPUS" 2>&1 | tee "$RES/dev_$G.log"
    ;;
tune)
    OMP_NUM_THREADS=1 python scripts/final_eval.py --tune-only --groups tiers --tune-group tier0 \
        --tune-variant logp --cache "$CACHE" --out "$RES/final" --k "$K" --jobs "$CPUS" 2>&1 | tee "$RES/tune.log"
    ;;
test)
    extra=(); [ "${FORCE:-0}" = 1 ] && extra+=(--force)
    OMP_NUM_THREADS=1 python scripts/final_eval.py --score-test --hparams "$RES/final/chosen_hparams.json" \
        --groups tiers --tune-group tier0 --tune-variant logp --cache "$CACHE" --out "$RES/final" --k "$K" \
        --jobs "$CPUS" "${extra[@]}" 2>&1 | tee "$RES/test.log"
    ;;
learn|learn_test)
    # line I of the run list (comments and blank lines dropped): "family variant k tag [extra args]"
    mapfile -t LINES < <(sed 's/#.*//' "$LEARN_RUNS" | grep -v '^[[:space:]]*$')
    [ "$I" -lt "${#LINES[@]}" ] || { echo "task $I: no run (list has ${#LINES[@]})"; exit 0; }
    read -r family variant k tag extra <<< "${LINES[$I]}"
    name="${family}_${variant}_k${k}"; [ "$tag" != "-" ] && name="${name}_${tag}"
    out="$RES/learned/$name"
    echo "== task $I: $name ${extra:+(extra: $extra)} -> $out"
    mkdir -p "$out"
    if [ "$STAGE" = learn ]; then
        need_gpu
        if [ -f "$out/eval_s16-19/results.csv" ] && [ "${FORCE:-0}" != 1 ]; then echo "done already: $out"; exit 0; fi
        # shellcheck disable=SC2086
        python scripts/learn_probes.py --family "$family" --variant "$variant" --k "$k" --zoo "$ZOO" \
            --train-seeds "${DEV[@]}" --val-seeds "${VAL[@]}" --rhos "${GRID[@]}" --out "$out" $extra 2>&1 | tee "$out.learn.log"
        python scripts/eval_learned.py --run "$out" --zoo "$ZOO" --train-seeds "${DEV[@]}" --eval-seeds "${VAL[@]}" \
            --rhos "${GRID[@]}" --hparams "$RES/final/chosen_hparams.json" --force 2>&1 | tee "$out.eval_s16-19.log"
    else
        n=$(ls "$ZOO_TEST2"/*/metrics.json 2>/dev/null | wc -l)
        [ "$n" -eq 960 ] || { echo "test zoo has $n / 960 models: train it first" >&2; exit 2; }
        [ -f "$out/probes.npy" ] || { echo "no learned probes in $out" >&2; exit 2; }
        if [ -f "$out/eval_s20-23/results.csv" ]; then echo "already scored on 20-23 (never redone): $out"; exit 0; fi
        python scripts/eval_learned.py --run "$out" --zoo "$ZOO" --eval-zoo "$ZOO_TEST2" --train-seeds "${DEV[@]}" \
            --eval-seeds "${TEST2[@]}" --rhos "${GRID[@]}" --hparams "$RES/final/chosen_hparams.json" \
            2>&1 | tee "$out.eval_s20-23.log"
    fi
    ;;
explain)
    read -r -a PARTS <<< "${PARTS:-attribution saliency cue_matrix}"
    for part in "${PARTS[@]}"; do
        case "$part" in
        attribution)
            OMP_NUM_THREADS=1 python scripts/explain_attribution.py --cache "$CACHE" --hparams "$RES/final/chosen_hparams.json" \
                --probe-groups tier0 tier1 tier2 --k "$K" --jobs "$CPUS" --out "$RES/explain/attribution" \
                2>&1 | tee "$RES/explain_attribution.log" ;;
        saliency)
            need_gpu
            for r in colour_generator_k64 lsb_generator_k64; do
                python scripts/explain_saliency.py --run "$RES/learned/$r" --zoo "$ZOO" --train-seeds "${DEV[@]}" \
                    --rhos "${GRID[@]}" --hparams "$RES/final/chosen_hparams.json" 2>&1 | tee "$RES/explain_saliency_$r.log"
            done ;;
        cue_matrix)
            python scripts/explain_cue_matrix.py --zoo "$ZOO" --seeds "${DEV[@]}" --rhos "${GRID[@]}" 1.0 \
                --out "$RES/explain/cue_matrix" 2>&1 | tee "$RES/explain_cue_matrix.log" ;;
        *) echo "unknown part $part" >&2; exit 2 ;;
        esac
    done
    ;;
*)
    echo "unknown STAGE=$STAGE" >&2; exit 2 ;;
esac
echo "== STAGE=$STAGE task $I done ($(date))"
