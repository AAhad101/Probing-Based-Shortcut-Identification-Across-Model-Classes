# CIFAR-10 zoo + meta-classifier on Cloud Run (RTX PRO 6000): every command

The CIFAR-10 version of the project, all five targets (`cnn`, `mlp`, `resnet_linear`, plus classical `lr`,
`svm` added 2026-11-16 at the user's request), run as a
second Cloud Run job (`cifar`) from the same container as the learned-probe job. Run the commands
from the project root on the Mac. Variables and one-time setup are as in `cloud/README.md` §0–1.

**What is different from MNIST** (code: `data/base.py`, `configs/data_cifar.yaml`)
- `SP_DATASET=cifar` switches every script to `configs/data_cifar.yaml`. The entry point
  `cloud/run_cifar.sh` sets it, so the job never touches MNIST outputs.
- Images: CIFAR-10 is converted to grayscale (ITU-R 601) and centre-cropped from 32×32 to 28×28.
  So the colour cue is the same tint as on MNIST, the LSB cue survives (a crop mixes no pixels),
  and every model and probe sees `uint8 [N, 28, 28, 3]` as before.
- Classes: airplane+automobile, bird+cat, deer+dog, frog+horse, ship+truck. The cues, palette,
  LSB patterns and the 4 mappings are shared with MNIST.
- Validation: 500 per CIFAR class (5,000 images).
- Zoo seeds: **dev 0–7, locked test 16–19** (the same numbers as MNIST's `TEST_SEEDS`, so the
  existing detector code drops and scores them correctly). That gives 12 seeds × 5 kinds ×
  2 families × 4 mappings × 6 ρ = **2,880 models** (1,728 neural + 1,152 classical).
- The probe types named `mnist` / `mnist_noisy` draw CIFAR validation images under
  `SP_DATASET=cifar`. The names are kept so the `rng_id`s stay fixed.
- Hyperparameters: same samplers as MNIST, except cnn / mlp `max_epochs` 15 → 30 on CIFAR
  (`zoo/run.py:DATASET_OVERRIDES`, user decision 2026-11-16 after the pilot: LSB models hit the cap).
  The cap is recorded in each model's `metrics.json` hparams. The pilot itself ran with 15.
- **ρ grid (user decision 2026-11-16, from the pilot): {0.6, 0.8, 0.9, 0.95, 0.98} + 1.0.**

Folders in the bucket: `artifacts/cifar/cifar.npz` (data), `artifacts/cifar_pilot`,
`artifacts/cifar_zoo`, `artifacts/cifar_detector` (descriptor cache), and all summaries under
`results/cifar/`.

---

## 0. Variables

```bash
cd ~/Documents/IIIT/Fifth_Sem/SMAI/Project
PROJECT_ID=project-efb56504-ea42-40f9-a55
REGION=asia-south2
BUCKET=smai-probes-idk
```

## 1. Data on the Mac (once)

```bash
SP_DATASET=cifar .venv/bin/python -c "from shortcut_probe.data import DatasetBuilder; print(len(DatasetBuilder().base['train'].labels))"
# -> downloads artifacts/cifar/cifar-10-python.tar.gz (163 MB) if missing, writes artifacts/cifar/cifar.npz, prints 45000
SP_DATASET=cifar .venv/bin/python scripts/check_data.py --out artifacts/previews_cifar   # checks + preview images
```

## 2. Upload to the bucket

```bash
gcloud storage cp artifacts/cifar/cifar.npz gs://$BUCKET/artifacts/cifar/cifar.npz
gcloud storage ls gs://$BUCKET/artifacts/torch/hub/checkpoints/   # ResNet-18 weights, uploaded for the learned-probe job
```

## 3. Build and create the job

```bash
gcloud beta run jobs deploy cifar --source . --region $REGION \
  --command bash --args cloud/run_cifar.sh \
  --gpu 1 --gpu-type nvidia-rtx-pro-6000 --no-gpu-zonal-redundancy --cpu 20 --memory 80Gi \
  --tasks 1 --parallelism 3 --max-retries 0 --task-timeout 12h \
  --add-volume name=gcs,type=cloud-storage,bucket=$BUCKET --add-volume-mount volume=gcs,mount-path=/mnt/gcs
```

The build takes about 10 min. After any code change, rerun this command; the job only runs what is
in its image.

## 4. Check (~2 min, < $0.20)

```bash
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=check --wait
gcloud storage cat gs://$BUCKET/results/cifar/check/check_data.log | tail -20
```

Expect `GPU CHECK: OK`, `bucket writable: yes` and the data checks passing.

## 5. Pilot: choose the CIFAR ρ grid (~30–60 min, ~$2–4)

Stage 1 (cue-only learnability) runs first, then stage 2 (ρ sweep over
`0.2 0.4 0.6 0.8 0.9 0.95 0.98 0.99 0.995 0.998 1.0`, pilot seeds 100–102), all on one GPU.

```bash
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=pilot
gcloud storage cp -r gs://$BUCKET/results/cifar results/      # summaries + plots back to the Mac
```

Then look at `results/cifar/pilot_stage2/` (reliance vs ρ per kind) and decide the zoo grid: as for
MNIST, 5 values with an even spread of reliance, plus 1.0. **That is a decision to make before
step 6.** To try other ρ values, add `PILOT_RHOS=...`; finished models are skipped.

## 6. The zoo, 1,728 models, split over 3 GPUs (~1.5–2.5 h, ~$10–20)

```bash
gcloud run jobs execute cifar --region $REGION --tasks 3 \
  --update-env-vars "^@^STAGE=zoo@RHOS=0.9 0.95 0.98 0.99 0.995 1.0"     # <- your grid from step 5, with 1.0
```

- Task *i* trains every 3rd model (`--shard i/3`). Each task runs `JOBS=4` models at once on its GPU.
- `^@^` makes `@` the separator between variables, because the ρ list contains spaces.
- Re-running the same command resumes: finished models (`metrics.json`) are skipped. Use this after
  a failed or cancelled execution.
- Logs: `results/cifar/zoo-task<i>.log`, and `artifacts/cifar_zoo/runs-task<i>.jsonl` (one line per model).

Count the finished models and summarise:

```bash
gcloud storage ls "gs://$BUCKET/artifacts/cifar_zoo/*/metrics.json" | wc -l       # expect 1728
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=zoo_summary --wait
gcloud storage cp -r gs://$BUCKET/results/cifar results/
```

## 7. Meta-classifier

Same protocol as the MNIST final evaluation: probe every model, tune each head (lr, mlp, rf, mtl) by
leave-one-seed-out CV on dev seeds 0–7 with tier-0 probes / logp, then score the locked test seeds
16–19 once, for tiers 0/1/2 × logp/centred/entropy.

```bash
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=descriptors --wait   # ~15–30 min
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=tune --wait          # dev seeds only
gcloud storage cat gs://$BUCKET/results/cifar/final/chosen_hparams.json                               # check it first
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=test --wait          # ONCE: test seeds
gcloud storage cp -r gs://$BUCKET/results/cifar results/
```

Optional dev-seed experiments, before `test`, as on MNIST:
`--update-env-vars STAGE=dev,PROBE_GROUPS=tiers` (or `types`, `cumulative`) → `results/cifar/detector/<groups>/`.

`tune`, `test` and `dev` are CPU work (sklearn, 20 vCPU). Running them on a GPU task wastes the
GPU but keeps one job; they take ~0.5–1 h in total.

## 7b. Learned probes (MNIST protocol)

Train on dev seeds 0-7, choose the stopping epoch on 16-19, test once on a separate seed 20-23 zoo.

```bash
gcloud run jobs execute cifar --region $REGION --tasks 3 --update-env-vars \
  "^@^STAGE=zoo@SEEDS=20 21 22 23@ZOO_OUT=/mnt/gcs/artifacts/cifar_zoo_test2@CPU_WORKERS=6@RHOS=0.6 0.8 0.9 0.95 0.98 1.0" --wait
gcloud run jobs execute cifar --region $REGION --tasks 15 --update-env-vars STAGE=learn --wait       # validation 16-19
gcloud run jobs execute cifar --region $REGION --tasks 15 --update-env-vars STAGE=learn_test --wait  # ONCE: seeds 20-23
gcloud storage cp -r gs://$BUCKET/results/cifar/learned results/cifar/
```
Task i runs line i of `configs/learned_runs/cifar.txt`. `learn_test` refuses unless the test zoo has 960
models, and never re-scores a run.

## 7c. Explanations (post-hoc, dev seeds 0-7)

Grad-CAM-style analyses: probe attribution of the heads, saliency on the learned probes, cue → class matrices.
Rebuild the image first (`gcloud beta run jobs deploy cifar ...`, step 3): the scripts are new.

```bash
gcloud run jobs execute cifar --region $REGION --tasks 1 --update-env-vars STAGE=explain --wait
# one part only: --update-env-vars "^@^STAGE=explain@PARTS=cue_matrix"
gcloud storage cp -r gs://$BUCKET/results/cifar/explain results/cifar/
for r in colour_generator_k64 lsb_generator_k64; do
  gcloud storage cp -r gs://$BUCKET/results/cifar/learned/$r/saliency_mtl results/cifar/learned/$r/
done
```

## 8. Watching and stopping

```bash
gcloud run jobs executions list --job cifar --region $REGION
gcloud storage cat gs://$BUCKET/results/cifar/zoo-task0.log | tail -5
gcloud run jobs executions cancel <execution-name> --region $REGION        # stops billing
```

## Stage reference (`cloud/run_cifar.sh`)

| `STAGE` | tasks | does | output |
|---|---|---|---|
| `check` | 1 | GPU, bucket, data checks + previews | `results/cifar/check/` |
| `pilot` | 1 | stage 1 + stage 2 ρ sweep | `artifacts/cifar_pilot`, `results/cifar/pilot_stage{1,2}/` |
| `zoo` | n | zoo, every n-th model per task (needs `RHOS`) | `artifacts/cifar_zoo` |
| `zoo_summary` | 1 | per-model table + plots | `results/cifar/zoo/` |
| `descriptors` | 1 | probe outputs of every model | `artifacts/cifar_detector` |
| `dev` | 1 | optional dev CV experiment (`PROBE_GROUPS`) | `results/cifar/detector/<groups>/` |
| `tune` | 1 | choose head hyperparameters (dev seeds) | `results/cifar/final/chosen_hparams.json` |
| `test` | 1 | score test seeds 16–19 once (`FORCE=1` to redo) | `results/cifar/final/` |
| `explain` | 1 | post-hoc explanations on dev seeds (`PARTS`) | `results/cifar/explain/`, `learned/<run>/saliency_mtl` |

Other variables: `KINDS` (all five), `CPU_WORKERS` (lr/svm models at once per task, 6; 16 ran out of memory), `JOBS` (models per GPU at once, 4), `SEEDS` (`0 1 2 3 4 5 6 7 16 17 18 19`), `K` (64).

## Cost (estimate, Nov 2026 prices: ≈ $3.2/h per running task)

| step | time | cost |
|---|---|---|
| check + pilot | ~0.5–1 h | $2–4 |
| zoo (3 tasks) | ~1.5–2.5 h wall | $10–20 |
| descriptors + tune + test | ~1–1.5 h | $3–6 |
| **total** | | **≈ $15–30** |

These are scaled from the MNIST zoo timings and not yet measured on CIFAR. Check the real
per-model times in the pilot logs before starting the zoo.
