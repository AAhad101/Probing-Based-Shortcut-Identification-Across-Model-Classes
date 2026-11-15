# Learned probes on Google Cloud Run (RTX PRO 6000): every command

From an empty project to results on the Mac. Run everything from the project root on the Mac
(`~/Documents/IIIT/Fifth_Sem/SMAI/Project`) unless a step says Ada. Verified 2026-11-15: GPU check
OK in asia-south2 (execution `learn-probes-wgl4b`, see `log.md`).

**How it fits together**
- `Dockerfile` (project root) builds the code: Ada's pinned packages (the zoo's sklearn pickles were
  written with sklearn 1.6), plus torch 2.8 built for CUDA 12.8, which Blackwell needs.
  `.gcloudignore` keeps the upload to code + configs.
- The zoo, MNIST and ResNet weights live in a Cloud Storage bucket. The job mounts it at
  `/mnt/gcs`, and results are written back into it.
- `cloud/run_learned.sh` is the entry point. Task *i* of an execution runs the *i*-th entry of
  `$CONFIGS`: `learn_probes.py`, then `eval_learned.py`, which compares against random probes on
  seeds 16–19.

**Facts about the GPU** (Cloud Run docs, Nov 2026)
- RTX PRO 6000 regions: asia-south2, asia-southeast1, europe-west4, us-central1.
- Each task needs at least 20 vCPU and 80 GiB of memory.
- Jobs must use `--no-gpu-zonal-redundancy`.
- Tasks longer than 1 h need `gcloud beta`.
- New projects get 3 GPUs of quota, so use `--parallelism` ≤ 3.
- Cost: GPU ≈ $1.31/h plus 20 vCPU and 80 GiB ≈ $1.9/h, so **≈ $3.2/h per running task**.
  Billing is per second, and an idle job costs nothing.

---

## 0. Variables (set them in every new terminal)

```bash
cd ~/Documents/IIIT/Fifth_Sem/SMAI/Project
PROJECT_ID=project-efb56504-ea42-40f9-a55      # gcloud config get-value project
REGION=asia-south2
BUCKET=smai-probes-idk
SA=944037777117-compute@developer.gserviceaccount.com   # default compute service account
IMAGE=$REGION-docker.pkg.dev/$PROJECT_ID/cloud-run-source-deploy/learn-probes:latest
```

## 1. One-time setup

```bash
gcloud auth login
gcloud config set project $PROJECT_ID
gcloud config set run/region $REGION            # optional: default region for `gcloud run`
gcloud components install beta                  # if `gcloud beta` is missing

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

# bucket for data + results (same region as the job)
gcloud storage buckets create gs://$BUCKET --location=$REGION

# permissions: the default compute service account builds the image AND runs the job
gcloud projects add-iam-policy-binding $PROJECT_ID --member=serviceAccount:$SA --role=roles/run.builder
gcloud storage buckets add-iam-policy-binding gs://$BUCKET --member=serviceAccount:$SA \
  --role=roles/storage.objectAdmin
```

## 2. Data: Ada → Mac → bucket

Run this in your own terminal on the Mac, because it asks for your Ada password. If it stops,
run it again and it resumes.

```bash
ADA=kaushik.yadala@<ada-host>
SRC='~/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts'
rsync -av --partial --progress "$ADA:$SRC/zoo"   artifacts/     # 14 GB
rsync -av --partial --progress "$ADA:$SRC/torch" artifacts/     # ResNet-18 weights
find artifacts/zoo -name metrics.json | wc -l                   # expect 4800 (+ test zoo later)
```

Upload to the bucket (resumable):

```bash
gcloud storage rsync -r artifacts/zoo   gs://$BUCKET/artifacts/zoo
gcloud storage rsync -r artifacts/mnist gs://$BUCKET/artifacts/mnist
gcloud storage rsync -r artifacts/torch gs://$BUCKET/artifacts/torch
```

## 3. Build the container and create the job

```bash
gcloud beta run jobs deploy learn-probes --source . --region $REGION \
  --gpu 1 --gpu-type nvidia-rtx-pro-6000 --no-gpu-zonal-redundancy --cpu 20 --memory 80Gi \
  --tasks 4 --parallelism 3 --max-retries 0 --task-timeout 12h \
  --add-volume name=gcs,type=cloud-storage,bucket=$BUCKET --add-volume-mount volume=gcs,mount-path=/mnt/gcs
```

- The build takes about 10 min and runs in Cloud Build. Its logs are under Console → Cloud Build →
  History.
- `beta` is needed because `--task-timeout` is over 1 h.
- `--max-retries 0`: a failed task is not rerun, and so not billed twice.

**After you change any code**, rerun the same command. The job only runs what is in the image,
so changes on the Mac don't reach it until you redeploy. If the image is already built and you only
want to change job settings, replace `--source .` with `--image $IMAGE`. To list the images:

```bash
gcloud artifacts docker images list $REGION-docker.pkg.dev/$PROJECT_ID/cloud-run-source-deploy --include-tags
```

## 4. GPU + bucket check (~1 min, ~$0.15)

```bash
gcloud run jobs execute learn-probes --region $REGION --tasks 1 --update-env-vars GPU_ONLY=1 --wait
gcloud logging read 'resource.type="cloud_run_job" AND resource.labels.job_name="learn-probes"' \
  --freshness=30m --limit=80 --format='value(textPayload)' | tail -r
```

Expect `NVIDIA RTX PRO 6000 Blackwell`, `bucket writable: yes`, `zoo runs in bucket: …` and
`GPU CHECK: OK`.

## 5. Timing pilot (1 run, 1 epoch, 200 models; ~10–20 min, ~$1)

```bash
gcloud run jobs execute learn-probes --region $REGION --tasks 1 \
  --update-env-vars "CONFIGS=colour:generator,EPOCHS=1,LIMIT=200" --wait
gcloud storage cat gs://$BUCKET/results/learned/colour_generator_k64_limit200/learn.log | tail -5
```

The `… s per epoch` line gives the real cost per run: about that number × 50 epochs × (training
models ÷ 120), plus loading and evaluation.

## 6. The 4 main runs (k = 64)

```bash
gcloud run jobs execute learn-probes --region $REGION --wait     # tasks 0-3, 3 at a time
```

| task | config | output in the bucket |
|---|---|---|
| 0 | colour / generator | `results/learned/colour_generator_k64/` |
| 1 | colour / direct | `results/learned/colour_direct_k64/` |
| 2 | lsb / generator | `results/learned/lsb_generator_k64/` |
| 3 | lsb / direct | `results/learned/lsb_direct_k64/` |

Each folder gets `probes.npy`, `probes_init.npy`, `source.pt`, `history.json`, `config.json`,
`learn.log`, `eval.log` and `eval_s16-19/`. If you drop `--wait`, the job keeps running after you
close the terminal.

## 7. Watching runs

```bash
gcloud run jobs executions list --job learn-probes --region $REGION
gcloud run jobs executions describe <execution-name> --region $REGION
gcloud storage cat gs://$BUCKET/results/learned/lsb_direct_k64/learn.log | tail -3     # live progress
gcloud run jobs executions cancel <execution-name> --region $REGION                    # stop + stop billing
```

The Console shows the same: Cloud Run → Jobs → learn-probes → the execution → Tasks / Logs.

## 8. Results back to the Mac

```bash
gcloud storage cp -r gs://$BUCKET/results/learned results/
.venv/bin/python scripts/show_learned.py results/learned/colour_generator_k64 results/learned/colour_direct_k64
.venv/bin/python scripts/show_learned.py results/learned/lsb_generator_k64 results/learned/lsb_direct_k64
cat results/learned/*_k64/eval_s16-19/summary.md
```

## 9. Extra runs (ablations: fix them before looking at seeds 20–23)

Per-execution settings go through `--update-env-vars`, and they apply to that execution only.
Set `--tasks` to the number of entries in `CONFIGS`. `TAG` keeps the output folders apart.

| env var | meaning | default |
|---|---|---|
| `CONFIGS` | space-separated `family:variant` list, one per task | the 4 main runs |
| `K` | probes per set | 64 |
| `EPOCHS` / `LIMIT` | max epochs / use only N models (pilots) | 50 / 0 |
| `EXTRA` | more `learn_probes.py` arguments | — |
| `TAG` | suffix of the output folder | — |
| `GPU_ONLY` | 1 = GPU + bucket check only | 0 |

```bash
# probe-initialisation seeds 1 and 2 (error bars), all 4 configs each
gcloud run jobs execute learn-probes --region $REGION --tasks 4 --update-env-vars "EXTRA=--seed 1,TAG=seed1"
gcloud run jobs execute learn-probes --region $REGION --tasks 4 --update-env-vars "EXTRA=--seed 2,TAG=seed2"

# probe count
gcloud run jobs execute learn-probes --region $REGION --tasks 4 --update-env-vars "K=16"
gcloud run jobs execute learn-probes --region $REGION --tasks 4 --update-env-vars "K=128"

# learn on CNNs only (eval_learned.py still scores every model kind -> transfer)
gcloud run jobs execute learn-probes --region $REGION --tasks 4 --update-env-vars "EXTRA=--kinds cnn,TAG=cnnonly"

# no uint8 quantisation during training
gcloud run jobs execute learn-probes --region $REGION --tasks 2 \
  --update-env-vars "CONFIGS=lsb:generator lsb:direct,EXTRA=--quantise none,TAG=noquant"
```

Executions queue behind your GPU quota. Starting several at once can fail if they would go past 3
GPUs; if so, start the next one when the previous finishes, or request more quota (IAM & Admin →
Quotas, "Cloud Run" + "rtx"). A value that itself contains a comma needs gcloud's delimiter
syntax: `--update-env-vars "^@^EXTRA=--kinds cnn,mlp@TAG=x"`.

## 10. Clean test on seeds 20–23 (once, at the very end)

The test zoo is trained on Ada:
`SEEDS="20 21 22 23" ZOO_OUT=artifacts/zoo_test2 sbatch -C 2080ti slurm/zoo.sbatch`. Copy it to the
Mac and run on the Mac or Ada. This is mostly CPU work:

```bash
for r in results/learned/*_k64; do
  .venv/bin/python scripts/eval_learned.py --run "$r" --eval-zoo artifacts/zoo_test2 --eval-seeds 20 21 22 23
done
```

## 11. Clean up (stops all charges)

```bash
gcloud run jobs delete learn-probes --region $REGION
gcloud storage rm -r gs://$BUCKET
gcloud artifacts repositories delete cloud-run-source-deploy --location $REGION   # built images
```

## Troubleshooting (errors already hit)

| error | fix |
|---|---|
| `…-compute@developer… does not have storage.objects.get access … run-sources-…` | `roles/run.builder` for `$SA` (step 1), wait 1–2 min, redeploy |
| `The feature 'Long running GPU jobs' is not supported in the declared launch stage` | use `gcloud beta run jobs deploy` (or `--task-timeout` ≤ 1h) |
| `Quota … exceeded` / no GPU | request Cloud Run RTX PRO 6000 quota for the region, or lower `--parallelism` |
| `bucket writable: NO` / mount fails | `roles/storage.objectAdmin` on the bucket for `$SA` (step 1) |
| `no zoo at /mnt/gcs/artifacts/zoo` | step 2 upload not done / wrong path |
| task fails right after start | `gcloud storage cat gs://$BUCKET/results/learned/<name>/learn.log`, or the execution logs |
