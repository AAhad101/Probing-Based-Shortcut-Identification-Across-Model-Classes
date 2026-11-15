# Learned probes on Google Cloud Run jobs (RTX PRO 6000)

The `Dockerfile` (project root) builds the code with Ada's pinned packages plus torch 2.8 (CUDA 12.8,
needed for Blackwell). The zoo, MNIST and the ResNet weights live in a Cloud Storage bucket that the
job mounts at `/mnt/gcs`; results are written back to the bucket. `cloud/run_learned.sh` is the entry
point: task *i* of an execution runs the *i*-th entry of `$CONFIGS` (learn_probes.py, then
eval_learned.py on seeds 16–19). Never put the test zoo (seeds 20–23) through this before the four
runs are final.

RTX PRO 6000 on Cloud Run: regions asia-south2, asia-southeast1, europe-west4, us-central1; at least
20 vCPU + 80 GiB; `--no-gpu-zonal-redundancy` is required for jobs; new projects get 3 GPUs of quota on
the first deployment (so `--parallelism` <= 3). Billed per second while a task runs only.

```bash
REGION=asia-south2; BUCKET=<globally-unique-name>
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud storage buckets create gs://$BUCKET --location=$REGION

# 1. data (from Ada: artifacts/zoo is 14 GB)
gcloud storage rsync -r artifacts/zoo   gs://$BUCKET/artifacts/zoo
gcloud storage rsync -r artifacts/mnist gs://$BUCKET/artifacts/mnist
gcloud storage rsync -r artifacts/torch gs://$BUCKET/artifacts/torch

# 2. build + create the job (from the project root on the Mac)
gcloud run jobs deploy learn-probes --source . --region $REGION \
  --gpu 1 --gpu-type nvidia-rtx-pro-6000 --no-gpu-zonal-redundancy --cpu 20 --memory 80Gi \
  --tasks 4 --parallelism 3 --max-retries 0 --task-timeout 12h \
  --add-volume name=gcs,type=cloud-storage,bucket=$BUCKET --add-volume-mount volume=gcs,mount-path=/mnt/gcs

# 3. timing pilot (1 task), then the 4 real runs
gcloud run jobs execute learn-probes --region $REGION --tasks 1 \
  --update-env-vars "CONFIGS=colour:generator,EPOCHS=1,LIMIT=200" --wait
gcloud run jobs execute learn-probes --region $REGION --wait

# 4. results back to the Mac / Ada
gcloud storage cp -r gs://$BUCKET/results/learned results/
```
