# Container for GPU runs on Google Cloud Run jobs (RTX PRO 6000 Blackwell / L4).
# Same pinned packages as Ada (slurm/requirements-ada.txt: the zoo's sklearn pickles were written
# with sklearn 1.6) except torch, which must be a CUDA 12.8 build to run on Blackwell (sm_120).
# The NVIDIA driver comes from Cloud Run (580.x, CUDA 13.0). Data and results live in a Cloud
# Storage bucket mounted at /mnt/gcs (see cloud/README.md); nothing large is baked in.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MPLCONFIGDIR=/tmp/mpl
WORKDIR /app

RUN pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.8.0 torchvision==0.23.0
COPY slurm/requirements-ada.txt /tmp/requirements-ada.txt
RUN pip install --only-binary :all: -r /tmp/requirements-ada.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .
COPY configs ./configs
COPY scripts ./scripts
COPY results/final/chosen_hparams.json ./results/final/chosen_hparams.json
COPY cloud ./cloud
COPY slurm/gpu_check.py ./slurm/gpu_check.py

ENTRYPOINT ["bash", "cloud/run_learned.sh"]
