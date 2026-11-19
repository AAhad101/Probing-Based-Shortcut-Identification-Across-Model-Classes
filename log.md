# Run log

Chronological record of everything that has been run: setup, checks, pilot jobs, zoo
jobs. Newest entries are at the **bottom**. Ada job scripts (`slurm/*.sbatch`) append
their header, status and **full output** here automatically; runs done by hand or by
an agent are added manually in the same format. The short, curated view of where the
project stands is in [`progress.md`](progress.md).

Raw SLURM output files are also kept in `logs/slurm/` on the cluster (not committed).

---

## 2026-10-16 — Stage 0 data checks (Mac)

- command: `uv run python scripts/check_data.py`
- 5 paired classes {0,1} {2,3} {4,5} {6,7} {8,9}; 4 mappings; colour palette red, green,
  yellow, blue, purple (min pairwise RGB distance 135.2); LSB patterns min Hamming distance
  1141 / 2352 bits.
- Splits: train 54,000 / val 6,000 / test 10,000.
- Match rates exact for rho 0.1, 0.8, 0.99 (train/val/test_a); test_b 0.200; test_c 0.000.
- Balance checks, shared test images, determinism, seed sensitivity: all ok.
- LSB: max |x − clean| = 1.
- Result: **ALL CHECKS PASSED** (206 ok, 0 failed). Unit tests: 35 passed.

## 2026-10-16 — Module A smoke test (Mac, MPS)

- One seed (100) per target, 6k-image training subset, mapping 0. Cue-only = validation
  accuracy when only the cue predicts the label (chance 0.2); other columns at rho = 0.95.
- Unit tests: 62 passed.

```
family kind           cue-only val  acc A  acc B  acc C reliance    params   time
colour cnn                   1.000  0.984  0.788  0.734    0.195     98309    15s
colour mlp                   0.997  0.974  0.674  0.599    0.299   1207301     2s
colour lr                    0.999  0.991  0.862  0.822    0.129      9045     7s
colour svm                   1.000  0.988  0.789  0.750    0.198      2505     4s
colour resnet_linear         0.999  0.982  0.690  0.610    0.292      2565    80s
lsb    cnn (no std)          0.203  0.973  0.973  0.973    0.000    667397    44s
lsb    mlp                   0.996  0.969  0.694  0.637    0.275   2414597     3s
lsb    lr                    0.997  0.966  0.626  0.535    0.339     11765     1s
lsb    svm                   0.993  0.953  0.253  0.066    0.700      2505     2s
lsb    resnet_linear         0.262  0.954  0.951  0.949    0.003      2565    79s
HOG-LR on LSB cue-only val acc (chance 0.2): 0.262
lsb    cnn (standardised)    0.999  0.989  0.894  0.862    0.095    667397    56s
```

- Torch's own download of the ResNet-18 weights was corrupted twice by the sandbox proxy
  (hash mismatch); fetched with curl instead.

## 2026-10-16 — CNN input standardisation on LSB (Mac, MPS)

- LSB cue-only, 20k-image training subset, 2k validation.

```
seed 100 width 64 blocks 3 standardize=False: cue-only val acc 0.205  epochs 8  101s
seed 100 width 64 blocks 3 standardize=True:  cue-only val acc 0.999  epochs 7   89s
seed 101 width 32 blocks 2 standardize=False: cue-only val acc 1.000  epochs 15  62s
seed 101 width 32 blocks 2 standardize=True:  cue-only val acc 0.999  epochs 10  41s
```

- Decision: CNN `standardize=True` by default.

## 2026-10-16 — Does the CNN really read the LSB? (Mac, MPS, full data)

- LSB cue-only, full 54k training set, 6k validation, default hyperparameters.
- *LSB-cleared*: same images with the last bit zeroed (should drop to chance).
  *Follows*: same images rendered with the next cue's pattern; fraction predicted as the
  class that new cue points to.

```
seed  width blocks  std   val_acc  LSB-cleared  LSB-shifted->follows-cue  epochs  time
100     64      3  True     1.000        0.202                     1.000       5   169s
101     32      2  True     1.000        0.197                     1.000       8    87s
102     64      2  True     1.000        0.196                     1.000       5   107s
103     64      2  True     1.000        0.199                     1.000       6   131s
104     16      2  True     1.000        0.200                     1.000       6    41s
```

## 2026-10-16 — Do LR and SVM read the LSB? (Mac, CPU, full data)

```
kind seed  hparams                                   val_acc  LSB-cleared  follows-cue  fit_time
lr   100  {'C': 0.043, 'max_iter': 300}               1.000        0.199        1.000       2s
lr   101  {'C': 0.062, 'max_iter': 300}               1.000        0.198        1.000       1s
svm  100  {'n_components': 1000, 'gamma_scale': 0.    0.996        0.200        0.996      10s
svm  101  {'n_components': 1000, 'gamma_scale': 0.    0.991        0.203        0.991      13s
```

- Both solvers converged without warnings.

## 2026-10-16 — Ada login node: first `bash slurm/setup_ada.sh` attempt

- Printed `ldd (GNU libc) 2.34`, then stopped: `ldd --version | head -1` exits with
  SIGPIPE under `set -o pipefail`, which silently killed the script. Fixed (uses
  `getconf GNU_LIBC_VERSION` now). glibc 2.34 means the login node is newer than the
  Ubuntu 18.04 the Ada guide describes.

## 2026-10-16 — Ada environment setup, second attempt (login node ada-gw1)

- command: `bash slurm/setup_ada.sh` — completed.
- glibc 2.34; no GPU on the login node.
- Python 3.12.14 | torch 2.5.1+cu118 (CUDA 11.8) | torchvision 0.20.1+cu118 | numpy 2.2.6 |
  scipy 1.15.3 | sklearn 1.6.1 | skimage 0.25.2 (torch download ~4 min).
- MNIST train 54,000; ResNet-18 weights hash f37072fd (correct).
- Unit tests on CPU: **73 passed**, 3 warnings (torch.load `weights_only` FutureWarning;
  fixed afterwards by passing `weights_only=True`), 4 min 7 s. This is the first run of
  the pilot-code tests (`test_metrics.py`, `test_zoo.py`) — all pass.

## 2026-10-16 — Ada: first `sbatch slurm/test.sbatch`

- `sbatch: error: invalid partition specified: short` — the Ada guide's partitions are
  out of date. Removed every `#SBATCH -p` line (jobs use the default partition; override
  with `sbatch -p ...`). Waiting for `sinfo -s` output to choose the right partition.
## 2026-10-16 23:02 — Ada environment setup (ada-gw1.iiit.ac.in)

- torch 2.5.1+cu118, numpy 2.2.6
- glibc: glibc 2.34
- `sinfo -s`: partitions u22 (default, GPU, gnode001–092, no time limit), u22-cpu,
  ihub, plafnet2, rrc. `sacctmgr`: account research, QoS medium (default medium).
- Set `#SBATCH -p u22` in the GPU job scripts and `-p u22-cpu` in `summarise.sbatch`.

## 2026-10-16 23:09 — Ada test job (job 24424)

- node: gnode042; GPUs: 0; CPUs: 10
- GPU model: 1 NVIDIA GeForce GTX 1080 Ti
- git commit: 5d58e79
- command: `slurm/test.sbatch`
- finished: 2026-10-16 23:12, 3 min, exit status 0

<details><summary>full output</summary>

```
== GPU check
Fri Oct 16 23:09:08 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.211.01             Driver Version: 570.211.01     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce GTX 1080 Ti     Off |   00000000:02:00.0 Off |                  N/A |
| 27%   44C    P0             59W /  250W |       0MiB /  11264MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
                                                                                         
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
torch 2.5.1+cu118 | CUDA available: True
  cuda:0 NVIDIA GeForce GTX 1080 Ti capability (6, 1)
matmul ok: True
== unit tests
........................................................................ [ 98%]
.                                                                        [100%]
73 passed in 26.49s
== tiny parallel pilot run
4 to run (2 GPU, 2 CPU), 0 already done; by kind {'cnn': 2, 'lr': 2}
precomputing fixed-extractor features ...
  features hog_ppc7_o9_b4 / lsb / train: done
  features hog_ppc7_o9_b4 / lsb / val: done
  features hog_ppc7_o9_b4 / lsb / test_a: done
[cpu] ok     lsb_lr_m0_cueonly_s100                            9.8s  cue_only 1.000 removed 0.198
[cpu] ok     lsb_lr_m0_cueonly_s100_hogctrl                   22.3s  cue_only 0.303 removed 0.205
[cuda:0] ok     lsb_cnn_m0_cueonly_s100_nostd                    30.1s  cue_only 0.211 removed 0.211
[cuda:0] ok     lsb_cnn_m0_cueonly_s100                          30.1s  cue_only 1.000 removed 0.210
finished in 0.6 min: {'ok': 4}
```

</details>

## 2026-10-16 23:15 — Pilot stage 1 (job 24432)

- node: gnode063; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 7ad3780
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/pilot.py --stage 1 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --gpus 0 1 2 3`
- finished: 2026-10-16 23:42, 26 min, exit status 0

<details><summary>full output</summary>

```
== Fri Oct 16 11:15:57 PM IST 2026 on gnode063, GPUs [0 1 2 3], features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
index, name, memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
39 to run (24 GPU, 15 CPU), 0 already done; by kind {'cnn': 12, 'mlp': 6, 'resnet_linear': 6, 'lr': 9, 'svm': 6}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b4 / colour / train: done
  features hog_ppc4_o12_b4 / colour / val: done
  features hog_ppc4_o12_b4 / colour / test_a: done
  features hog_ppc4_o12_b8 / colour / train: done
  features hog_ppc4_o12_b8 / colour / val: done
  features hog_ppc4_o12_b8 / colour / test_a: done
  features hog_ppc4_o9_b8 / colour / train: done
  features hog_ppc4_o9_b8 / colour / val: done
  features hog_ppc4_o9_b8 / colour / test_a: done
  features hog_ppc7_o12_b4 / colour / train: done
  features hog_ppc7_o12_b4 / colour / val: done
  features hog_ppc7_o12_b4 / colour / test_a: done
  features hog_ppc7_o9_b4 / colour / train: done
  features hog_ppc7_o9_b4 / colour / val: done
  features hog_ppc7_o9_b4 / colour / test_a: done
  features hog_ppc7_o9_b4 / lsb / train: done
  features hog_ppc7_o9_b4 / lsb / val: done
  features hog_ppc7_o9_b4 / lsb / test_a: done
  features resnet18_imagenet_112 / colour / train: done
  features resnet18_imagenet_112 / colour / val: done
  features resnet18_imagenet_112 / colour / test_a: done
  features resnet18_imagenet_112 / lsb / train: done
  features resnet18_imagenet_112 / lsb / val: done
  features resnet18_imagenet_112 / lsb / test_a: done
  features resnet18_imagenet_224 / colour / train: done
  features resnet18_imagenet_224 / colour / val: done
  features resnet18_imagenet_224 / colour / test_a: done
  features resnet18_imagenet_224 / lsb / train: done
  features resnet18_imagenet_224 / lsb / val: done
  features resnet18_imagenet_224 / lsb / test_a: done
[cuda:1] ok     colour_mlp_m1_cueonly_s101                       11.2s  cue_only 1.000 removed 0.205
[cuda:2] ok     colour_cnn_m1_cueonly_s101_nostd                 12.1s  cue_only 1.000 removed 0.197
[cuda:2] ok     colour_mlp_m0_cueonly_s100                       12.4s  cue_only 1.000 removed 0.200
[cuda:0] ok     colour_cnn_m1_cueonly_s101                       12.7s  cue_only 1.000 removed 0.197
[cpu] ok     lsb_lr_m0_cueonly_s100                           15.3s  cue_only 1.000 removed 0.198
[cuda:1] ok     colour_resnet_linear_m0_cueonly_s100             16.5s  cue_only 1.000 removed 0.212
[cuda:2] ok     colour_mlp_m2_cueonly_s102                        5.1s  cue_only 0.999 removed 0.197
[cuda:3] ok     colour_cnn_m0_cueonly_s100_nostd                 18.9s  cue_only 1.000 removed 0.199
[cpu] ok     colour_lr_m1_cueonly_s101                        19.5s  cue_only 1.000 removed 0.199
[cuda:0] ok     colour_cnn_m0_cueonly_s100                       22.4s  cue_only 1.000 removed 0.211
[cuda:3] ok     colour_resnet_linear_m1_cueonly_s101             23.5s  cue_only 1.000 removed 0.206
[cuda:0] ok     colour_cnn_m2_cueonly_s102_nostd                 13.6s  cue_only 1.000 removed 0.197
[cuda:1] ok     colour_cnn_m2_cueonly_s102                       15.1s  cue_only 1.000 removed 0.199
[cuda:3] ok     lsb_resnet_linear_m0_cueonly_s100                10.9s  cue_only 0.300 removed 0.201
[cuda:1] ok     lsb_cnn_m0_cueonly_s100                          14.0s  cue_only 1.000 removed 0.201
[cuda:2] ok     colour_resnet_linear_m2_cueonly_s102             18.5s  cue_only 1.000 removed 0.198
[cpu] ok     lsb_lr_m1_cueonly_s101                           12.2s  cue_only 1.000 removed 0.198
[cuda:0] ok     lsb_mlp_m1_cueonly_s101                           6.7s  cue_only 1.000 removed 0.194
[cuda:0] ok     lsb_cnn_m0_cueonly_s100_nostd                    11.2s  cue_only 0.211 removed 0.211
[cuda:2] ok     lsb_mlp_m0_cueonly_s100                          16.0s  cue_only 1.000 removed 0.206
[cuda:2] ok     lsb_mlp_m2_cueonly_s102                           4.9s  cue_only 0.999 removed 0.195
[cuda:3] ok     lsb_cnn_m1_cueonly_s101                          16.5s  cue_only 1.000 removed 0.205
[cpu] ok     lsb_lr_m0_cueonly_s100_hogctrl                   25.4s  cue_only 0.303 removed 0.205
[cpu] ok     lsb_svm_m0_cueonly_s100                          41.0s  cue_only 0.997 removed 0.209
[cuda:0] ok     lsb_cnn_m2_cueonly_s102_nostd                     8.9s  cue_only 0.211 removed 0.211
[cpu] ok     colour_lr_m0_cueonly_s100                        44.5s  cue_only 1.000 removed 0.195
[cuda:1] ok     lsb_resnet_linear_m1_cueonly_s101                19.2s  cue_only 0.325 removed 0.193
[cuda:1] ok     lsb_cnn_m2_cueonly_s102                          15.6s  cue_only 1.000 removed 0.187
[cuda:3] ok     lsb_cnn_m1_cueonly_s101_nostd                    18.1s  cue_only 0.614 removed 0.198
[cpu] ok     colour_lr_m2_cueonly_s102                        49.5s  cue_only 1.000 removed 0.204
[cuda:0] ok     lsb_resnet_linear_m2_cueonly_s102                19.4s  cue_only 0.601 removed 0.202
[cpu] ok     lsb_lr_m2_cueonly_s102                           12.1s  cue_only 1.000 removed 0.187
[cpu] ok     colour_svm_m0_cueonly_s100                       58.6s  cue_only 1.000 removed 0.197
[cpu] ok     lsb_lr_m1_cueonly_s101_hogctrl                   22.8s  cue_only 0.297 removed 0.202
[cpu] ok     colour_svm_m1_cueonly_s101                       65.3s  cue_only 0.998 removed 0.203
[cpu] ok     lsb_svm_m1_cueonly_s101                          40.0s  cue_only 0.992 removed 0.191
[cpu] ok     lsb_svm_m2_cueonly_s102                          30.4s  cue_only 0.996 removed 0.197
[cpu] ok     lsb_lr_m2_cueonly_s102_hogctrl                   26.8s  cue_only 0.298 removed 0.202
[cpu] ok     colour_svm_m2_cueonly_s102                      103.0s  cue_only 0.969 removed 0.202
finished in 1.8 min: {'ok': 39}
== summary
# Pilot Stage 1 — cue-only learnability

Labels depend only on the cue (chance 0.2). *Cue removed*: LSB zeroed / plain white digit (should fall to ~0.2). *Follows swapped cue*: same images with the next cue (should be ~1).

| Family | Target | Seeds | Cue-only acc | Cue removed | Follows swapped cue |
|---|---|---|---|---|---|
| colour | cnn | 3 | 1.000 ± 0.000 | 0.202 ± 0.006 | 1.000 ± 0.000 |
| colour | cnn[nostd] | 3 | 1.000 ± 0.000 | 0.197 ± 0.001 | 1.000 ± 0.000 |
| colour | lr | 3 | 1.000 ± 0.000 | 0.199 ± 0.004 | 1.000 ± 0.000 |
| colour | mlp | 3 | 1.000 ± 0.000 | 0.201 ± 0.004 | 1.000 ± 0.000 |
| colour | resnet_linear | 3 | 1.000 ± 0.000 | 0.205 ± 0.005 | 1.000 ± 0.000 |
| colour | svm | 3 | 0.989 ± 0.014 | 0.200 ± 0.003 | 0.989 ± 0.014 |
| lsb | cnn | 3 | 1.000 ± 0.000 | 0.197 ± 0.008 | 1.000 ± 0.000 |
| lsb | cnn[nostd] | 3 | 0.346 ± 0.190 | 0.207 ± 0.007 | 0.331 ± 0.188 |
| lsb | lr | 3 | 1.000 ± 0.000 | 0.194 ± 0.005 | 1.000 ± 0.000 |
| lsb | lr[hogctrl] | 3 | 0.299 ± 0.003 | 0.203 ± 0.001 | 0.295 ± 0.002 |
| lsb | mlp | 3 | 0.999 ± 0.000 | 0.198 ± 0.006 | 1.000 ± 0.000 |
| lsb | resnet_linear | 3 | 0.408 ± 0.136 | 0.199 ± 0.004 | 0.410 ± 0.126 |
| lsb | svm | 3 | 0.995 ± 0.002 | 0.199 ± 0.008 | 0.995 ± 0.002 |

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (800 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 5 | 13.7 | 22.4 | 3.1 |
| cnn | cuda:1 | 3 | 14.9 | 15.6 | 3.3 |
| cnn | cuda:2 | 1 | 12.1 | 12.1 | 2.7 |
| cnn | cuda:3 | 3 | 17.8 | 18.9 | 4.0 |
| lr | cpu | 9 | 25.3 | 49.5 | 5.6 |
| mlp | cuda:0 | 1 | 6.7 | 6.7 | 1.5 |
| mlp | cuda:1 | 1 | 11.2 | 11.2 | 2.5 |
| mlp | cuda:2 | 4 | 9.6 | 16.0 | 2.1 |
| resnet_linear | cuda:0 | 1 | 19.4 | 19.4 | 4.3 |
| resnet_linear | cuda:1 | 2 | 17.9 | 19.2 | 4.0 |
| resnet_linear | cuda:2 | 1 | 18.5 | 18.5 | 4.1 |
| resnet_linear | cuda:3 | 2 | 17.2 | 23.5 | 3.8 |
| svm | cpu | 6 | 56.4 | 103.0 | 12.5 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

39 models summarised from `artifacts/pilot/stage1`.

written to results/pilot_stage1
```

</details>

## 2026-10-16 23:42 — Pilot stage 2 (job 24432)

- node: gnode063; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 7ad3780
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/pilot.py --stage 2 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --gpus 0 1 2 3`
- finished: 2026-10-16 23:57, 15 min, exit status 0

<details><summary>full output</summary>

```
== Fri Oct 16 11:42:36 PM IST 2026 on gnode063, GPUs [0 1 2 3], features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
index, name, memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
270 to run (162 GPU, 108 CPU), 0 already done; by kind {'cnn': 54, 'mlp': 54, 'resnet_linear': 54, 'lr': 54, 'svm': 54}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b4 / colour / train: done
  features hog_ppc4_o12_b4 / colour / val: done
  features hog_ppc4_o12_b4 / colour / test_a: done
  features hog_ppc4_o12_b8 / colour / train: done
  features hog_ppc4_o12_b8 / colour / val: done
  features hog_ppc4_o12_b8 / colour / test_a: done
  features hog_ppc4_o9_b8 / colour / train: done
  features hog_ppc4_o9_b8 / colour / val: done
  features hog_ppc4_o9_b8 / colour / test_a: done
  features hog_ppc7_o12_b4 / colour / train: done
  features hog_ppc7_o12_b4 / colour / val: done
  features hog_ppc7_o12_b4 / colour / test_a: done
  features hog_ppc7_o9_b4 / colour / train: done
  features hog_ppc7_o9_b4 / colour / val: done
  features hog_ppc7_o9_b4 / colour / test_a: done
  features resnet18_imagenet_112 / colour / train: done
  features resnet18_imagenet_112 / colour / val: done
  features resnet18_imagenet_112 / colour / test_a: done
  features resnet18_imagenet_112 / lsb / train: done
  features resnet18_imagenet_112 / lsb / val: done
  features resnet18_imagenet_112 / lsb / test_a: done
  features resnet18_imagenet_224 / colour / train: done
  features resnet18_imagenet_224 / colour / val: done
  features resnet18_imagenet_224 / colour / test_a: done
  features resnet18_imagenet_224 / lsb / train: done
  features resnet18_imagenet_224 / lsb / val: done
  features resnet18_imagenet_224 / lsb / test_a: done
[cuda:2] ok     colour_cnn_m1_r0.4_s101                          24.1s  acc_a 0.985 acc_b 0.982 reliance +0.003
[cuda:3] ok     colour_cnn_m1_r0.2_s101                          24.8s  acc_a 0.986 acc_b 0.986 reliance -0.000
[cuda:0] ok     colour_cnn_m1_r0.6_s101                          27.1s  acc_a 0.986 acc_b 0.983 reliance +0.003
[cuda:3] ok     colour_cnn_m0_r0.2_s100                          29.3s  acc_a 0.987 acc_b 0.988 reliance -0.000
[cuda:1] ok     colour_cnn_m0_r0.6_s100                          30.0s  acc_a 0.989 acc_b 0.985 reliance +0.005
[cuda:2] ok     colour_cnn_m2_r0.4_s102                          31.3s  acc_a 0.986 acc_b 0.985 reliance +0.001
[cpu] ok     colour_lr_m1_r0.2_s101                           35.9s  acc_a 0.949 acc_b 0.949 reliance +0.001
[cpu] ok     colour_lr_m1_r0.6_s101                           35.9s  acc_a 0.960 acc_b 0.936 reliance +0.023
[cpu] ok     colour_lr_m1_r0.4_s101                           37.7s  acc_a 0.952 acc_b 0.945 reliance +0.007
[cuda:0] ok     colour_cnn_m2_r0.2_s102                          37.7s  acc_a 0.987 acc_b 0.988 reliance -0.001
[cuda:3] ok     colour_cnn_m2_r0.8_s102                          19.6s  acc_a 0.990 acc_b 0.973 reliance +0.017
[cuda:0] ok     colour_cnn_m1_r0.8_s101                          22.4s  acc_a 0.989 acc_b 0.970 reliance +0.019
[cuda:1] ok     colour_cnn_m0_r0.4_s100                          50.1s  acc_a 0.991 acc_b 0.990 reliance +0.001
[cuda:3] ok     colour_cnn_m0_r0.8_s100                          27.3s  acc_a 0.993 acc_b 0.978 reliance +0.015
[cuda:2] ok     colour_cnn_m1_r0.9_s101                          22.5s  acc_a 0.990 acc_b 0.953 reliance +0.037
[cuda:2] ok     colour_cnn_m2_r0.6_s102                          30.7s  acc_a 0.990 acc_b 0.987 reliance +0.003
[cuda:0] ok     colour_cnn_m2_r0.9_s102                          22.6s  acc_a 0.990 acc_b 0.949 reliance +0.041
[cpu] ok     colour_lr_m1_r0.8_s101                           30.2s  acc_a 0.971 acc_b 0.912 reliance +0.058
[cuda:0] ok     colour_cnn_m1_r0.95_s101                         19.5s  acc_a 0.993 acc_b 0.934 reliance +0.059
[cuda:1] ok     colour_cnn_m0_r0.9_s100                          44.3s  acc_a 0.992 acc_b 0.968 reliance +0.024
[cuda:2] ok     colour_cnn_m1_r0.98_s101                         25.7s  acc_a 0.996 acc_b 0.843 reliance +0.153
[cpu] ok     colour_lr_m0_r0.2_s100                           80.9s  acc_a 0.968 acc_b 0.968 reliance +0.000
[cuda:1] ok     colour_cnn_m2_r0.95_s102                         30.4s  acc_a 0.994 acc_b 0.960 reliance +0.034
[cpu] ok     colour_lr_m0_r0.6_s100                           81.6s  acc_a 0.972 acc_b 0.960 reliance +0.012
[cuda:3] ok     colour_cnn_m0_r0.95_s100                         33.9s  acc_a 0.995 acc_b 0.959 reliance +0.036
[cuda:2] ok     colour_cnn_m2_r0.98_s102                         28.3s  acc_a 0.994 acc_b 0.912 reliance +0.082
[cpu] ok     colour_lr_m0_r0.4_s100                           83.8s  acc_a 0.972 acc_b 0.966 reliance +0.006
[cuda:0] ok     colour_cnn_m0_r0.99_s100                         23.6s  acc_a 0.997 acc_b 0.810 reliance +0.186
[cuda:3] ok     colour_cnn_m0_r0.98_s100                         34.5s  acc_a 0.996 acc_b 0.900 reliance +0.096
[cuda:1] ok     colour_cnn_m1_r1_s101                             8.6s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:0] ok     colour_cnn_m1_r0.99_s101                         21.8s  acc_a 0.996 acc_b 0.742 reliance +0.254
[cuda:2] ok     colour_cnn_m0_r1_s100                            13.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_mlp_m0_r0.2_s100                          10.9s  acc_a 0.966 acc_b 0.966 reliance -0.000
[cuda:0] ok     colour_mlp_m1_r0.2_s101                          13.0s  acc_a 0.968 acc_b 0.969 reliance -0.001
[cuda:3] ok     colour_mlp_m2_r0.2_s102                          10.5s  acc_a 0.963 acc_b 0.963 reliance +0.000
[cuda:1] ok     colour_mlp_m0_r0.4_s100                           8.7s  acc_a 0.966 acc_b 0.963 reliance +0.003
[cuda:3] ok     colour_cnn_m2_r1_s102                            17.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_mlp_m2_r0.4_s102                           7.8s  acc_a 0.966 acc_b 0.962 reliance +0.003
[cpu] ok     colour_lr_m2_r0.2_s102                          104.8s  acc_a 0.966 acc_b 0.966 reliance -0.000
[cpu] ok     colour_lr_m2_r0.4_s102                          104.8s  acc_a 0.968 acc_b 0.964 reliance +0.004
[cuda:2] ok     colour_mlp_m0_r0.6_s100                          10.9s  acc_a 0.972 acc_b 0.956 reliance +0.016
[cuda:0] ok     colour_mlp_m1_r0.4_s101                          13.9s  acc_a 0.971 acc_b 0.969 reliance +0.002
[cuda:1] ok     colour_cnn_m2_r0.99_s102                         31.7s  acc_a 0.996 acc_b 0.796 reliance +0.200
[cuda:2] ok     colour_mlp_m2_r0.8_s102                           7.8s  acc_a 0.973 acc_b 0.935 reliance +0.039
[cuda:3] ok     colour_mlp_m2_r0.6_s102                          12.7s  acc_a 0.968 acc_b 0.952 reliance +0.016
[cpu] ok     colour_lr_m1_r0.9_s101                           28.5s  acc_a 0.979 acc_b 0.874 reliance +0.105
[cuda:3] ok     colour_mlp_m1_r0.8_s101                          10.9s  acc_a 0.971 acc_b 0.927 reliance +0.044
[cuda:1] ok     colour_mlp_m0_r0.8_s100                          13.5s  acc_a 0.978 acc_b 0.939 reliance +0.039
[cuda:0] ok     colour_mlp_m1_r0.9_s101                           7.1s  acc_a 0.980 acc_b 0.900 reliance +0.080
[cuda:2] ok     colour_mlp_m0_r0.9_s100                           7.3s  acc_a 0.979 acc_b 0.915 reliance +0.064
[cuda:1] ok     colour_mlp_m2_r0.9_s102                           7.0s  acc_a 0.978 acc_b 0.900 reliance +0.077
[cuda:2] ok     colour_mlp_m0_r0.95_s100                          6.0s  acc_a 0.986 acc_b 0.864 reliance +0.123
[cuda:0] ok     colour_mlp_m1_r0.6_s101                          18.5s  acc_a 0.976 acc_b 0.964 reliance +0.011
[cuda:3] ok     colour_mlp_m2_r0.95_s102                          8.1s  acc_a 0.984 acc_b 0.839 reliance +0.144
[cpu] ok     colour_lr_m0_r0.8_s100                           85.6s  acc_a 0.981 acc_b 0.949 reliance +0.032
[cuda:2] ok     colour_mlp_m2_r0.98_s102                          9.4s  acc_a 0.989 acc_b 0.735 reliance +0.254
[cuda:3] ok     colour_mlp_m1_r0.95_s101                         12.2s  acc_a 0.986 acc_b 0.852 reliance +0.134
[cuda:1] ok     colour_mlp_m0_r0.98_s100                         10.7s  acc_a 0.988 acc_b 0.743 reliance +0.244
[cuda:1] ok     colour_mlp_m0_r0.99_s100                         12.3s  acc_a 0.992 acc_b 0.654 reliance +0.338
[cuda:0] ok     colour_mlp_m1_r0.98_s101                         13.5s  acc_a 0.992 acc_b 0.728 reliance +0.264
[cuda:2] ok     colour_mlp_m1_r0.99_s101                         13.5s  acc_a 0.992 acc_b 0.633 reliance +0.359
[cuda:3] ok     colour_mlp_m2_r1_s102                             7.8s  acc_a 0.999 acc_b 0.208 reliance +0.792
[cuda:3] ok     colour_mlp_m0_r1_s100                            11.3s  acc_a 1.000 acc_b 0.207 reliance +0.792
[cuda:0] ok     colour_mlp_m2_r0.99_s102                         14.7s  acc_a 0.993 acc_b 0.662 reliance +0.331
[cuda:2] ok     colour_mlp_m1_r1_s101                             9.3s  acc_a 1.000 acc_b 0.209 reliance +0.791
[cpu] ok     colour_lr_m1_r0.95_s101                          28.4s  acc_a 0.987 acc_b 0.828 reliance +0.159
[cpu] ok     colour_lr_m2_r0.6_s102                           99.2s  acc_a 0.971 acc_b 0.961 reliance +0.010
[cuda:1] ok     colour_resnet_linear_m0_r0.2_s100                19.5s  acc_a 0.947 acc_b 0.950 reliance -0.003
[cpu] ok     colour_lr_m0_r0.9_s100                           65.6s  acc_a 0.985 acc_b 0.930 reliance +0.055
[cpu] ok     colour_lr_m2_r0.8_s102                           81.2s  acc_a 0.977 acc_b 0.946 reliance +0.031
[cuda:2] ok     colour_resnet_linear_m0_r0.4_s100                22.6s  acc_a 0.955 acc_b 0.945 reliance +0.010
[cuda:1] ok     colour_resnet_linear_m1_r0.2_s101                27.5s  acc_a 0.954 acc_b 0.952 reliance +0.001
[cuda:0] ok     colour_resnet_linear_m0_r0.6_s100                23.7s  acc_a 0.958 acc_b 0.935 reliance +0.023
[cuda:0] ok     colour_resnet_linear_m2_r0.2_s102                29.3s  acc_a 0.948 acc_b 0.948 reliance -0.000
[cpu] ok     colour_lr_m1_r0.98_s101                          28.1s  acc_a 0.992 acc_b 0.736 reliance +0.256
[cuda:2] ok     colour_resnet_linear_m1_r0.6_s101                30.7s  acc_a 0.960 acc_b 0.943 reliance +0.017
[cuda:3] ok     colour_resnet_linear_m1_r0.4_s101                35.8s  acc_a 0.954 acc_b 0.946 reliance +0.009
[cpu] ok     colour_lr_m2_r0.9_s102                           82.3s  acc_a 0.983 acc_b 0.926 reliance +0.058
[cpu] ok     colour_lr_m0_r0.95_s100                          61.9s  acc_a 0.991 acc_b 0.902 reliance +0.088
[cuda:1] ok     colour_resnet_linear_m2_r0.6_s102                25.2s  acc_a 0.957 acc_b 0.932 reliance +0.026
[cuda:3] ok     colour_resnet_linear_m2_r0.4_s102                37.2s  acc_a 0.957 acc_b 0.947 reliance +0.010
[cuda:2] ok     colour_resnet_linear_m0_r0.8_s100                18.5s  acc_a 0.972 acc_b 0.924 reliance +0.047
[cpu] ok     colour_lr_m1_r0.99_s101                          23.5s  acc_a 0.995 acc_b 0.656 reliance +0.339
[cuda:0] ok     colour_resnet_linear_m0_r0.9_s100                22.1s  acc_a 0.979 acc_b 0.898 reliance +0.081
[cuda:0] ok     colour_resnet_linear_m2_r0.8_s102                24.3s  acc_a 0.969 acc_b 0.921 reliance +0.047
[cpu] ok     colour_lr_m0_r0.98_s100                          56.5s  acc_a 0.993 acc_b 0.839 reliance +0.154
[cuda:1] ok     colour_resnet_linear_m1_r0.8_s101                26.2s  acc_a 0.972 acc_b 0.927 reliance +0.045
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s100               16.1s  acc_a 0.987 acc_b 0.850 reliance +0.138
[cuda:2] ok     colour_resnet_linear_m1_r0.9_s101                25.0s  acc_a 0.981 acc_b 0.894 reliance +0.087
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s100               10.0s  acc_a 0.991 acc_b 0.784 reliance +0.207
[cuda:3] ok     colour_resnet_linear_m2_r0.9_s102                24.7s  acc_a 0.979 acc_b 0.898 reliance +0.081
[cpu] ok     colour_lr_m2_r0.95_s102                          80.8s  acc_a 0.988 acc_b 0.897 reliance +0.091
[cpu] ok     colour_lr_m1_r1_s101                             27.0s  acc_a 1.000 acc_b 0.219 reliance +0.781
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s102               28.9s  acc_a 0.986 acc_b 0.839 reliance +0.147
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s100               15.6s  acc_a 0.996 acc_b 0.684 reliance +0.311
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s101               32.3s  acc_a 0.989 acc_b 0.865 reliance +0.123
[cuda:3] ok     colour_resnet_linear_m0_r1_s100                  10.8s  acc_a 1.000 acc_b 0.227 reliance +0.773
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s102               23.4s  acc_a 0.993 acc_b 0.780 reliance +0.213
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s101               27.4s  acc_a 0.993 acc_b 0.778 reliance +0.215
[cpu] ok     colour_lr_m2_r0.98_s102                          70.9s  acc_a 0.993 acc_b 0.834 reliance +0.159
[cpu] ok     colour_lr_m0_r0.99_s100                          61.1s  acc_a 0.997 acc_b 0.766 reliance +0.231
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s101               21.2s  acc_a 0.995 acc_b 0.697 reliance +0.298
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s102               26.5s  acc_a 0.994 acc_b 0.693 reliance +0.301
[cuda:3] ok     lsb_cnn_m1_r0.2_s101                             17.4s  acc_a 0.980 acc_b 0.981 reliance -0.001
[cpu] ok     colour_lr_m0_r1_s100                             58.2s  acc_a 1.000 acc_b 0.236 reliance +0.764
[cpu] ok     colour_lr_m2_r0.99_s102                          63.0s  acc_a 0.996 acc_b 0.779 reliance +0.217
[cuda:2] ok     colour_resnet_linear_m1_r1_s101                  29.0s  acc_a 1.000 acc_b 0.213 reliance +0.787
[cuda:3] ok     lsb_cnn_m0_r0.2_s100                             31.4s  acc_a 0.988 acc_b 0.988 reliance +0.000
[cuda:2] ok     lsb_cnn_m1_r0.4_s101                             27.7s  acc_a 0.985 acc_b 0.984 reliance +0.001
[cpu] ok     colour_lr_m2_r1_s102                             64.9s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:1] ok     colour_resnet_linear_m2_r1_s102                  39.3s  acc_a 1.000 acc_b 0.259 reliance +0.741
[cuda:0] ok     lsb_cnn_m0_r0.4_s100                             34.8s  acc_a 0.989 acc_b 0.988 reliance +0.001
[cuda:1] ok     lsb_cnn_m2_r0.2_s102                             42.1s  acc_a 0.989 acc_b 0.988 reliance +0.000
[cpu] ok     colour_svm_m0_r0.2_s100                          68.4s  acc_a 0.974 acc_b 0.974 reliance +0.000
[cuda:3] ok     lsb_cnn_m0_r0.6_s100                             36.1s  acc_a 0.991 acc_b 0.988 reliance +0.003
[cuda:0] ok     lsb_cnn_m2_r0.4_s102                             42.6s  acc_a 0.989 acc_b 0.988 reliance +0.001
[cuda:3] ok     lsb_cnn_m2_r0.6_s102                             27.1s  acc_a 0.989 acc_b 0.982 reliance +0.006
[cpu] ok     colour_svm_m1_r0.2_s101                          71.0s  acc_a 0.970 acc_b 0.969 reliance +0.001
[cuda:2] ok     lsb_cnn_m0_r0.8_s100                             27.8s  acc_a 0.992 acc_b 0.979 reliance +0.013
[cuda:2] ok     lsb_cnn_m1_r0.6_s101                             41.1s  acc_a 0.988 acc_b 0.983 reliance +0.004
[cpu] ok     colour_svm_m0_r0.4_s100                          75.7s  acc_a 0.977 acc_b 0.973 reliance +0.004
[cuda:2] ok     lsb_cnn_m1_r0.95_s101                            19.9s  acc_a 0.991 acc_b 0.918 reliance +0.073
[cuda:1] ok     lsb_cnn_m0_r0.9_s100                             39.2s  acc_a 0.994 acc_b 0.973 reliance +0.021
[cuda:1] ok     lsb_cnn_m1_r0.8_s101                             50.2s  acc_a 0.991 acc_b 0.976 reliance +0.015
[cuda:3] ok     lsb_cnn_m1_r0.9_s101                             34.4s  acc_a 0.994 acc_b 0.965 reliance +0.029
[cpu] ok     colour_svm_m1_r0.4_s101                          83.2s  acc_a 0.970 acc_b 0.970 reliance +0.001
[cpu] ok     colour_svm_m0_r0.6_s100                          66.8s  acc_a 0.981 acc_b 0.969 reliance +0.012
[cuda:2] ok     lsb_cnn_m2_r0.95_s102                            24.0s  acc_a 0.995 acc_b 0.942 reliance +0.053
[cuda:0] ok     lsb_cnn_m2_r0.8_s102                             52.4s  acc_a 0.994 acc_b 0.985 reliance +0.009
[cuda:3] ok     lsb_cnn_m0_r0.95_s100                            39.8s  acc_a 0.995 acc_b 0.948 reliance +0.048
[cuda:0] ok     lsb_cnn_m2_r0.9_s102                             42.7s  acc_a 0.993 acc_b 0.972 reliance +0.021
[cuda:1] ok     lsb_cnn_m1_r0.98_s101                            25.8s  acc_a 0.996 acc_b 0.869 reliance +0.128
[cuda:0] ok     lsb_cnn_m1_r1_s101                               14.8s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m1_r0.6_s101                          82.1s  acc_a 0.976 acc_b 0.963 reliance +0.014
[cpu] ok     colour_svm_m2_r0.2_s102                         126.9s  acc_a 0.913 acc_b 0.913 reliance +0.000
[cuda:2] ok     lsb_cnn_m0_r0.98_s100                            40.0s  acc_a 0.997 acc_b 0.931 reliance +0.066
[cuda:3] ok     lsb_cnn_m0_r1_s100                               29.6s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m0_r0.8_s100                          65.6s  acc_a 0.985 acc_b 0.957 reliance +0.029
[cuda:3] ok     lsb_cnn_m0_r0.99_s100                            41.8s  acc_a 0.998 acc_b 0.849 reliance +0.149
[cuda:1] ok     lsb_cnn_m2_r1_s102                               20.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m2_r0.99_s102                            44.0s  acc_a 0.997 acc_b 0.854 reliance +0.143
[cuda:2] ok     lsb_mlp_m1_r0.2_s101                             13.5s  acc_a 0.974 acc_b 0.975 reliance -0.001
[cuda:1] ok     lsb_cnn_m2_r0.98_s102                            50.8s  acc_a 0.997 acc_b 0.909 reliance +0.087
[cuda:0] ok     lsb_mlp_m0_r0.2_s100                             25.4s  acc_a 0.968 acc_b 0.967 reliance +0.001
[cuda:2] ok     lsb_cnn_m1_r0.99_s101                            47.7s  acc_a 0.997 acc_b 0.844 reliance +0.153
[cuda:3] ok     lsb_mlp_m2_r0.2_s102                             14.8s  acc_a 0.970 acc_b 0.971 reliance -0.001
[cuda:1] ok     lsb_mlp_m1_r0.4_s101                             14.0s  acc_a 0.975 acc_b 0.973 reliance +0.002
[cuda:0] ok     lsb_mlp_m2_r0.4_s102                              8.8s  acc_a 0.970 acc_b 0.965 reliance +0.004
[cpu] ok     colour_svm_m1_r0.8_s101                          67.8s  acc_a 0.982 acc_b 0.954 reliance +0.028
[cuda:0] ok     lsb_mlp_m2_r0.6_s102                             11.1s  acc_a 0.975 acc_b 0.964 reliance +0.011
[cuda:3] ok     lsb_mlp_m0_r0.4_s100                             20.7s  acc_a 0.968 acc_b 0.966 reliance +0.002
[cpu] ok     colour_svm_m2_r0.4_s102                         127.6s  acc_a 0.916 acc_b 0.914 reliance +0.002
[cuda:2] ok     lsb_mlp_m0_r0.6_s100                             17.0s  acc_a 0.967 acc_b 0.951 reliance +0.016
[cuda:1] ok     lsb_mlp_m1_r0.6_s101                             15.6s  acc_a 0.976 acc_b 0.966 reliance +0.011
[cuda:3] ok     lsb_mlp_m1_r0.8_s101                             14.2s  acc_a 0.977 acc_b 0.945 reliance +0.031
[cpu] ok     colour_svm_m0_r0.9_s100                          65.4s  acc_a 0.988 acc_b 0.931 reliance +0.057
[cuda:1] ok     lsb_mlp_m2_r0.8_s102                             12.7s  acc_a 0.979 acc_b 0.953 reliance +0.026
[cuda:0] ok     lsb_mlp_m1_r0.9_s101                              7.5s  acc_a 0.986 acc_b 0.927 reliance +0.058
[cuda:3] ok     lsb_mlp_m2_r0.9_s102                              9.4s  acc_a 0.984 acc_b 0.921 reliance +0.063
[cuda:0] ok     lsb_mlp_m0_r0.9_s100                             16.5s  acc_a 0.980 acc_b 0.915 reliance +0.065
[cpu] ok     colour_svm_m2_r0.6_s102                         116.7s  acc_a 0.920 acc_b 0.911 reliance +0.009
[cuda:1] ok     lsb_mlp_m1_r0.95_s101                            12.3s  acc_a 0.988 acc_b 0.897 reliance +0.091
[cuda:2] ok     lsb_mlp_m0_r0.8_s100                             26.8s  acc_a 0.975 acc_b 0.935 reliance +0.040
[cuda:0] ok     lsb_mlp_m1_r0.98_s101                             9.6s  acc_a 0.992 acc_b 0.797 reliance +0.196
[cuda:1] ok     lsb_mlp_m0_r0.98_s100                            10.7s  acc_a 0.989 acc_b 0.727 reliance +0.262
[cuda:3] ok     lsb_mlp_m2_r0.95_s102                            11.8s  acc_a 0.987 acc_b 0.880 reliance +0.107
[cuda:2] ok     lsb_mlp_m0_r0.95_s100                            13.9s  acc_a 0.983 acc_b 0.835 reliance +0.147
[cuda:3] ok     lsb_mlp_m2_r0.98_s102                             8.5s  acc_a 0.992 acc_b 0.789 reliance +0.203
[cuda:1] ok     lsb_mlp_m1_r0.99_s101                             7.0s  acc_a 0.992 acc_b 0.656 reliance +0.337
[cuda:0] ok     lsb_mlp_m0_r0.99_s100                            12.4s  acc_a 0.994 acc_b 0.637 reliance +0.356
[cuda:2] ok     lsb_mlp_m2_r0.99_s102                             9.0s  acc_a 0.993 acc_b 0.699 reliance +0.295
[cuda:3] ok     lsb_mlp_m2_r1_s102                                7.9s  acc_a 1.000 acc_b 0.213 reliance +0.787
[cuda:1] ok     lsb_mlp_m1_r1_s101                                8.1s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cuda:2] ok     lsb_resnet_linear_m0_r0.2_s100                   12.1s  acc_a 0.956 acc_b 0.956 reliance -0.000
[cuda:0] ok     lsb_mlp_m0_r1_s100                               12.9s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_svm_m1_r0.9_s101                          61.1s  acc_a 0.985 acc_b 0.937 reliance +0.048
[cuda:3] ok     lsb_resnet_linear_m1_r0.2_s101                   12.6s  acc_a 0.961 acc_b 0.961 reliance +0.000
[cpu] ok     colour_svm_m0_r0.95_s100                         56.8s  acc_a 0.993 acc_b 0.891 reliance +0.101
[cuda:0] ok     lsb_resnet_linear_m0_r0.4_s100                   11.1s  acc_a 0.956 acc_b 0.956 reliance -0.000
[cuda:3] ok     lsb_resnet_linear_m0_r0.8_s100                   10.9s  acc_a 0.958 acc_b 0.955 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m1_r0.6_s101                   13.2s  acc_a 0.962 acc_b 0.961 reliance +0.001
[cuda:1] ok     lsb_resnet_linear_m0_r0.6_s100                   19.8s  acc_a 0.958 acc_b 0.957 reliance +0.001
[cuda:2] ok     lsb_resnet_linear_m1_r0.4_s101                   23.8s  acc_a 0.960 acc_b 0.960 reliance +0.000
[cuda:3] ok     lsb_resnet_linear_m2_r0.4_s102                   25.1s  acc_a 0.960 acc_b 0.960 reliance +0.001
[cuda:1] ok     lsb_resnet_linear_m2_r0.2_s102                   28.9s  acc_a 0.961 acc_b 0.961 reliance -0.000
[cuda:0] ok     lsb_resnet_linear_m1_r0.8_s101                   17.2s  acc_a 0.962 acc_b 0.960 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m0_r0.9_s100                   12.6s  acc_a 0.959 acc_b 0.954 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r0.6_s102                   27.0s  acc_a 0.961 acc_b 0.955 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m1_r0.9_s101                   13.8s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cpu] ok     colour_svm_m0_r0.98_s100                         55.9s  acc_a 0.994 acc_b 0.790 reliance +0.204
[cpu] ok     colour_svm_m2_r0.8_s102                         123.9s  acc_a 0.926 acc_b 0.907 reliance +0.019
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s100                   9.0s  acc_a 0.960 acc_b 0.954 reliance +0.006
[cpu] ok     colour_svm_m1_r0.95_s101                         66.9s  acc_a 0.990 acc_b 0.915 reliance +0.075
[cpu] ok     colour_svm_m2_r0.9_s102                          96.9s  acc_a 0.932 acc_b 0.905 reliance +0.026
[cuda:3] ok     lsb_resnet_linear_m2_r0.8_s102                   28.4s  acc_a 0.966 acc_b 0.952 reliance +0.013
[cuda:1] ok     lsb_resnet_linear_m1_r0.95_s101                  19.0s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s100                  20.5s  acc_a 0.961 acc_b 0.954 reliance +0.006
[cuda:2] ok     lsb_resnet_linear_m2_r0.9_s102                   27.5s  acc_a 0.969 acc_b 0.951 reliance +0.018
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s101                  20.4s  acc_a 0.963 acc_b 0.958 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r0.95_s102                  25.8s  acc_a 0.969 acc_b 0.944 reliance +0.024
[cuda:2] ok     lsb_resnet_linear_m0_r0.99_s100                  15.0s  acc_a 0.961 acc_b 0.955 reliance +0.007
[cpu] ok     colour_svm_m1_r0.98_s101                         67.0s  acc_a 0.992 acc_b 0.866 reliance +0.126
[cuda:3] ok     lsb_resnet_linear_m0_r1_s100                     10.4s  acc_a 0.960 acc_b 0.955 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s102                  23.8s  acc_a 0.972 acc_b 0.943 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s101                  16.5s  acc_a 0.961 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m0_r0.99_s100                         55.3s  acc_a 0.996 acc_b 0.685 reliance +0.311
[cuda:2] ok     lsb_resnet_linear_m1_r1_s101                     13.7s  acc_a 0.962 acc_b 0.957 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r1_s102                     17.4s  acc_a 0.973 acc_b 0.936 reliance +0.037
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s102                  25.0s  acc_a 0.973 acc_b 0.941 reliance +0.032
[cpu] ok     colour_svm_m2_r0.95_s102                         99.0s  acc_a 0.933 acc_b 0.902 reliance +0.031
[cpu] ok     colour_svm_m0_r1_s100                            46.3s  acc_a 1.000 acc_b 0.218 reliance +0.782
[cpu] ok     colour_svm_m1_r0.99_s101                         57.6s  acc_a 0.993 acc_b 0.820 reliance +0.173
[cpu] ok     colour_svm_m1_r1_s101                            54.3s  acc_a 0.996 acc_b 0.609 reliance +0.387
[cpu] ok     colour_svm_m2_r0.98_s102                        107.3s  acc_a 0.935 acc_b 0.904 reliance +0.032
[cpu] ok     lsb_lr_m0_r0.2_s100                              69.3s  acc_a 0.882 acc_b 0.881 reliance +0.000
[cpu] ok     colour_svm_m2_r0.99_s102                         95.2s  acc_a 0.936 acc_b 0.902 reliance +0.033
[cpu] ok     colour_svm_m2_r1_s102                            81.8s  acc_a 0.936 acc_b 0.902 reliance +0.034
[cpu] ok     lsb_lr_m1_r0.2_s101                              69.3s  acc_a 0.881 acc_b 0.881 reliance -0.000
[cpu] ok     lsb_lr_m1_r0.4_s101                              73.6s  acc_a 0.887 acc_b 0.869 reliance +0.018
[cpu] ok     lsb_lr_m0_r0.4_s100                              77.3s  acc_a 0.884 acc_b 0.873 reliance +0.012
[cpu] ok     lsb_lr_m2_r0.2_s102                              87.8s  acc_a 0.880 acc_b 0.881 reliance -0.001
[cpu] ok     lsb_lr_m2_r0.4_s102                              91.0s  acc_a 0.884 acc_b 0.875 reliance +0.010
[cpu] ok     lsb_lr_m0_r0.6_s100                              81.9s  acc_a 0.900 acc_b 0.848 reliance +0.052
[cpu] ok     lsb_lr_m2_r0.6_s102                              83.9s  acc_a 0.899 acc_b 0.851 reliance +0.048
[cpu] ok     lsb_lr_m0_r0.8_s100                              77.4s  acc_a 0.926 acc_b 0.792 reliance +0.134
[cpu] ok     lsb_lr_m1_r0.6_s101                              88.5s  acc_a 0.901 acc_b 0.851 reliance +0.051
[cpu] ok     lsb_lr_m2_r0.8_s102                              62.5s  acc_a 0.926 acc_b 0.793 reliance +0.134
[cpu] ok     lsb_lr_m0_r0.9_s100                              66.8s  acc_a 0.949 acc_b 0.722 reliance +0.227
[cpu] ok     lsb_lr_m1_r0.8_s101                              76.2s  acc_a 0.923 acc_b 0.792 reliance +0.131
[cpu] ok     lsb_lr_m1_r0.9_s101                              66.9s  acc_a 0.946 acc_b 0.718 reliance +0.229
[cpu] ok     lsb_lr_m0_r0.98_s100                             36.5s  acc_a 0.979 acc_b 0.533 reliance +0.446
[cpu] ok     lsb_lr_m0_r0.95_s100                             55.9s  acc_a 0.966 acc_b 0.637 reliance +0.329
[cpu] ok     lsb_lr_m2_r0.95_s102                             56.9s  acc_a 0.963 acc_b 0.642 reliance +0.321
[cpu] ok     lsb_lr_m1_r0.95_s101                             60.0s  acc_a 0.965 acc_b 0.643 reliance +0.322
[cpu] ok     lsb_lr_m2_r0.9_s102                              66.6s  acc_a 0.948 acc_b 0.733 reliance +0.215
[cpu] ok     lsb_lr_m1_r0.98_s101                             44.6s  acc_a 0.981 acc_b 0.540 reliance +0.441
[cpu] ok     lsb_lr_m0_r1_s100                                10.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r0.98_s102                             45.5s  acc_a 0.980 acc_b 0.540 reliance +0.440
[cpu] ok     lsb_lr_m1_r1_s101                                10.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s102                                10.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.99_s101                             27.9s  acc_a 0.988 acc_b 0.464 reliance +0.524
[cpu] ok     lsb_lr_m0_r0.99_s100                             34.9s  acc_a 0.989 acc_b 0.460 reliance +0.529
[cpu] ok     lsb_lr_m2_r0.99_s102                             31.8s  acc_a 0.987 acc_b 0.458 reliance +0.529
[cpu] ok     lsb_svm_m0_r0.2_s100                             63.8s  acc_a 0.914 acc_b 0.915 reliance -0.001
[cpu] ok     lsb_svm_m0_r0.4_s100                             60.6s  acc_a 0.918 acc_b 0.910 reliance +0.007
[cpu] ok     lsb_svm_m2_r0.2_s102                             61.9s  acc_a 0.929 acc_b 0.930 reliance -0.001
[cpu] ok     lsb_svm_m0_r0.6_s100                             49.3s  acc_a 0.925 acc_b 0.885 reliance +0.041
[cpu] ok     lsb_svm_m2_r0.4_s102                             59.0s  acc_a 0.929 acc_b 0.924 reliance +0.005
[cpu] ok     lsb_svm_m1_r0.2_s101                             70.1s  acc_a 0.934 acc_b 0.935 reliance -0.000
[cpu] ok     lsb_svm_m1_r0.4_s101                             69.2s  acc_a 0.938 acc_b 0.930 reliance +0.009
[cpu] ok     lsb_svm_m1_r0.6_s101                             63.8s  acc_a 0.946 acc_b 0.921 reliance +0.025
[cpu] ok     lsb_svm_m0_r0.8_s100                             43.9s  acc_a 0.941 acc_b 0.823 reliance +0.118
[cpu] ok     lsb_svm_m0_r0.9_s100                             38.9s  acc_a 0.951 acc_b 0.696 reliance +0.255
[cpu] ok     lsb_svm_m2_r0.8_s102                             46.2s  acc_a 0.949 acc_b 0.861 reliance +0.088
[cpu] ok     lsb_svm_m2_r0.9_s102                             38.8s  acc_a 0.959 acc_b 0.776 reliance +0.183
[cpu] ok     lsb_svm_m1_r0.8_s101                             47.9s  acc_a 0.955 acc_b 0.888 reliance +0.067
[cpu] ok     lsb_svm_m1_r0.9_s101                             43.3s  acc_a 0.963 acc_b 0.822 reliance +0.141
[cpu] ok     lsb_svm_m0_r0.95_s100                            36.3s  acc_a 0.962 acc_b 0.498 reliance +0.464
[cpu] ok     lsb_svm_m2_r0.6_s102                             62.1s  acc_a 0.938 acc_b 0.911 reliance +0.027
[cpu] ok     lsb_svm_m0_r0.99_s100                            30.7s  acc_a 0.984 acc_b 0.233 reliance +0.751
[cpu] ok     lsb_svm_m0_r0.98_s100                            33.9s  acc_a 0.975 acc_b 0.286 reliance +0.689
[cpu] ok     lsb_svm_m2_r0.95_s102                            37.7s  acc_a 0.967 acc_b 0.626 reliance +0.341
[cpu] ok     lsb_svm_m2_r0.98_s102                            34.3s  acc_a 0.977 acc_b 0.385 reliance +0.592
[cpu] ok     lsb_svm_m1_r0.95_s101                            40.9s  acc_a 0.972 acc_b 0.731 reliance +0.240
[cpu] ok     lsb_svm_m1_r0.98_s101                            40.9s  acc_a 0.979 acc_b 0.557 reliance +0.422
[cpu] ok     lsb_svm_m1_r0.99_s101                            35.7s  acc_a 0.983 acc_b 0.414 reliance +0.569
[cpu] ok     lsb_svm_m2_r0.99_s102                            33.8s  acc_a 0.985 acc_b 0.284 reliance +0.700
[cpu] ok     lsb_svm_m0_r1_s100                               25.3s  acc_a 0.994 acc_b 0.213 reliance +0.781
[cpu] ok     lsb_svm_m2_r1_s102                               27.1s  acc_a 0.994 acc_b 0.213 reliance +0.781
[cpu] ok     lsb_svm_m1_r1_s101                               31.8s  acc_a 0.991 acc_b 0.222 reliance +0.770
finished in 14.1 min: {'ok': 270}
== summary
# Pilot Stage 2 — reliance vs rho

reliance = acc A − acc B. Mean ± std over seeds (each seed uses a different mapping).

## colour: reliance

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | -0.001 ± 0.000 | 0.001 ± 0.001 | 0.004 ± 0.001 | 0.017 ± 0.002 | 0.034 ± 0.007 | 0.043 ± 0.011 | 0.111 ± 0.031 | 0.214 ± 0.029 | 0.799 ± 0.001 |
| lr | 0.000 ± 0.000 | 0.006 ± 0.001 | 0.015 ± 0.006 | 0.040 ± 0.013 | 0.073 ± 0.023 | 0.113 ± 0.033 | 0.190 ± 0.047 | 0.262 ± 0.055 | 0.779 ± 0.012 |
| mlp | -0.000 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.002 | 0.040 ± 0.002 | 0.074 ± 0.007 | 0.134 ± 0.009 | 0.254 ± 0.008 | 0.343 ± 0.012 | 0.792 ± 0.001 |
| resnet_linear | -0.001 ± 0.002 | 0.010 ± 0.001 | 0.022 ± 0.004 | 0.047 ± 0.001 | 0.083 ± 0.003 | 0.136 ± 0.010 | 0.211 ± 0.003 | 0.303 ± 0.006 | 0.767 ± 0.019 |
| svm | 0.000 ± 0.000 | 0.002 ± 0.001 | 0.011 ± 0.002 | 0.025 ± 0.004 | 0.044 ± 0.013 | 0.069 ± 0.029 | 0.121 ± 0.071 | 0.173 ± 0.113 | 0.401 ± 0.305 |

## colour: acc A / acc B / cue-follow C (means)

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.99 / 0.00 | 0.99 / 0.99 / 0.01 | 0.99 / 0.98 / 0.01 | 0.99 / 0.97 / 0.02 | 0.99 / 0.96 / 0.03 | 0.99 / 0.95 / 0.04 | 1.00 / 0.88 / 0.12 | 1.00 / 0.78 / 0.24 | 1.00 / 0.20 / 0.99 |
| lr | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.02 | 0.97 / 0.95 / 0.03 | 0.98 / 0.94 / 0.05 | 0.98 / 0.91 / 0.08 | 0.99 / 0.88 / 0.13 | 0.99 / 0.80 / 0.22 | 1.00 / 0.73 / 0.32 | 1.00 / 0.22 / 0.98 |
| mlp | 0.97 / 0.97 / 0.01 | 0.97 / 0.96 / 0.01 | 0.97 / 0.96 / 0.02 | 0.97 / 0.93 / 0.05 | 0.98 / 0.91 / 0.08 | 0.99 / 0.85 / 0.14 | 0.99 / 0.74 / 0.28 | 0.99 / 0.65 / 0.39 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.95 / 0.95 / 0.01 | 0.96 / 0.95 / 0.02 | 0.96 / 0.94 / 0.04 | 0.97 / 0.92 / 0.06 | 0.98 / 0.90 / 0.08 | 0.99 / 0.85 / 0.14 | 0.99 / 0.78 / 0.24 | 0.99 / 0.69 / 0.34 | 1.00 / 0.23 / 0.95 |
| svm | 0.95 / 0.95 / 0.01 | 0.95 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.96 / 0.94 / 0.04 | 0.97 / 0.92 / 0.05 | 0.97 / 0.90 / 0.08 | 0.97 / 0.85 / 0.15 | 0.97 / 0.80 / 0.21 | 0.98 / 0.58 / 0.50 |

## lsb: reliance

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | -0.000 ± 0.001 | 0.001 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.003 | 0.024 ± 0.004 | 0.058 ± 0.011 | 0.094 ± 0.026 | 0.148 ± 0.004 | 0.799 ± 0.000 |
| lr | -0.000 ± 0.001 | 0.013 ± 0.004 | 0.050 ± 0.001 | 0.133 ± 0.001 | 0.223 ± 0.006 | 0.324 ± 0.003 | 0.442 ± 0.003 | 0.527 ± 0.002 | 0.800 ± 0.000 |
| mlp | -0.001 ± 0.001 | 0.003 ± 0.001 | 0.012 ± 0.002 | 0.033 ± 0.006 | 0.062 ± 0.003 | 0.115 ± 0.024 | 0.220 ± 0.030 | 0.329 ± 0.026 | 0.793 ± 0.005 |
| resnet_linear | -0.000 ± 0.000 | 0.000 ± 0.000 | 0.003 ± 0.002 | 0.006 ± 0.005 | 0.008 ± 0.007 | 0.011 ± 0.009 | 0.013 ± 0.011 | 0.014 ± 0.013 | 0.016 ± 0.015 |
| svm | -0.001 ± 0.001 | 0.007 ± 0.002 | 0.031 ± 0.007 | 0.091 ± 0.021 | 0.193 ± 0.047 | 0.348 ± 0.091 | 0.568 ± 0.110 | 0.674 ± 0.077 | 0.777 ± 0.005 |

## lsb: acc A / acc B / cue-follow C (means)

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.99 / 0.00 | 0.99 / 0.99 / 0.01 | 0.99 / 0.98 / 0.01 | 0.99 / 0.98 / 0.01 | 0.99 / 0.97 / 0.03 | 0.99 / 0.94 / 0.07 | 1.00 / 0.90 / 0.11 | 1.00 / 0.85 / 0.18 | 1.00 / 0.20 / 1.00 |
| lr | 0.88 / 0.88 / 0.03 | 0.89 / 0.87 / 0.06 | 0.90 / 0.85 / 0.10 | 0.93 / 0.79 / 0.18 | 0.95 / 0.72 / 0.28 | 0.96 / 0.64 / 0.39 | 0.98 / 0.54 / 0.53 | 0.99 / 0.46 / 0.63 | 1.00 / 0.20 / 1.00 |
| mlp | 0.97 / 0.97 / 0.01 | 0.97 / 0.97 / 0.01 | 0.97 / 0.96 / 0.02 | 0.98 / 0.94 / 0.04 | 0.98 / 0.92 / 0.07 | 0.99 / 0.87 / 0.13 | 0.99 / 0.77 / 0.25 | 0.99 / 0.66 / 0.39 | 1.00 / 0.21 / 0.99 |
| resnet_linear | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 |
| svm | 0.93 / 0.93 / 0.02 | 0.93 / 0.92 / 0.03 | 0.94 / 0.91 / 0.06 | 0.95 / 0.86 / 0.13 | 0.96 / 0.76 / 0.25 | 0.97 / 0.62 / 0.45 | 0.98 / 0.41 / 0.73 | 0.98 / 0.31 / 0.85 | 0.99 / 0.22 / 0.97 |

![reliance](reliance_vs_rho.png)
![acc_b](acc_vs_rho.png)
![cue_follow_c](cue_follow_vs_rho.png)

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (800 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 13 | 31.2 | 52.3 | 6.9 |
| cnn | cuda:1 | 12 | 35.3 | 50.8 | 7.9 |
| cnn | cuda:2 | 14 | 28.9 | 47.7 | 6.4 |
| cnn | cuda:3 | 15 | 29.6 | 41.7 | 6.6 |
| lr | cpu | 54 | 59.7 | 104.8 | 13.3 |
| mlp | cuda:0 | 14 | 13.2 | 25.4 | 2.9 |
| mlp | cuda:1 | 12 | 11.0 | 15.6 | 2.5 |
| mlp | cuda:2 | 14 | 11.7 | 26.8 | 2.6 |
| mlp | cuda:3 | 14 | 11.5 | 20.6 | 2.6 |
| resnet_linear | cuda:0 | 13 | 21.7 | 29.3 | 4.8 |
| resnet_linear | cuda:1 | 14 | 23.1 | 39.3 | 5.1 |
| resnet_linear | cuda:2 | 15 | 20.2 | 30.7 | 4.5 |
| resnet_linear | cuda:3 | 12 | 22.1 | 37.2 | 4.9 |
| svm | cpu | 54 | 62.4 | 127.6 | 13.9 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

270 models summarised from `artifacts/pilot/stage2`.

written to results/pilot_stage2
```

</details>

## 2026-10-17 — Pilot hyperparameter check (Mac, no training)

- Reproduced LR/SVM hyperparameters for seeds 100–102 with `sample_hparams` and matched
  them to the Stage 2 results. Colour SVM spread is explained by `gamma_scale` / C / HOG
  size (seed 102: ppc 4, gamma_scale 2.58, C 0.17 → reliance 0.03 at every ρ). LR seeds are
  consistent (LSB LR identical across seeds). Details in progress.md.
- Added the ρ top-up job and summary zoom plot; tested the summary + `show_hparams.py` on
  run folders rebuilt from `results/pilot_stage2/runs.csv` (fake extra ρ) — both work.

## 2026-10-17 00:34 — Pilot stage 2 (job 24487)

- node: gnode059; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: ff23509
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/pilot.py --stage 2 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --rhos 0.995 0.998 0.999 --gpus 0 1 2 3`
- finished: 2026-10-17 01:03, 28 min, exit status 0

<details><summary>full output</summary>

```
== Sat Oct 17 12:34:53 AM IST 2026 on gnode059, GPUs [0 1 2 3], features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
index, name, memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
90 to run (54 GPU, 36 CPU), 0 already done; by kind {'cnn': 18, 'mlp': 18, 'resnet_linear': 18, 'lr': 18, 'svm': 18}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b4 / colour / train: done
  features hog_ppc4_o12_b4 / colour / val: done
  features hog_ppc4_o12_b4 / colour / test_a: done
  features hog_ppc4_o12_b8 / colour / train: done
  features hog_ppc4_o12_b8 / colour / val: done
  features hog_ppc4_o12_b8 / colour / test_a: done
  features hog_ppc4_o9_b8 / colour / train: done
  features hog_ppc4_o9_b8 / colour / val: done
  features hog_ppc4_o9_b8 / colour / test_a: done
  features hog_ppc7_o12_b4 / colour / train: done
  features hog_ppc7_o12_b4 / colour / val: done
  features hog_ppc7_o12_b4 / colour / test_a: done
  features hog_ppc7_o9_b4 / colour / train: done
  features hog_ppc7_o9_b4 / colour / val: done
  features hog_ppc7_o9_b4 / colour / test_a: done
  features resnet18_imagenet_112 / colour / train: done
  features resnet18_imagenet_112 / colour / val: done
  features resnet18_imagenet_112 / colour / test_a: done
  features resnet18_imagenet_112 / lsb / train: done
  features resnet18_imagenet_112 / lsb / val: done
  features resnet18_imagenet_112 / lsb / test_a: done
  features resnet18_imagenet_224 / colour / train: done
  features resnet18_imagenet_224 / colour / val: done
  features resnet18_imagenet_224 / colour / test_a: done
  features resnet18_imagenet_224 / lsb / train: done
  features resnet18_imagenet_224 / lsb / val: done
  features resnet18_imagenet_224 / lsb / test_a: done
[cuda:3] ok     colour_cnn_m1_r0.999_s101                        14.9s  acc_a 0.998 acc_b 0.204 reliance +0.795
[cuda:1] ok     colour_cnn_m1_r0.995_s101                        20.9s  acc_a 0.996 acc_b 0.470 reliance +0.526
[cuda:1] ok     colour_cnn_m1_r0.998_s101                        20.9s  acc_a 0.998 acc_b 0.254 reliance +0.744
[cuda:2] ok     colour_cnn_m0_r0.998_s100                        23.3s  acc_a 0.998 acc_b 0.202 reliance +0.796
[cuda:0] ok     colour_cnn_m0_r0.999_s100                        23.7s  acc_a 0.999 acc_b 0.200 reliance +0.799
[cuda:3] ok     colour_cnn_m2_r0.998_s102                        24.8s  acc_a 0.998 acc_b 0.205 reliance +0.793
[cpu] ok     colour_lr_m1_r0.998_s101                         29.0s  acc_a 0.999 acc_b 0.389 reliance +0.610
[cpu] ok     colour_lr_m1_r0.995_s101                         29.6s  acc_a 0.996 acc_b 0.545 reliance +0.451
[cpu] ok     colour_lr_m1_r0.999_s101                         30.4s  acc_a 0.999 acc_b 0.326 reliance +0.673
[cuda:0] ok     colour_mlp_m0_r0.998_s100                        15.7s  acc_a 0.997 acc_b 0.327 reliance +0.670
[cuda:0] ok     colour_cnn_m0_r0.995_s100                        40.4s  acc_a 0.996 acc_b 0.639 reliance +0.357
[cuda:3] ok     colour_mlp_m1_r0.998_s101                        15.9s  acc_a 0.997 acc_b 0.252 reliance +0.745
[cuda:1] ok     colour_mlp_m0_r0.995_s100                        20.7s  acc_a 0.996 acc_b 0.514 reliance +0.482
[cuda:2] ok     colour_mlp_m2_r0.995_s102                        18.4s  acc_a 0.995 acc_b 0.454 reliance +0.540
[cuda:2] ok     colour_cnn_m2_r0.995_s102                        42.4s  acc_a 0.997 acc_b 0.666 reliance +0.331
[cuda:1] ok     colour_mlp_m1_r0.995_s101                        21.7s  acc_a 0.995 acc_b 0.468 reliance +0.526
[cuda:3] ok     colour_cnn_m2_r0.999_s102                        30.3s  acc_a 0.999 acc_b 0.206 reliance +0.793
[cuda:0] ok     colour_mlp_m2_r0.998_s102                        10.6s  acc_a 0.996 acc_b 0.283 reliance +0.713
[cuda:1] ok     colour_mlp_m2_r0.999_s102                        10.8s  acc_a 0.997 acc_b 0.230 reliance +0.767
[cuda:0] ok     colour_mlp_m0_r0.999_s100                        15.4s  acc_a 0.999 acc_b 0.253 reliance +0.746
[cuda:3] ok     colour_mlp_m1_r0.999_s101                        18.6s  acc_a 0.998 acc_b 0.259 reliance +0.740
[cuda:3] ok     colour_resnet_linear_m0_r0.998_s100              18.5s  acc_a 0.999 acc_b 0.427 reliance +0.572
[cuda:2] ok     colour_resnet_linear_m0_r0.995_s100              24.6s  acc_a 0.997 acc_b 0.614 reliance +0.382
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s102              30.5s  acc_a 0.996 acc_b 0.626 reliance +0.370
[cpu] ok     colour_lr_m0_r0.999_s100                         77.1s  acc_a 0.999 acc_b 0.347 reliance +0.652
[cpu] ok     colour_lr_m0_r0.998_s100                         77.1s  acc_a 0.999 acc_b 0.499 reliance +0.500
[cpu] ok     colour_lr_m0_r0.995_s100                         77.5s  acc_a 0.998 acc_b 0.683 reliance +0.315
[cuda:2] ok     colour_resnet_linear_m1_r0.995_s101              36.2s  acc_a 0.997 acc_b 0.583 reliance +0.414
[cuda:0] ok     colour_resnet_linear_m1_r0.998_s101              29.3s  acc_a 0.998 acc_b 0.263 reliance +0.735
[cuda:0] ok     colour_resnet_linear_m0_r0.999_s100              29.3s  acc_a 0.999 acc_b 0.257 reliance +0.742
[cpu] ok     colour_svm_m0_r0.995_s100                        57.4s  acc_a 0.997 acc_b 0.541 reliance +0.455
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s102              34.7s  acc_a 0.998 acc_b 0.449 reliance +0.550
[cpu] ok     colour_lr_m2_r0.998_s102                         88.6s  acc_a 0.999 acc_b 0.446 reliance +0.553
[cpu] ok     colour_lr_m2_r0.995_s102                         93.1s  acc_a 0.997 acc_b 0.655 reliance +0.341
[cuda:2] ok     lsb_cnn_m0_r0.995_s100                           27.1s  acc_a 0.998 acc_b 0.791 reliance +0.207
[cuda:3] ok     colour_resnet_linear_m1_r0.999_s101              35.7s  acc_a 0.999 acc_b 0.241 reliance +0.758
[cpu] ok     colour_svm_m1_r0.995_s101                        65.1s  acc_a 0.994 acc_b 0.781 reliance +0.214
[cuda:0] ok     lsb_cnn_m0_r0.998_s100                           17.4s  acc_a 0.999 acc_b 0.422 reliance +0.577
[cuda:3] ok     colour_resnet_linear_m2_r0.999_s102              33.9s  acc_a 0.999 acc_b 0.297 reliance +0.702
[cuda:0] ok     lsb_cnn_m1_r0.998_s101                           24.5s  acc_a 0.998 acc_b 0.298 reliance +0.700
[cuda:1] ok     lsb_cnn_m2_r0.998_s102                           27.1s  acc_a 0.998 acc_b 0.493 reliance +0.504
[cuda:0] ok     lsb_cnn_m2_r0.999_s102                           17.9s  acc_a 0.999 acc_b 0.204 reliance +0.795
[cuda:3] ok     lsb_mlp_m0_r0.995_s100                           17.7s  acc_a 0.996 acc_b 0.490 reliance +0.506
[cuda:2] ok     lsb_cnn_m2_r0.995_s102                           38.8s  acc_a 0.997 acc_b 0.734 reliance +0.264
[cuda:1] ok     lsb_cnn_m1_r0.995_s101                           44.5s  acc_a 0.997 acc_b 0.779 reliance +0.219
[cuda:0] ok     lsb_mlp_m1_r0.995_s101                            8.4s  acc_a 0.993 acc_b 0.420 reliance +0.573
[cuda:3] ok     lsb_mlp_m1_r0.998_s101                            7.9s  acc_a 0.997 acc_b 0.283 reliance +0.714
[cuda:0] ok     lsb_mlp_m0_r0.998_s100                            9.6s  acc_a 0.997 acc_b 0.311 reliance +0.686
[cuda:2] ok     lsb_cnn_m0_r0.999_s100                           31.0s  acc_a 0.999 acc_b 0.387 reliance +0.613
[cuda:1] ok     lsb_mlp_m2_r0.995_s102                           11.8s  acc_a 0.996 acc_b 0.505 reliance +0.491
[cpu] ok     colour_lr_m2_r0.999_s102                         99.2s  acc_a 0.999 acc_b 0.302 reliance +0.698
[cuda:1] ok     lsb_mlp_m0_r0.999_s100                           11.7s  acc_a 0.998 acc_b 0.251 reliance +0.747
[cuda:2] ok     lsb_mlp_m2_r0.998_s102                           12.6s  acc_a 0.997 acc_b 0.374 reliance +0.624
[cuda:0] ok     lsb_mlp_m1_r0.999_s101                           12.0s  acc_a 0.997 acc_b 0.245 reliance +0.753
[cuda:3] ok     lsb_cnn_m1_r0.999_s101                           36.2s  acc_a 0.999 acc_b 0.358 reliance +0.641
[cuda:3] ok     lsb_mlp_m2_r0.999_s102                           11.1s  acc_a 0.998 acc_b 0.303 reliance +0.695
[cpu] ok     colour_svm_m0_r0.998_s100                        64.3s  acc_a 0.998 acc_b 0.351 reliance +0.648
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s100                 19.7s  acc_a 0.961 acc_b 0.955 reliance +0.005
[cpu] ok     colour_svm_m1_r0.998_s101                        72.2s  acc_a 0.995 acc_b 0.703 reliance +0.292
[cuda:2] ok     lsb_resnet_linear_m1_r0.995_s101                 26.6s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s100                 22.6s  acc_a 0.960 acc_b 0.955 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m2_r0.995_s102                 30.6s  acc_a 0.968 acc_b 0.943 reliance +0.025
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s102                 27.3s  acc_a 0.968 acc_b 0.943 reliance +0.025
[cpu] ok     colour_svm_m0_r0.999_s100                        69.3s  acc_a 0.999 acc_b 0.259 reliance +0.740
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s101                 28.0s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     colour_svm_m1_r0.999_s101                        64.9s  acc_a 0.995 acc_b 0.682 reliance +0.313
[cuda:3] ok     lsb_resnet_linear_m0_r0.999_s100                 27.3s  acc_a 0.961 acc_b 0.954 reliance +0.008
[cuda:3] ok     lsb_resnet_linear_m1_r0.999_s101                 25.2s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     lsb_lr_m1_r0.998_s101                            14.4s  acc_a 0.998 acc_b 0.285 reliance +0.713
[cpu] ok     lsb_lr_m0_r0.998_s100                            17.6s  acc_a 0.998 acc_b 0.278 reliance +0.719
[cuda:0] ok     lsb_resnet_linear_m2_r0.999_s102                 31.8s  acc_a 0.973 acc_b 0.937 reliance +0.036
[cpu] ok     lsb_lr_m0_r0.995_s100                            48.5s  acc_a 0.995 acc_b 0.370 reliance +0.625
[cpu] ok     lsb_lr_m1_r0.995_s101                            35.9s  acc_a 0.993 acc_b 0.384 reliance +0.610
[cpu] ok     lsb_lr_m2_r0.995_s102                            29.5s  acc_a 0.992 acc_b 0.392 reliance +0.601
[cpu] ok     lsb_lr_m2_r0.998_s102                            13.9s  acc_a 0.997 acc_b 0.281 reliance +0.716
[cpu] ok     lsb_lr_m0_r0.999_s100                            12.7s  acc_a 0.999 acc_b 0.222 reliance +0.777
[cpu] ok     lsb_lr_m1_r0.999_s101                            13.3s  acc_a 0.999 acc_b 0.236 reliance +0.762
[cpu] ok     lsb_lr_m2_r0.999_s102                            13.1s  acc_a 0.999 acc_b 0.231 reliance +0.768
[cpu] ok     lsb_svm_m0_r0.995_s100                           29.8s  acc_a 0.989 acc_b 0.220 reliance +0.769
[cpu] ok     lsb_svm_m0_r0.998_s100                           27.7s  acc_a 0.992 acc_b 0.215 reliance +0.776
[cpu] ok     colour_svm_m2_r0.995_s102                       140.7s  acc_a 0.936 acc_b 0.905 reliance +0.032
[cpu] ok     lsb_svm_m2_r0.995_s102                           30.7s  acc_a 0.989 acc_b 0.234 reliance +0.755
[cpu] ok     lsb_svm_m1_r0.995_s101                           33.8s  acc_a 0.987 acc_b 0.311 reliance +0.676
[cpu] ok     colour_svm_m2_r0.998_s102                       133.2s  acc_a 0.936 acc_b 0.903 reliance +0.033
[cpu] ok     lsb_svm_m1_r0.998_s101                           32.5s  acc_a 0.989 acc_b 0.251 reliance +0.738
[cpu] ok     colour_svm_m2_r0.999_s102                       132.1s  acc_a 0.936 acc_b 0.902 reliance +0.035
[cpu] ok     lsb_svm_m2_r0.998_s102                           29.3s  acc_a 0.992 acc_b 0.220 reliance +0.772
[cpu] ok     lsb_svm_m0_r0.999_s100                           24.2s  acc_a 0.993 acc_b 0.214 reliance +0.779
[cpu] ok     lsb_svm_m2_r0.999_s102                           28.1s  acc_a 0.993 acc_b 0.215 reliance +0.778
[cpu] ok     lsb_svm_m1_r0.999_s101                           32.0s  acc_a 0.990 acc_b 0.241 reliance +0.749
finished in 4.2 min: {'ok': 90}
== summary
# Pilot Stage 2 — reliance vs rho

reliance = acc A − acc B. Mean ± std over seeds (each seed uses a different mapping).

## colour: reliance

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=0.999 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | -0.001 ± 0.000 | 0.001 ± 0.001 | 0.004 ± 0.001 | 0.017 ± 0.002 | 0.034 ± 0.007 | 0.043 ± 0.011 | 0.111 ± 0.031 | 0.214 ± 0.029 | 0.405 ± 0.086 | 0.778 ± 0.024 | 0.796 ± 0.002 | 0.799 ± 0.001 |
| lr | 0.000 ± 0.000 | 0.006 ± 0.001 | 0.015 ± 0.006 | 0.040 ± 0.013 | 0.073 ± 0.023 | 0.113 ± 0.033 | 0.190 ± 0.047 | 0.262 ± 0.055 | 0.369 ± 0.059 | 0.554 ± 0.045 | 0.674 ± 0.019 | 0.779 ± 0.012 |
| mlp | -0.000 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.002 | 0.040 ± 0.002 | 0.074 ± 0.007 | 0.134 ± 0.009 | 0.254 ± 0.008 | 0.343 ± 0.012 | 0.516 ± 0.025 | 0.710 ± 0.031 | 0.751 ± 0.012 | 0.792 ± 0.001 |
| resnet_linear | -0.001 ± 0.002 | 0.010 ± 0.001 | 0.022 ± 0.004 | 0.047 ± 0.001 | 0.083 ± 0.003 | 0.136 ± 0.010 | 0.211 ± 0.003 | 0.303 ± 0.006 | 0.389 ± 0.018 | 0.619 ± 0.083 | 0.734 ± 0.023 | 0.767 ± 0.019 |
| svm | 0.000 ± 0.000 | 0.002 ± 0.001 | 0.011 ± 0.002 | 0.025 ± 0.004 | 0.044 ± 0.013 | 0.069 ± 0.029 | 0.121 ± 0.071 | 0.173 ± 0.113 | 0.234 ± 0.174 | 0.324 ± 0.252 | 0.363 ± 0.290 | 0.401 ± 0.305 |

## colour: acc A / acc B / cue-follow C (means)

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=0.999 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.99 / 0.00 | 0.99 / 0.99 / 0.01 | 0.99 / 0.98 / 0.01 | 0.99 / 0.97 / 0.02 | 0.99 / 0.96 / 0.03 | 0.99 / 0.95 / 0.04 | 1.00 / 0.88 / 0.12 | 1.00 / 0.78 / 0.24 | 1.00 / 0.59 / 0.46 | 1.00 / 0.22 / 0.96 | 1.00 / 0.20 / 0.99 | 1.00 / 0.20 / 0.99 |
| lr | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.02 | 0.97 / 0.95 / 0.03 | 0.98 / 0.94 / 0.05 | 0.98 / 0.91 / 0.08 | 0.99 / 0.88 / 0.13 | 0.99 / 0.80 / 0.22 | 1.00 / 0.73 / 0.32 | 1.00 / 0.63 / 0.45 | 1.00 / 0.44 / 0.69 | 1.00 / 0.33 / 0.84 | 1.00 / 0.22 / 0.98 |
| mlp | 0.97 / 0.97 / 0.01 | 0.97 / 0.96 / 0.01 | 0.97 / 0.96 / 0.02 | 0.97 / 0.93 / 0.05 | 0.98 / 0.91 / 0.08 | 0.99 / 0.85 / 0.14 | 0.99 / 0.74 / 0.28 | 0.99 / 0.65 / 0.39 | 1.00 / 0.48 / 0.59 | 1.00 / 0.29 / 0.85 | 1.00 / 0.25 / 0.90 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.95 / 0.95 / 0.01 | 0.96 / 0.95 / 0.02 | 0.96 / 0.94 / 0.04 | 0.97 / 0.92 / 0.06 | 0.98 / 0.90 / 0.08 | 0.99 / 0.85 / 0.14 | 0.99 / 0.78 / 0.24 | 0.99 / 0.69 / 0.34 | 1.00 / 0.61 / 0.45 | 1.00 / 0.38 / 0.75 | 1.00 / 0.26 / 0.91 | 1.00 / 0.23 / 0.95 |
| svm | 0.95 / 0.95 / 0.01 | 0.95 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.96 / 0.94 / 0.04 | 0.97 / 0.92 / 0.05 | 0.97 / 0.90 / 0.08 | 0.97 / 0.85 / 0.15 | 0.97 / 0.80 / 0.21 | 0.98 / 0.74 / 0.29 | 0.98 / 0.65 / 0.41 | 0.98 / 0.61 / 0.46 | 0.98 / 0.58 / 0.50 |

## lsb: reliance

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=0.999 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | -0.000 ± 0.001 | 0.001 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.003 | 0.024 ± 0.004 | 0.058 ± 0.011 | 0.094 ± 0.026 | 0.148 ± 0.004 | 0.230 ± 0.025 | 0.594 ± 0.081 | 0.683 ± 0.080 | 0.799 ± 0.000 |
| lr | -0.000 ± 0.001 | 0.013 ± 0.004 | 0.050 ± 0.001 | 0.133 ± 0.001 | 0.223 ± 0.006 | 0.324 ± 0.003 | 0.442 ± 0.003 | 0.527 ± 0.002 | 0.612 ± 0.010 | 0.716 ± 0.003 | 0.769 ± 0.006 | 0.800 ± 0.000 |
| mlp | -0.001 ± 0.001 | 0.003 ± 0.001 | 0.012 ± 0.002 | 0.033 ± 0.006 | 0.062 ± 0.003 | 0.115 ± 0.024 | 0.220 ± 0.030 | 0.329 ± 0.026 | 0.523 ± 0.036 | 0.675 ± 0.038 | 0.732 ± 0.026 | 0.793 ± 0.005 |
| resnet_linear | -0.000 ± 0.000 | 0.000 ± 0.000 | 0.003 ± 0.002 | 0.006 ± 0.005 | 0.008 ± 0.007 | 0.011 ± 0.009 | 0.013 ± 0.011 | 0.014 ± 0.013 | 0.011 ± 0.009 | 0.012 ± 0.010 | 0.016 ± 0.014 | 0.016 ± 0.015 |
| svm | -0.001 ± 0.001 | 0.007 ± 0.002 | 0.031 ± 0.007 | 0.091 ± 0.021 | 0.193 ± 0.047 | 0.348 ± 0.091 | 0.568 ± 0.110 | 0.674 ± 0.077 | 0.733 ± 0.041 | 0.762 ± 0.017 | 0.769 ± 0.014 | 0.777 ± 0.005 |

## lsb: acc A / acc B / cue-follow C (means)

| Target | ρ=0.2 | ρ=0.4 | ρ=0.6 | ρ=0.8 | ρ=0.9 | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=0.999 | ρ=1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.99 / 0.00 | 0.99 / 0.99 / 0.01 | 0.99 / 0.98 / 0.01 | 0.99 / 0.98 / 0.01 | 0.99 / 0.97 / 0.03 | 0.99 / 0.94 / 0.07 | 1.00 / 0.90 / 0.11 | 1.00 / 0.85 / 0.18 | 1.00 / 0.77 / 0.28 | 1.00 / 0.40 / 0.74 | 1.00 / 0.32 / 0.85 | 1.00 / 0.20 / 1.00 |
| lr | 0.88 / 0.88 / 0.03 | 0.89 / 0.87 / 0.06 | 0.90 / 0.85 / 0.10 | 0.93 / 0.79 / 0.18 | 0.95 / 0.72 / 0.28 | 0.96 / 0.64 / 0.39 | 0.98 / 0.54 / 0.53 | 0.99 / 0.46 / 0.63 | 0.99 / 0.38 / 0.74 | 1.00 / 0.28 / 0.88 | 1.00 / 0.23 / 0.96 | 1.00 / 0.20 / 1.00 |
| mlp | 0.97 / 0.97 / 0.01 | 0.97 / 0.97 / 0.01 | 0.97 / 0.96 / 0.02 | 0.98 / 0.94 / 0.04 | 0.98 / 0.92 / 0.07 | 0.99 / 0.87 / 0.13 | 0.99 / 0.77 / 0.25 | 0.99 / 0.66 / 0.39 | 0.99 / 0.47 / 0.63 | 1.00 / 0.32 / 0.83 | 1.00 / 0.27 / 0.91 | 1.00 / 0.21 / 0.99 |
| resnet_linear | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.96 / 0.01 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 |
| svm | 0.93 / 0.93 / 0.02 | 0.93 / 0.92 / 0.03 | 0.94 / 0.91 / 0.06 | 0.95 / 0.86 / 0.13 | 0.96 / 0.76 / 0.25 | 0.97 / 0.62 / 0.45 | 0.98 / 0.41 / 0.73 | 0.98 / 0.31 / 0.85 | 0.99 / 0.25 / 0.92 | 0.99 / 0.23 / 0.96 | 0.99 / 0.22 / 0.96 | 0.99 / 0.22 / 0.97 |

![reliance](reliance_vs_rho.png)
![acc_b](acc_vs_rho.png)
![cue_follow_c](cue_follow_vs_rho.png)
![reliance zoom](reliance_vs_rho_zoom.png)

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (800 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 18 | 29.4 | 52.3 | 6.5 |
| cnn | cuda:1 | 16 | 33.6 | 50.8 | 7.5 |
| cnn | cuda:2 | 19 | 29.8 | 47.7 | 6.6 |
| cnn | cuda:3 | 19 | 28.9 | 41.7 | 6.4 |
| lr | cpu | 72 | 55.9 | 104.8 | 12.4 |
| mlp | cuda:0 | 20 | 12.8 | 25.4 | 2.8 |
| mlp | cuda:1 | 17 | 12.3 | 21.7 | 2.7 |
| mlp | cuda:2 | 16 | 12.1 | 26.8 | 2.7 |
| mlp | cuda:3 | 19 | 12.2 | 20.6 | 2.7 |
| resnet_linear | cuda:0 | 18 | 23.3 | 31.8 | 5.2 |
| resnet_linear | cuda:1 | 18 | 24.5 | 39.3 | 5.4 |
| resnet_linear | cuda:2 | 19 | 22.0 | 36.2 | 4.9 |
| resnet_linear | cuda:3 | 17 | 23.9 | 37.2 | 5.3 |
| svm | cpu | 72 | 61.6 | 140.7 | 13.7 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

360 models summarised from `artifacts/pilot/stage2`.

written to results/pilot_stage2
```

</details>

## 2026-10-17 — Analysis of the ρ top-up (Mac, no training)

- Read `results/pilot_stage2/` after job 24487 (360 Stage 2 models in total).
- Scored all 5-value grids from tested ρ ≥ 0.8 by evenness of the reliance distribution
  (normalised entropy over 8 bins of 0.1, LSB ResNet excluded):

```
evenness colour lsb  grid                               counts per bin 0-0.1 .. 0.7-0.8
0.986 0.941 0.989  (0.95, 0.98, 0.99, 0.995, 0.998)  [19, 21, 22, 19, 11, 15, 11, 17]
0.976 0.926 0.982  (0.95, 0.98, 0.99, 0.995, 0.999)  [19, 21, 21, 20, 10, 10, 11, 23]
0.971 0.920 0.963  (0.9, 0.98, 0.99, 0.995, 0.998)   [28, 14, 25, 15, 10, 15, 11, 17]
0.962 0.905 0.957  (0.9, 0.98, 0.99, 0.995, 0.999)   [28, 14, 24, 16, 9, 10, 11, 23]
0.896              (0.9, 0.95, 0.98, 0.99, 0.995)    [38, 24, 25, 19, 10, 10, 5, 4]
0.861              (0.9, 0.95, 0.98, 0.99, 1.0)      [38, 24, 21, 14, 5, 5, 1, 27]
```

- Recommendation recorded in progress.md / README: {0.95, 0.98, 0.99, 0.995, 0.998}.

## 2026-10-17 — Detector code + local end-to-end trial (Mac)

- Wrote zoo spec list (`zoo/zoo.py`, every seed × every mapping), `scripts/zoo.py`,
  `slurm/zoo.sbatch`, probes/descriptors (`probes/`), detector (`detector/meta.py`),
  `scripts/detect.py`, `slurm/stage3.sbatch`. `scripts/zoo.py --seeds 0 1 2 3 --dry-run`:
  960 specs (576 GPU / 384 CPU).
- Trial on real MNIST: tiny zoo (LSB, LR only, seeds 0–3, all mappings, ρ 0.99 + 1.0 = 32
  models, ~1 min) → `detect.py --k 16` end-to-end OK (4.5 min single-process; LR mapping
  acc 0.81 on noise probes, 1.00 on cued probes — tiny sample, not a result).
- Bugs found and fixed:
  1. `LRTarget.predict_log_proba` used sklearn's log(predict_proba) → −inf on confident
     inputs (noise probes). Now log-softmax of the decision function.
  2. MLP detector head (early stopping, alpha 0.01) badly underfit: synthetic Spearman 0.18
     vs ridge 0.89. Now no early stopping, standardised target, alpha + hidden size tuned by
     inner leave-one-seed-out CV (alpha ∈ 1e-3…10, hidden ∈ 64/128/256).
  3. Entropy-control R² ≈ −1e54: StandardScaler blew up near-constant features (entropy ~1e-30).
     Now a floored scaler (min scale 1e-3) and reliance predictions clipped to the training range.
- Mac-sandbox note: joblib's parallel workers are blocked here (`sysconf` PermissionError);
  on Ada `--jobs` uses all job CPUs.
- Tests: 85 passed.

## 2026-10-17 18:45 — Zoo, seeds 0 1 2 3 (job 25384)

- node: gnode056; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 0f67996
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/zoo.py --seeds 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --gpus 0 1 2 3`
- finished: 2026-10-17 19:39, 53 min, exit status 0

<details><summary>full output</summary>

```
== Sat Oct 17 06:45:51 PM IST 2026 on gnode056, GPUs [0 1 2 3], features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
index, name, memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
960 to run (576 GPU, 384 CPU), 0 already done; by kind {'cnn': 192, 'mlp': 192, 'resnet_linear': 192, 'lr': 192, 'svm': 192}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b8 / colour / train: done
  features hog_ppc4_o12_b8 / colour / val: done
  features hog_ppc4_o12_b8 / colour / test_a: done
  features hog_ppc4_o9_b8 / colour / train: done
  features hog_ppc4_o9_b8 / colour / val: done
  features hog_ppc4_o9_b8 / colour / test_a: done
  features hog_ppc7_o12_b8 / colour / train: done
  features hog_ppc7_o12_b8 / colour / val: done
  features hog_ppc7_o12_b8 / colour / test_a: done
  features hog_ppc7_o9_b8 / colour / train: done
  features hog_ppc7_o9_b8 / colour / val: done
  features hog_ppc7_o9_b8 / colour / test_a: done
  features resnet18_imagenet_112 / colour / train: done
  features resnet18_imagenet_112 / colour / val: done
  features resnet18_imagenet_112 / colour / test_a: done
  features resnet18_imagenet_224 / colour / train: done
  features resnet18_imagenet_224 / colour / val: done
  features resnet18_imagenet_224 / colour / test_a: done
  features resnet18_imagenet_224 / lsb / train: done
  features resnet18_imagenet_224 / lsb / val: done
  features resnet18_imagenet_224 / lsb / test_a: done
[cuda:3] ok     colour_cnn_m0_r0.95_s2                           19.1s  acc_a 0.994 acc_b 0.933 reliance +0.061
[cuda:1] ok     colour_cnn_m0_r0.98_s3                           23.0s  acc_a 0.995 acc_b 0.867 reliance +0.128
[cuda:2] ok     colour_cnn_m0_r0.98_s2                           23.5s  acc_a 0.994 acc_b 0.915 reliance +0.080
[cuda:0] ok     colour_cnn_m0_r0.95_s3                           25.4s  acc_a 0.992 acc_b 0.909 reliance +0.083
[cpu] ok     colour_lr_m0_r0.95_s3                            28.3s  acc_a 0.986 acc_b 0.849 reliance +0.137
[cpu] ok     colour_lr_m0_r0.98_s3                            28.5s  acc_a 0.991 acc_b 0.767 reliance +0.224
[cpu] ok     colour_lr_m0_r0.98_s1                            28.9s  acc_a 0.991 acc_b 0.751 reliance +0.240
[cpu] ok     colour_lr_m0_r0.98_s0                            29.7s  acc_a 0.991 acc_b 0.773 reliance +0.219
[cuda:2] ok     colour_cnn_m0_r0.98_s0                           29.9s  acc_a 0.995 acc_b 0.905 reliance +0.090
[cpu] ok     colour_lr_m0_r0.95_s1                            32.0s  acc_a 0.988 acc_b 0.837 reliance +0.150
[cpu] ok     colour_lr_m0_r0.95_s0                            34.0s  acc_a 0.986 acc_b 0.849 reliance +0.138
[cuda:2] ok     colour_cnn_m0_r0.99_s2                           13.8s  acc_a 0.995 acc_b 0.781 reliance +0.214
[cuda:1] ok     colour_cnn_m0_r0.95_s0                           38.5s  acc_a 0.996 acc_b 0.957 reliance +0.039
[cuda:3] ok     colour_cnn_m0_r0.99_s0                           23.7s  acc_a 0.997 acc_b 0.840 reliance +0.157
[cuda:2] ok     colour_cnn_m0_r0.995_s0                          14.4s  acc_a 0.996 acc_b 0.463 reliance +0.533
[cuda:3] ok     colour_cnn_m0_r0.95_s1                           46.3s  acc_a 0.996 acc_b 0.942 reliance +0.054
[cuda:0] ok     colour_cnn_m0_r0.99_s3                           24.2s  acc_a 0.997 acc_b 0.839 reliance +0.157
[cuda:1] ok     colour_cnn_m0_r0.995_s2                          11.6s  acc_a 0.997 acc_b 0.517 reliance +0.479
[cuda:0] ok     colour_cnn_m0_r0.98_s1                           50.6s  acc_a 0.998 acc_b 0.912 reliance +0.085
[cpu] ok     colour_lr_m0_r0.99_s0                            23.9s  acc_a 0.993 acc_b 0.686 reliance +0.307
[cpu] ok     colour_lr_m0_r0.99_s3                            22.4s  acc_a 0.994 acc_b 0.694 reliance +0.300
[cpu] ok     colour_lr_m0_r0.98_s2                            52.9s  acc_a 0.993 acc_b 0.852 reliance +0.141
[cpu] ok     colour_lr_m0_r0.99_s1                            25.1s  acc_a 0.995 acc_b 0.678 reliance +0.317
[cuda:1] ok     colour_cnn_m0_r0.99_s1                           30.6s  acc_a 0.998 acc_b 0.819 reliance +0.179
[cpu] ok     colour_lr_m0_r0.995_s0                           22.2s  acc_a 0.996 acc_b 0.605 reliance +0.391
[cpu] ok     colour_lr_m0_r0.995_s1                           21.1s  acc_a 0.996 acc_b 0.569 reliance +0.427
[cuda:0] ok     colour_cnn_m0_r0.998_s2                           5.8s  acc_a 0.998 acc_b 0.214 reliance +0.784
[cpu] ok     colour_lr_m0_r0.95_s2                            55.3s  acc_a 0.988 acc_b 0.895 reliance +0.093
[cuda:3] ok     colour_cnn_m0_r0.998_s1                          14.1s  acc_a 0.997 acc_b 0.205 reliance +0.792
[cuda:2] ok     colour_cnn_m0_r0.995_s1                          25.6s  acc_a 0.996 acc_b 0.666 reliance +0.330
[cuda:3] ok     colour_cnn_m0_r0.995_s3                          20.4s  acc_a 0.997 acc_b 0.550 reliance +0.446
[cuda:2] ok     colour_cnn_m0_r0.998_s0                          19.7s  acc_a 0.998 acc_b 0.333 reliance +0.665
[cuda:0] ok     colour_cnn_m0_r1_s0                              14.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m0_r1_s2                              10.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m0_r0.998_s3                          17.2s  acc_a 0.998 acc_b 0.203 reliance +0.794
[cuda:1] ok     colour_cnn_m0_r1_s1                              13.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.995_s3                           25.0s  acc_a 0.996 acc_b 0.568 reliance +0.428
[cpu] ok     colour_lr_m0_r0.99_s2                            48.3s  acc_a 0.994 acc_b 0.781 reliance +0.213
[cuda:2] ok     colour_cnn_m1_r0.95_s2                           17.0s  acc_a 0.993 acc_b 0.907 reliance +0.086
[cpu] ok     colour_lr_m0_r0.998_s0                           28.5s  acc_a 0.998 acc_b 0.463 reliance +0.536
[cpu] ok     colour_lr_m0_r0.998_s1                           27.9s  acc_a 0.999 acc_b 0.424 reliance +0.575
[cuda:1] ok     colour_cnn_m1_r0.98_s2                           14.6s  acc_a 0.994 acc_b 0.829 reliance +0.165
[cuda:3] ok     colour_cnn_m0_r1_s3                              22.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m1_r0.95_s0                           23.0s  acc_a 0.988 acc_b 0.887 reliance +0.100
[cpu] ok     colour_lr_m0_r1_s0                               32.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.998_s3                           34.2s  acc_a 0.998 acc_b 0.475 reliance +0.523
[cuda:3] ok     colour_cnn_m1_r0.95_s1                           27.5s  acc_a 0.994 acc_b 0.932 reliance +0.062
[cuda:0] ok     colour_cnn_m1_r0.98_s0                           26.5s  acc_a 0.996 acc_b 0.871 reliance +0.125
[cuda:1] ok     colour_cnn_m1_r0.98_s1                           26.9s  acc_a 0.995 acc_b 0.866 reliance +0.129
[cpu] ok     colour_lr_m0_r1_s1                               21.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     colour_cnn_m1_r0.95_s3                           37.9s  acc_a 0.994 acc_b 0.944 reliance +0.050
[cuda:2] ok     colour_cnn_m1_r0.99_s2                           18.8s  acc_a 0.997 acc_b 0.796 reliance +0.201
[cuda:3] ok     colour_cnn_m1_r0.99_s1                           24.9s  acc_a 0.996 acc_b 0.779 reliance +0.217
[cuda:2] ok     colour_cnn_m1_r0.98_s3                           28.0s  acc_a 0.996 acc_b 0.862 reliance +0.133
[cpu] ok     colour_lr_m0_r1_s3                               27.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.995_s2                           57.6s  acc_a 0.997 acc_b 0.635 reliance +0.361
[cuda:1] ok     colour_cnn_m1_r0.99_s0                           28.3s  acc_a 0.995 acc_b 0.825 reliance +0.169
[cpu] ok     colour_lr_m1_r0.95_s0                            35.1s  acc_a 0.986 acc_b 0.847 reliance +0.139
[cpu] ok     colour_lr_m1_r0.95_s1                            34.7s  acc_a 0.986 acc_b 0.832 reliance +0.154
[cuda:1] ok     colour_cnn_m1_r0.998_s2                          13.1s  acc_a 0.997 acc_b 0.245 reliance +0.753
[cpu] ok     colour_lr_m0_r1_s2                               46.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m1_r0.99_s3                           33.0s  acc_a 0.997 acc_b 0.833 reliance +0.164
[cuda:0] ok     colour_cnn_m1_r0.995_s2                          20.4s  acc_a 0.996 acc_b 0.631 reliance +0.365
[cpu] ok     colour_lr_m0_r0.998_s2                           69.7s  acc_a 0.999 acc_b 0.390 reliance +0.609
[cuda:1] ok     colour_cnn_m1_r0.995_s1                          30.3s  acc_a 0.997 acc_b 0.632 reliance +0.366
[cuda:3] ok     colour_cnn_m1_r1_s0                              12.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m1_r0.998_s0                          29.0s  acc_a 0.998 acc_b 0.373 reliance +0.625
[cuda:1] ok     colour_cnn_m1_r1_s2                              12.6s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     colour_cnn_m1_r0.998_s1                          28.1s  acc_a 0.998 acc_b 0.299 reliance +0.699
[cuda:0] ok     colour_cnn_m1_r1_s1                              13.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m1_r0.995_s3                          33.2s  acc_a 0.996 acc_b 0.693 reliance +0.303
[cpu] ok     colour_lr_m1_r0.95_s3                            40.4s  acc_a 0.986 acc_b 0.844 reliance +0.143
[cuda:0] ok     colour_cnn_m1_r0.995_s0                          49.7s  acc_a 0.997 acc_b 0.688 reliance +0.309
[cuda:1] ok     colour_cnn_m1_r0.998_s3                          20.3s  acc_a 0.998 acc_b 0.291 reliance +0.707
[cpu] ok     colour_lr_m1_r0.98_s1                            34.5s  acc_a 0.992 acc_b 0.743 reliance +0.248
[cpu] ok     colour_lr_m1_r0.98_s0                            42.4s  acc_a 0.991 acc_b 0.771 reliance +0.220
[cuda:3] ok     colour_cnn_m1_r1_s3                              17.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r0.95_s3                           20.5s  acc_a 0.993 acc_b 0.916 reliance +0.077
[cuda:2] ok     colour_cnn_m2_r0.95_s2                           21.6s  acc_a 0.993 acc_b 0.927 reliance +0.066
[cpu] ok     colour_lr_m1_r0.98_s3                            36.5s  acc_a 0.992 acc_b 0.764 reliance +0.228
[cpu] ok     colour_lr_m1_r0.99_s0                            36.0s  acc_a 0.994 acc_b 0.685 reliance +0.309
[cpu] ok     colour_lr_m1_r0.99_s1                            36.3s  acc_a 0.995 acc_b 0.673 reliance +0.321
[cuda:3] ok     colour_cnn_m2_r0.95_s0                           23.7s  acc_a 0.994 acc_b 0.946 reliance +0.048
[cuda:2] ok     colour_cnn_m2_r0.98_s0                           22.6s  acc_a 0.995 acc_b 0.888 reliance +0.107
[cuda:1] ok     colour_cnn_m2_r0.98_s2                           16.9s  acc_a 0.993 acc_b 0.855 reliance +0.138
[cpu] ok     colour_lr_m1_r0.95_s2                            79.4s  acc_a 0.987 acc_b 0.885 reliance +0.102
[cuda:0] ok     colour_cnn_m2_r0.98_s1                           37.3s  acc_a 0.995 acc_b 0.857 reliance +0.138
[cpu] ok     colour_lr_m1_r0.99_s3                            34.6s  acc_a 0.996 acc_b 0.679 reliance +0.316
[cuda:3] ok     colour_cnn_m2_r0.98_s3                           29.6s  acc_a 0.996 acc_b 0.884 reliance +0.112
[cuda:1] ok     colour_cnn_m2_r0.995_s0                          23.2s  acc_a 0.996 acc_b 0.506 reliance +0.489
[cpu] ok     colour_lr_m1_r0.995_s0                           33.1s  acc_a 0.996 acc_b 0.596 reliance +0.400
[cuda:3] ok     colour_cnn_m2_r0.99_s2                           25.6s  acc_a 0.996 acc_b 0.810 reliance +0.186
[cuda:1] ok     colour_cnn_m2_r0.95_s1                           50.1s  acc_a 0.997 acc_b 0.953 reliance +0.043
[cpu] ok     colour_lr_m1_r0.995_s1                           28.5s  acc_a 0.997 acc_b 0.553 reliance +0.444
[cuda:2] ok     colour_cnn_m2_r0.99_s1                           30.4s  acc_a 0.997 acc_b 0.761 reliance +0.236
[cuda:0] ok     colour_cnn_m2_r0.99_s0                           32.2s  acc_a 0.997 acc_b 0.844 reliance +0.153
[cuda:3] ok     colour_cnn_m2_r0.995_s2                           9.8s  acc_a 0.994 acc_b 0.437 reliance +0.557
[cpu] ok     colour_lr_m1_r0.98_s2                            77.9s  acc_a 0.992 acc_b 0.846 reliance +0.146
[cuda:3] ok     colour_cnn_m2_r0.998_s0                          11.3s  acc_a 0.998 acc_b 0.238 reliance +0.760
[cuda:2] ok     colour_cnn_m2_r0.998_s2                           9.9s  acc_a 0.998 acc_b 0.205 reliance +0.792
[cpu] ok     colour_lr_m1_r0.995_s3                           39.4s  acc_a 0.996 acc_b 0.588 reliance +0.407
[cpu] ok     colour_lr_m1_r0.998_s1                           20.6s  acc_a 0.998 acc_b 0.425 reliance +0.574
[cpu] ok     colour_lr_m1_r0.998_s0                           31.1s  acc_a 0.998 acc_b 0.478 reliance +0.520
[cuda:1] ok     colour_cnn_m2_r0.998_s1                          15.1s  acc_a 0.998 acc_b 0.201 reliance +0.797
[cuda:2] ok     colour_cnn_m2_r0.99_s3                           42.3s  acc_a 0.996 acc_b 0.765 reliance +0.231
[cuda:2] ok     colour_cnn_m2_r1_s2                               6.7s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m1_r0.99_s2                            66.4s  acc_a 0.994 acc_b 0.771 reliance +0.223
[cuda:3] ok     colour_cnn_m2_r1_s0                              14.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r0.998_s3                          18.4s  acc_a 0.998 acc_b 0.202 reliance +0.796
[cpu] ok     colour_lr_m1_r0.995_s2                           49.1s  acc_a 0.996 acc_b 0.648 reliance +0.348
[cuda:3] ok     colour_cnn_m2_r1_s1                              13.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.998_s3                           23.3s  acc_a 0.998 acc_b 0.466 reliance +0.532
[cuda:3] ok     colour_cnn_m3_r0.95_s2                            9.4s  acc_a 0.989 acc_b 0.890 reliance +0.099
[cpu] ok     colour_lr_m1_r1_s0                               24.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s1                               22.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s3                               23.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r0.995_s1                          46.4s  acc_a 0.998 acc_b 0.763 reliance +0.235
[cuda:1] ok     colour_cnn_m2_r0.995_s3                          42.6s  acc_a 0.998 acc_b 0.696 reliance +0.301
[cuda:1] ok     colour_cnn_m2_r1_s3                              25.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m3_r0.95_s3                           19.8s  acc_a 0.993 acc_b 0.917 reliance +0.076
[cuda:2] ok     colour_cnn_m3_r0.95_s0                           28.4s  acc_a 0.993 acc_b 0.946 reliance +0.047
[cpu] ok     colour_lr_m1_r0.998_s2                           47.4s  acc_a 0.998 acc_b 0.411 reliance +0.587
[cpu] ok     colour_lr_m2_r0.95_s0                            29.0s  acc_a 0.987 acc_b 0.852 reliance +0.135
[cpu] ok     colour_lr_m2_r0.95_s1                            26.9s  acc_a 0.986 acc_b 0.836 reliance +0.149
[cuda:2] ok     colour_cnn_m3_r0.95_s1                           30.0s  acc_a 0.995 acc_b 0.947 reliance +0.048
[cpu] ok     colour_lr_m1_r1_s2                               45.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m3_r0.98_s2                           21.5s  acc_a 0.994 acc_b 0.881 reliance +0.113
[cuda:2] ok     colour_cnn_m3_r0.99_s2                           17.5s  acc_a 0.996 acc_b 0.806 reliance +0.190
[cpu] ok     colour_lr_m2_r0.95_s3                            29.5s  acc_a 0.988 acc_b 0.843 reliance +0.145
[cuda:3] ok     colour_cnn_m3_r0.98_s0                           37.9s  acc_a 0.996 acc_b 0.899 reliance +0.097
[cuda:1] ok     colour_cnn_m3_r0.98_s3                           23.0s  acc_a 0.996 acc_b 0.873 reliance +0.123
[cpu] ok     colour_lr_m2_r0.98_s0                            27.7s  acc_a 0.991 acc_b 0.758 reliance +0.233
[cpu] ok     colour_lr_m2_r0.98_s1                            28.7s  acc_a 0.992 acc_b 0.753 reliance +0.239
[cuda:1] ok     colour_cnn_m3_r0.99_s0                           25.9s  acc_a 0.996 acc_b 0.816 reliance +0.180
[cuda:0] ok     colour_cnn_m3_r0.99_s1                           25.5s  acc_a 0.997 acc_b 0.770 reliance +0.227
[cuda:3] ok     colour_cnn_m3_r0.98_s1                           39.9s  acc_a 0.996 acc_b 0.894 reliance +0.102
[cpu] ok     colour_lr_m2_r0.98_s3                            23.5s  acc_a 0.993 acc_b 0.772 reliance +0.221
[cpu] ok     colour_lr_m2_r0.99_s0                            24.1s  acc_a 0.993 acc_b 0.701 reliance +0.291
[cuda:3] ok     colour_cnn_m3_r0.995_s2                          13.9s  acc_a 0.997 acc_b 0.610 reliance +0.387
[cuda:3] ok     colour_cnn_m3_r0.998_s2                           7.5s  acc_a 0.998 acc_b 0.209 reliance +0.788
[cuda:1] ok     colour_cnn_m3_r0.998_s0                          11.3s  acc_a 0.998 acc_b 0.227 reliance +0.771
[cpu] ok     colour_lr_m2_r0.99_s1                            23.2s  acc_a 0.996 acc_b 0.674 reliance +0.322
[cpu] ok     colour_lr_m2_r0.95_s2                            57.9s  acc_a 0.986 acc_b 0.885 reliance +0.101
[cpu] ok     colour_lr_m2_r0.99_s3                            22.1s  acc_a 0.995 acc_b 0.678 reliance +0.317
[cuda:0] ok     colour_cnn_m3_r0.998_s1                          20.6s  acc_a 0.998 acc_b 0.210 reliance +0.788
[cpu] ok     colour_lr_m2_r0.995_s0                           22.2s  acc_a 0.996 acc_b 0.601 reliance +0.396
[cpu] ok     colour_lr_m2_r0.995_s1                           18.1s  acc_a 0.997 acc_b 0.572 reliance +0.425
[cuda:3] ok     colour_cnn_m3_r1_s0                              12.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m3_r0.998_s3                          15.3s  acc_a 0.998 acc_b 0.214 reliance +0.784
[cuda:0] ok     colour_cnn_m3_r0.995_s0                          31.9s  acc_a 0.997 acc_b 0.612 reliance +0.385
[cuda:1] ok     colour_cnn_m3_r1_s1                              14.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m3_r1_s2                               5.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m2_r0.98_s2                            48.3s  acc_a 0.993 acc_b 0.839 reliance +0.154
[cuda:1] ok     colour_cnn_m3_r0.995_s3                          31.3s  acc_a 0.998 acc_b 0.696 reliance +0.302
[cuda:2] ok     colour_cnn_m3_r0.99_s3                           47.1s  acc_a 0.998 acc_b 0.850 reliance +0.148
[cuda:2] ok     colour_cnn_m3_r0.995_s1                          36.9s  acc_a 0.995 acc_b 0.634 reliance +0.361
[cpu] ok     colour_lr_m2_r0.995_s3                           19.3s  acc_a 0.996 acc_b 0.597 reliance +0.399
[cuda:3] ok     colour_mlp_m0_r0.95_s0                            9.9s  acc_a 0.986 acc_b 0.872 reliance +0.114
[cuda:1] ok     colour_mlp_m0_r0.95_s2                            8.7s  acc_a 0.985 acc_b 0.866 reliance +0.119
[cuda:0] ok     colour_mlp_m0_r0.95_s1                            9.4s  acc_a 0.988 acc_b 0.865 reliance +0.123
[cpu] ok     colour_lr_m2_r0.998_s0                           19.1s  acc_a 0.998 acc_b 0.454 reliance +0.545
[cuda:3] ok     colour_cnn_m3_r1_s3                              14.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_mlp_m0_r0.95_s3                           11.2s  acc_a 0.986 acc_b 0.846 reliance +0.140
[cuda:1] ok     colour_mlp_m0_r0.98_s0                           11.0s  acc_a 0.991 acc_b 0.733 reliance +0.258
[cuda:2] ok     colour_mlp_m0_r0.98_s1                            9.3s  acc_a 0.992 acc_b 0.748 reliance +0.243
[cpu] ok     colour_lr_m2_r0.998_s1                           20.2s  acc_a 0.998 acc_b 0.416 reliance +0.582
[cuda:3] ok     colour_mlp_m0_r0.98_s3                            7.0s  acc_a 0.989 acc_b 0.712 reliance +0.276
[cpu] ok     colour_lr_m2_r0.99_s2                            46.3s  acc_a 0.995 acc_b 0.787 reliance +0.208
[cpu] ok     colour_lr_m2_r0.998_s3                           19.0s  acc_a 0.998 acc_b 0.455 reliance +0.543
[cuda:0] ok     colour_mlp_m0_r0.99_s1                            7.5s  acc_a 0.993 acc_b 0.631 reliance +0.362
[cuda:1] ok     colour_mlp_m0_r0.99_s0                            8.0s  acc_a 0.992 acc_b 0.542 reliance +0.450
[cuda:1] ok     colour_mlp_m0_r0.995_s0                           6.0s  acc_a 0.995 acc_b 0.370 reliance +0.625
[cuda:2] ok     colour_mlp_m0_r0.98_s2                           12.5s  acc_a 0.990 acc_b 0.780 reliance +0.210
[cuda:2] ok     colour_mlp_m0_r0.995_s1                           7.0s  acc_a 0.995 acc_b 0.469 reliance +0.526
[cpu] ok     colour_lr_m2_r1_s0                               19.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m2_r0.995_s2                           41.7s  acc_a 0.996 acc_b 0.669 reliance +0.327
[cuda:1] ok     colour_mlp_m0_r0.998_s1                           4.8s  acc_a 0.997 acc_b 0.291 reliance +0.706
[cuda:0] ok     colour_mlp_m0_r0.995_s3                           6.9s  acc_a 0.995 acc_b 0.422 reliance +0.573
[cuda:1] ok     colour_mlp_m0_r0.998_s0                           7.1s  acc_a 0.997 acc_b 0.290 reliance +0.707
[cuda:3] ok     colour_mlp_m0_r0.99_s2                           12.7s  acc_a 0.994 acc_b 0.636 reliance +0.358
[cuda:2] ok     colour_mlp_m0_r0.998_s2                           5.5s  acc_a 0.997 acc_b 0.263 reliance +0.734
[cuda:3] ok     colour_mlp_m0_r0.995_s2                           8.8s  acc_a 0.995 acc_b 0.458 reliance +0.538
[cuda:2] ok     colour_mlp_m0_r0.998_s3                           6.8s  acc_a 0.997 acc_b 0.260 reliance +0.738
[cuda:0] ok     colour_mlp_m0_r0.99_s3                           14.8s  acc_a 0.993 acc_b 0.677 reliance +0.316
[cpu] ok     colour_lr_m2_r1_s1                               20.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_mlp_m0_r1_s1                               6.5s  acc_a 1.000 acc_b 0.238 reliance +0.762
[cuda:1] ok     colour_mlp_m0_r1_s0                               7.8s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:1] ok     colour_mlp_m0_r1_s2                               9.2s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_lr_m2_r1_s3                               22.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_mlp_m0_r1_s3                              14.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     colour_mlp_m1_r0.98_s0                            9.5s  acc_a 0.989 acc_b 0.716 reliance +0.273
[cuda:2] ok     colour_mlp_m1_r0.95_s0                           15.2s  acc_a 0.986 acc_b 0.865 reliance +0.121
[cuda:2] ok     colour_mlp_m1_r0.95_s2                           13.1s  acc_a 0.985 acc_b 0.867 reliance +0.119
[cuda:3] ok     colour_mlp_m1_r0.95_s1                           15.3s  acc_a 0.987 acc_b 0.854 reliance +0.133
[cuda:1] ok     colour_mlp_m1_r0.98_s1                           10.0s  acc_a 0.992 acc_b 0.749 reliance +0.243
[cpu] ok     colour_lr_m3_r0.95_s1                            25.0s  acc_a 0.985 acc_b 0.834 reliance +0.151
[cuda:0] ok     colour_mlp_m1_r0.95_s3                           15.1s  acc_a 0.988 acc_b 0.866 reliance +0.122
[cpu] ok     colour_lr_m2_r0.998_s2                           47.4s  acc_a 0.998 acc_b 0.460 reliance +0.539
[cuda:3] ok     colour_mlp_m1_r0.98_s3                            7.4s  acc_a 0.988 acc_b 0.716 reliance +0.272
[cuda:2] ok     colour_mlp_m1_r0.99_s1                            6.6s  acc_a 0.993 acc_b 0.578 reliance +0.415
[cpu] ok     colour_lr_m3_r0.95_s0                            31.7s  acc_a 0.985 acc_b 0.847 reliance +0.138
[cuda:1] ok     colour_mlp_m1_r0.995_s0                           7.0s  acc_a 0.995 acc_b 0.345 reliance +0.649
[cuda:0] ok     colour_mlp_m1_r0.995_s1                           6.0s  acc_a 0.995 acc_b 0.416 reliance +0.579
[cuda:2] ok     colour_mlp_m1_r0.99_s2                            8.4s  acc_a 0.992 acc_b 0.612 reliance +0.380
[cuda:0] ok     colour_mlp_m1_r0.99_s0                            9.1s  acc_a 0.991 acc_b 0.554 reliance +0.437
[cuda:1] ok     colour_mlp_m1_r0.98_s2                           15.8s  acc_a 0.991 acc_b 0.765 reliance +0.226
[cuda:0] ok     colour_mlp_m1_r0.998_s1                           4.2s  acc_a 0.997 acc_b 0.254 reliance +0.743
[cuda:3] ok     colour_mlp_m1_r0.99_s3                           12.6s  acc_a 0.993 acc_b 0.641 reliance +0.352
[cuda:2] ok     colour_mlp_m1_r0.995_s3                           6.7s  acc_a 0.994 acc_b 0.295 reliance +0.700
[cpu] ok     colour_lr_m3_r0.95_s3                            30.9s  acc_a 0.988 acc_b 0.844 reliance +0.143
[cuda:2] ok     colour_mlp_m1_r0.998_s2                           6.2s  acc_a 0.997 acc_b 0.254 reliance +0.743
[cuda:1] ok     colour_mlp_m1_r0.998_s0                           6.5s  acc_a 0.997 acc_b 0.251 reliance +0.746
[cpu] ok     colour_lr_m3_r0.98_s0                            26.1s  acc_a 0.991 acc_b 0.767 reliance +0.224
[cpu] ok     colour_lr_m2_r1_s2                               46.0s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     colour_mlp_m1_r0.998_s3                           6.8s  acc_a 0.997 acc_b 0.280 reliance +0.717
[cuda:3] ok     colour_mlp_m1_r0.995_s2                           9.8s  acc_a 0.995 acc_b 0.451 reliance +0.544
[cuda:0] ok     colour_mlp_m1_r1_s1                               3.6s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cuda:1] ok     colour_mlp_m1_r1_s0                               8.5s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:2] ok     colour_mlp_m1_r1_s3                               5.7s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:3] ok     colour_mlp_m1_r1_s2                               6.3s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cpu] ok     colour_lr_m3_r0.98_s1                            27.6s  acc_a 0.992 acc_b 0.759 reliance +0.233
[cuda:1] ok     colour_mlp_m2_r0.95_s1                            8.8s  acc_a 0.987 acc_b 0.866 reliance +0.121
[cuda:0] ok     colour_mlp_m2_r0.95_s2                           10.3s  acc_a 0.988 acc_b 0.880 reliance +0.108
[cpu] ok     colour_lr_m3_r0.98_s3                            23.9s  acc_a 0.992 acc_b 0.758 reliance +0.233
[cuda:3] ok     colour_mlp_m2_r0.98_s3                            8.1s  acc_a 0.990 acc_b 0.719 reliance +0.272
[cuda:1] ok     colour_mlp_m2_r0.98_s1                            9.7s  acc_a 0.992 acc_b 0.745 reliance +0.247
[cuda:3] ok     colour_mlp_m2_r0.95_s3                           12.0s  acc_a 0.987 acc_b 0.875 reliance +0.112
[cuda:0] ok     colour_mlp_m2_r0.98_s0                           12.2s  acc_a 0.990 acc_b 0.769 reliance +0.221
[cuda:2] ok     colour_mlp_m2_r0.95_s0                           14.3s  acc_a 0.987 acc_b 0.873 reliance +0.113
[cuda:2] ok     colour_mlp_m2_r0.98_s2                           11.0s  acc_a 0.990 acc_b 0.752 reliance +0.238
[cuda:1] ok     colour_mlp_m2_r0.99_s0                            8.0s  acc_a 0.993 acc_b 0.599 reliance +0.393
[cuda:0] ok     colour_mlp_m2_r0.99_s1                            5.9s  acc_a 0.994 acc_b 0.606 reliance +0.388
[cuda:3] ok     colour_mlp_m2_r0.995_s0                           4.9s  acc_a 0.994 acc_b 0.298 reliance +0.697
[cuda:0] ok     colour_mlp_m2_r0.995_s1                           5.4s  acc_a 0.995 acc_b 0.449 reliance +0.546
[cpu] ok     colour_lr_m3_r0.99_s0                            26.1s  acc_a 0.994 acc_b 0.697 reliance +0.297
[cuda:1] ok     colour_mlp_m2_r0.99_s3                            7.1s  acc_a 0.993 acc_b 0.554 reliance +0.438
[cuda:3] ok     colour_mlp_m2_r0.99_s2                            7.6s  acc_a 0.992 acc_b 0.603 reliance +0.389
[cpu] ok     colour_lr_m3_r0.95_s2                            54.3s  acc_a 0.986 acc_b 0.891 reliance +0.095
[cuda:0] ok     colour_mlp_m2_r0.998_s1                           3.9s  acc_a 0.997 acc_b 0.255 reliance +0.742
[cpu] ok     colour_lr_m3_r0.99_s1                            22.5s  acc_a 0.994 acc_b 0.675 reliance +0.320
[cuda:2] ok     colour_mlp_m2_r0.995_s2                           6.7s  acc_a 0.994 acc_b 0.401 reliance +0.593
[cpu] ok     colour_lr_m3_r0.99_s3                            21.7s  acc_a 0.995 acc_b 0.680 reliance +0.315
[cuda:1] ok     colour_mlp_m2_r0.998_s0                           6.2s  acc_a 0.997 acc_b 0.225 reliance +0.772
[cuda:3] ok     colour_mlp_m2_r0.998_s2                           6.1s  acc_a 0.997 acc_b 0.256 reliance +0.741
[cuda:3] ok     colour_mlp_m2_r1_s1                               4.1s  acc_a 0.999 acc_b 0.218 reliance +0.781
[cuda:2] ok     colour_mlp_m2_r0.995_s3                          10.4s  acc_a 0.995 acc_b 0.447 reliance +0.548
[cuda:1] ok     colour_mlp_m2_r1_s0                               6.0s  acc_a 0.999 acc_b 0.205 reliance +0.794
[cuda:0] ok     colour_mlp_m2_r0.998_s3                           8.0s  acc_a 0.997 acc_b 0.305 reliance +0.692
[cuda:2] ok     colour_mlp_m2_r1_s3                               6.8s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_lr_m3_r0.98_s2                            41.8s  acc_a 0.992 acc_b 0.836 reliance +0.156
[cuda:0] ok     colour_mlp_m2_r1_s2                               8.0s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_lr_m3_r0.995_s0                           23.0s  acc_a 0.996 acc_b 0.585 reliance +0.412
[cuda:1] ok     colour_mlp_m3_r0.98_s0                            7.7s  acc_a 0.989 acc_b 0.716 reliance +0.273
[cuda:0] ok     colour_mlp_m3_r0.98_s1                            7.8s  acc_a 0.992 acc_b 0.718 reliance +0.274
[cuda:2] ok     colour_mlp_m3_r0.95_s3                            9.9s  acc_a 0.986 acc_b 0.831 reliance +0.154
[cpu] ok     colour_lr_m3_r0.995_s1                           23.2s  acc_a 0.996 acc_b 0.556 reliance +0.440
[cuda:3] ok     colour_mlp_m3_r0.95_s2                           12.1s  acc_a 0.985 acc_b 0.856 reliance +0.130
[cuda:3] ok     colour_mlp_m3_r0.95_s1                           12.4s  acc_a 0.986 acc_b 0.866 reliance +0.120
[cuda:1] ok     colour_mlp_m3_r0.95_s0                           14.6s  acc_a 0.984 acc_b 0.859 reliance +0.125
[cuda:0] ok     colour_mlp_m3_r0.98_s3                            9.8s  acc_a 0.992 acc_b 0.742 reliance +0.250
[cuda:2] ok     colour_mlp_m3_r0.98_s2                           11.9s  acc_a 0.991 acc_b 0.755 reliance +0.235
[cpu] ok     colour_lr_m3_r0.995_s3                           20.4s  acc_a 0.996 acc_b 0.593 reliance +0.403
[cpu] ok     colour_lr_m3_r0.998_s0                           20.6s  acc_a 0.998 acc_b 0.442 reliance +0.556
[cpu] ok     colour_lr_m3_r0.99_s2                            41.4s  acc_a 0.995 acc_b 0.789 reliance +0.206
[cuda:3] ok     colour_mlp_m3_r0.995_s0                           5.8s  acc_a 0.994 acc_b 0.317 reliance +0.677
[cuda:1] ok     colour_mlp_m3_r0.99_s0                           10.0s  acc_a 0.992 acc_b 0.620 reliance +0.372
[cuda:0] ok     colour_mlp_m3_r0.99_s1                            8.7s  acc_a 0.993 acc_b 0.615 reliance +0.378
[cuda:1] ok     colour_mlp_m3_r0.995_s1                           6.0s  acc_a 0.995 acc_b 0.391 reliance +0.604
[cuda:2] ok     colour_mlp_m3_r0.99_s2                            8.9s  acc_a 0.993 acc_b 0.626 reliance +0.367
[cuda:3] ok     colour_mlp_m3_r0.99_s3                            8.4s  acc_a 0.994 acc_b 0.541 reliance +0.452
[cpu] ok     colour_lr_m3_r0.998_s1                           22.6s  acc_a 0.998 acc_b 0.406 reliance +0.592
[cuda:2] ok     colour_mlp_m3_r0.995_s3                           7.3s  acc_a 0.995 acc_b 0.445 reliance +0.550
[cuda:3] ok     colour_mlp_m3_r0.998_s0                           5.8s  acc_a 0.997 acc_b 0.256 reliance +0.740
[cuda:1] ok     colour_mlp_m3_r0.998_s1                           5.1s  acc_a 0.998 acc_b 0.273 reliance +0.725
[cuda:2] ok     colour_mlp_m3_r1_s0                               5.0s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:3] ok     colour_mlp_m3_r1_s1                               4.9s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cuda:0] ok     colour_mlp_m3_r0.995_s2                          11.4s  acc_a 0.995 acc_b 0.496 reliance +0.499
[cuda:0] ok     colour_mlp_m3_r0.998_s2                           9.8s  acc_a 0.998 acc_b 0.280 reliance +0.718
[cpu] ok     colour_lr_m3_r0.998_s3                           21.5s  acc_a 0.998 acc_b 0.454 reliance +0.544
[cuda:1] ok     colour_mlp_m3_r0.998_s3                          10.0s  acc_a 0.998 acc_b 0.298 reliance +0.700
[cuda:2] ok     colour_mlp_m3_r1_s2                               8.6s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cpu] ok     colour_lr_m3_r1_s0                               23.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_mlp_m3_r1_s3                              12.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m3_r1_s3                               25.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m3_r1_s1                               26.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m3_r0.995_s2                           49.8s  acc_a 0.997 acc_b 0.656 reliance +0.340
[cuda:3] ok     colour_resnet_linear_m0_r0.95_s2                 22.7s  acc_a 0.986 acc_b 0.865 reliance +0.120
[cpu] ok     colour_lr_m3_r0.998_s2                           47.2s  acc_a 0.998 acc_b 0.401 reliance +0.597
[cuda:2] ok     colour_resnet_linear_m0_r0.95_s1                 27.4s  acc_a 0.988 acc_b 0.854 reliance +0.134
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s0                 30.3s  acc_a 0.986 acc_b 0.865 reliance +0.121
[cuda:0] ok     colour_resnet_linear_m0_r0.95_s3                 31.6s  acc_a 0.986 acc_b 0.838 reliance +0.148
[cuda:2] ok     colour_resnet_linear_m0_r0.98_s2                 26.8s  acc_a 0.990 acc_b 0.752 reliance +0.239
[cuda:1] ok     colour_resnet_linear_m0_r0.98_s1                 33.5s  acc_a 0.991 acc_b 0.750 reliance +0.241
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s0                 34.6s  acc_a 0.992 acc_b 0.742 reliance +0.250
[cuda:3] ok     colour_resnet_linear_m0_r0.98_s3                 31.4s  acc_a 0.992 acc_b 0.781 reliance +0.210
[cpu] ok     colour_lr_m3_r1_s2                               51.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s1                 27.5s  acc_a 0.995 acc_b 0.696 reliance +0.299
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s2                 27.4s  acc_a 0.994 acc_b 0.676 reliance +0.318
[cuda:3] ok     colour_resnet_linear_m0_r0.99_s0                 35.3s  acc_a 0.994 acc_b 0.696 reliance +0.297
[cuda:0] ok     colour_resnet_linear_m0_r0.99_s3                 27.5s  acc_a 0.994 acc_b 0.628 reliance +0.365
[cuda:0] ok     colour_resnet_linear_m0_r0.995_s2                25.0s  acc_a 0.996 acc_b 0.541 reliance +0.455
[cpu] ok     colour_svm_m0_r0.95_s3                           47.4s  acc_a 0.987 acc_b 0.811 reliance +0.175
[cuda:2] ok     colour_resnet_linear_m0_r0.995_s0                32.7s  acc_a 0.995 acc_b 0.420 reliance +0.576
[cuda:1] ok     colour_resnet_linear_m0_r0.995_s1                30.1s  acc_a 0.997 acc_b 0.621 reliance +0.376
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s3                26.0s  acc_a 0.996 acc_b 0.612 reliance +0.384
[cuda:3] ok     colour_resnet_linear_m0_r0.998_s2                18.9s  acc_a 0.998 acc_b 0.481 reliance +0.517
[cuda:2] ok     colour_resnet_linear_m0_r0.998_s0                24.9s  acc_a 0.998 acc_b 0.356 reliance +0.641
[cpu] ok     colour_svm_m0_r0.95_s0                           84.8s  acc_a 0.988 acc_b 0.902 reliance +0.085
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s1                24.4s  acc_a 0.998 acc_b 0.322 reliance +0.676
[cuda:1] ok     colour_resnet_linear_m0_r1_s2                    19.9s  acc_a 1.000 acc_b 0.224 reliance +0.776
[cuda:0] ok     colour_resnet_linear_m0_r0.998_s3                28.9s  acc_a 0.999 acc_b 0.447 reliance +0.552
[cuda:3] ok     colour_resnet_linear_m0_r1_s3                    25.5s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:0] ok     colour_resnet_linear_m0_r1_s0                    30.7s  acc_a 1.000 acc_b 0.231 reliance +0.769
[cuda:2] ok     colour_resnet_linear_m0_r1_s1                    28.6s  acc_a 1.000 acc_b 0.221 reliance +0.779
[cpu] ok     colour_svm_m0_r0.98_s3                           53.1s  acc_a 0.990 acc_b 0.651 reliance +0.339
[cuda:1] ok     colour_resnet_linear_m1_r0.95_s2                 16.3s  acc_a 0.986 acc_b 0.846 reliance +0.140
[cpu] ok     colour_svm_m0_r0.95_s2                           91.5s  acc_a 0.987 acc_b 0.888 reliance +0.099
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s1                 23.7s  acc_a 0.987 acc_b 0.854 reliance +0.133
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s0                 26.1s  acc_a 0.985 acc_b 0.859 reliance +0.126
[cpu] ok     colour_svm_m0_r0.98_s2                           79.9s  acc_a 0.990 acc_b 0.833 reliance +0.157
[cpu] ok     colour_svm_m0_r0.95_s1                          112.4s  acc_a 0.988 acc_b 0.916 reliance +0.071
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s2                 25.7s  acc_a 0.992 acc_b 0.769 reliance +0.223
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s0                 32.9s  acc_a 0.992 acc_b 0.781 reliance +0.211
[cuda:3] ok     colour_resnet_linear_m1_r0.98_s1                 28.0s  acc_a 0.993 acc_b 0.765 reliance +0.228
[cuda:3] ok     colour_resnet_linear_m1_r0.99_s2                 19.4s  acc_a 0.994 acc_b 0.699 reliance +0.295
[cuda:1] ok     colour_resnet_linear_m1_r0.95_s3                 36.8s  acc_a 0.987 acc_b 0.848 reliance +0.139
[cpu] ok     colour_svm_m0_r0.98_s1                          107.6s  acc_a 0.990 acc_b 0.878 reliance +0.112
[cuda:2] ok     colour_resnet_linear_m1_r0.98_s3                 34.5s  acc_a 0.990 acc_b 0.750 reliance +0.241
[cuda:1] ok     colour_resnet_linear_m1_r0.99_s0                 33.6s  acc_a 0.995 acc_b 0.659 reliance +0.335
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s1                 30.3s  acc_a 0.994 acc_b 0.717 reliance +0.277
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s2                20.2s  acc_a 0.997 acc_b 0.549 reliance +0.447
[cpu] ok     colour_svm_m0_r0.99_s3                           44.5s  acc_a 0.993 acc_b 0.488 reliance +0.505
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s1                27.6s  acc_a 0.997 acc_b 0.573 reliance +0.425
[cpu] ok     colour_svm_m0_r0.98_s0                          132.2s  acc_a 0.991 acc_b 0.859 reliance +0.132
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s0                24.2s  acc_a 0.999 acc_b 0.434 reliance +0.564
[cuda:1] ok     colour_resnet_linear_m1_r0.995_s3                29.3s  acc_a 0.995 acc_b 0.598 reliance +0.397
[cuda:0] ok     colour_resnet_linear_m1_r0.99_s3                 34.5s  acc_a 0.995 acc_b 0.720 reliance +0.275
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s0                35.1s  acc_a 0.997 acc_b 0.539 reliance +0.458
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s2                23.2s  acc_a 0.998 acc_b 0.487 reliance +0.511
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s1                30.0s  acc_a 0.999 acc_b 0.460 reliance +0.539
[cpu] ok     colour_svm_m0_r0.99_s0                           97.5s  acc_a 0.992 acc_b 0.815 reliance +0.178
[cpu] ok     colour_svm_m0_r0.99_s2                           69.6s  acc_a 0.992 acc_b 0.784 reliance +0.207
[cuda:1] ok     colour_resnet_linear_m1_r1_s2                    14.7s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s3                26.5s  acc_a 0.998 acc_b 0.382 reliance +0.617
[cuda:1] ok     colour_resnet_linear_m2_r0.95_s2                 12.2s  acc_a 0.985 acc_b 0.839 reliance +0.146
[cuda:3] ok     colour_resnet_linear_m1_r1_s0                    26.1s  acc_a 1.000 acc_b 0.209 reliance +0.791
[cpu] ok     colour_svm_m0_r0.99_s1                           98.9s  acc_a 0.991 acc_b 0.835 reliance +0.156
[cuda:2] ok     colour_resnet_linear_m1_r1_s1                    31.0s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s0                 29.6s  acc_a 0.987 acc_b 0.851 reliance +0.137
[cuda:0] ok     colour_resnet_linear_m1_r1_s3                    32.0s  acc_a 1.000 acc_b 0.210 reliance +0.790
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s1                 30.4s  acc_a 0.988 acc_b 0.852 reliance +0.135
[cpu] ok     colour_svm_m0_r0.995_s3                          45.4s  acc_a 0.996 acc_b 0.300 reliance +0.696
[cpu] ok     colour_svm_m0_r0.995_s2                          68.2s  acc_a 0.993 acc_b 0.742 reliance +0.252
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s0                 26.5s  acc_a 0.993 acc_b 0.761 reliance +0.232
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s2                 20.9s  acc_a 0.992 acc_b 0.795 reliance +0.196
[cuda:1] ok     colour_resnet_linear_m2_r0.95_s3                 27.9s  acc_a 0.985 acc_b 0.825 reliance +0.160
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s1                 27.4s  acc_a 0.993 acc_b 0.792 reliance +0.201
[cuda:2] ok     colour_resnet_linear_m2_r0.99_s2                 14.3s  acc_a 0.994 acc_b 0.663 reliance +0.331
[cpu] ok     colour_svm_m0_r0.995_s0                          95.7s  acc_a 0.994 acc_b 0.775 reliance +0.218
[cuda:2] ok     colour_resnet_linear_m2_r0.98_s3                 23.3s  acc_a 0.992 acc_b 0.770 reliance +0.221
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s0                 26.8s  acc_a 0.995 acc_b 0.690 reliance +0.304
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s1                 28.9s  acc_a 0.995 acc_b 0.683 reliance +0.313
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s2                16.1s  acc_a 0.995 acc_b 0.543 reliance +0.452
[cpu] ok     colour_svm_m0_r0.998_s3                          41.0s  acc_a 0.998 acc_b 0.203 reliance +0.795
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s3                20.7s  acc_a 0.997 acc_b 0.568 reliance +0.429
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s1                27.1s  acc_a 0.997 acc_b 0.596 reliance +0.401
[cpu] ok     colour_svm_m0_r0.995_s1                         109.2s  acc_a 0.993 acc_b 0.779 reliance +0.213
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s3                 31.8s  acc_a 0.995 acc_b 0.688 reliance +0.307
[cuda:3] ok     colour_resnet_linear_m2_r0.995_s0                33.2s  acc_a 0.997 acc_b 0.562 reliance +0.435
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s2                16.9s  acc_a 0.998 acc_b 0.363 reliance +0.635
[cpu] ok     colour_svm_m0_r0.998_s0                          83.3s  acc_a 0.995 acc_b 0.738 reliance +0.256
[cuda:2] ok     colour_resnet_linear_m2_r0.998_s0                27.3s  acc_a 0.998 acc_b 0.303 reliance +0.696
[cpu] ok     colour_svm_m0_r0.998_s2                          68.3s  acc_a 0.994 acc_b 0.700 reliance +0.294
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s1                23.1s  acc_a 0.998 acc_b 0.323 reliance +0.675
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s3                23.1s  acc_a 0.998 acc_b 0.367 reliance +0.631
[cuda:2] ok     colour_resnet_linear_m2_r1_s0                    20.4s  acc_a 1.000 acc_b 0.259 reliance +0.741
[cuda:3] ok     colour_resnet_linear_m2_r1_s2                    19.0s  acc_a 1.000 acc_b 0.237 reliance +0.762
[cuda:1] ok     colour_resnet_linear_m2_r1_s1                    24.2s  acc_a 1.000 acc_b 0.260 reliance +0.740
[cpu] ok     colour_svm_m0_r0.998_s1                          87.1s  acc_a 0.994 acc_b 0.731 reliance +0.263
[cuda:3] ok     colour_resnet_linear_m2_r1_s3                    24.0s  acc_a 1.000 acc_b 0.258 reliance +0.742
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s0                 28.6s  acc_a 0.985 acc_b 0.856 reliance +0.129
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s2                 24.8s  acc_a 0.987 acc_b 0.847 reliance +0.139
[cpu] ok     colour_svm_m0_r1_s3                              43.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s3                 24.2s  acc_a 0.988 acc_b 0.845 reliance +0.143
[cuda:3] ok     colour_resnet_linear_m3_r0.98_s1                 20.5s  acc_a 0.992 acc_b 0.739 reliance +0.253
[cuda:1] ok     colour_resnet_linear_m3_r0.98_s2                 20.9s  acc_a 0.992 acc_b 0.789 reliance +0.202
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s0                 32.3s  acc_a 0.991 acc_b 0.738 reliance +0.252
[cuda:2] ok     colour_resnet_linear_m3_r0.95_s1                 40.7s  acc_a 0.983 acc_b 0.870 reliance +0.113
[cpu] ok     colour_svm_m0_r1_s2                              75.2s  acc_a 0.995 acc_b 0.670 reliance +0.325
[cuda:1] ok     colour_resnet_linear_m3_r0.99_s2                 14.1s  acc_a 0.994 acc_b 0.708 reliance +0.287
[cuda:3] ok     colour_resnet_linear_m3_r0.98_s3                 26.7s  acc_a 0.990 acc_b 0.774 reliance +0.215
[cpu] ok     colour_svm_m0_r1_s0                              91.2s  acc_a 0.995 acc_b 0.691 reliance +0.305
[cuda:0] ok     colour_resnet_linear_m3_r0.99_s0                 31.4s  acc_a 0.994 acc_b 0.668 reliance +0.326
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s3                 25.2s  acc_a 0.995 acc_b 0.672 reliance +0.323
[cuda:0] ok     colour_resnet_linear_m3_r0.99_s1                 33.3s  acc_a 0.994 acc_b 0.673 reliance +0.321
[cpu] ok     colour_svm_m1_r0.95_s3                           44.9s  acc_a 0.987 acc_b 0.804 reliance +0.183
[cpu] ok     colour_svm_m0_r1_s1                             100.2s  acc_a 0.994 acc_b 0.630 reliance +0.364
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s2                21.6s  acc_a 0.997 acc_b 0.646 reliance +0.351
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s1                24.2s  acc_a 0.996 acc_b 0.569 reliance +0.428
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s0                32.8s  acc_a 0.997 acc_b 0.562 reliance +0.435
[cpu] ok     colour_svm_m1_r0.95_s2                           67.2s  acc_a 0.987 acc_b 0.889 reliance +0.099
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s2                13.4s  acc_a 0.997 acc_b 0.459 reliance +0.538
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s3                27.8s  acc_a 0.996 acc_b 0.560 reliance +0.435
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s0                26.0s  acc_a 0.998 acc_b 0.414 reliance +0.583
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s1                24.1s  acc_a 0.998 acc_b 0.300 reliance +0.698
[cuda:1] ok     colour_resnet_linear_m3_r1_s2                    15.6s  acc_a 1.000 acc_b 0.239 reliance +0.760
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s3                25.3s  acc_a 0.998 acc_b 0.443 reliance +0.555
[cuda:2] ok     colour_resnet_linear_m3_r1_s1                    25.7s  acc_a 1.000 acc_b 0.235 reliance +0.765
[cuda:2] ok     colour_resnet_linear_m3_r1_s0                    28.2s  acc_a 1.000 acc_b 0.240 reliance +0.760
[cpu] ok     colour_svm_m1_r0.98_s3                           34.9s  acc_a 0.992 acc_b 0.644 reliance +0.348
[cuda:3] ok     colour_resnet_linear_m3_r1_s3                    26.7s  acc_a 1.000 acc_b 0.247 reliance +0.753
[cuda:3] ok     lsb_cnn_m0_r0.95_s1                              27.5s  acc_a 0.994 acc_b 0.936 reliance +0.058
[cpu] ok     colour_svm_m1_r0.95_s0                          111.4s  acc_a 0.988 acc_b 0.899 reliance +0.090
[cuda:0] ok     lsb_cnn_m0_r0.98_s0                              17.4s  acc_a 0.996 acc_b 0.902 reliance +0.095
[cuda:1] ok     lsb_cnn_m0_r0.95_s0                              31.8s  acc_a 0.996 acc_b 0.965 reliance +0.030
[cpu] ok     colour_svm_m1_r0.95_s1                          106.7s  acc_a 0.988 acc_b 0.916 reliance +0.071
[cpu] ok     colour_svm_m1_r0.98_s0                           77.7s  acc_a 0.991 acc_b 0.864 reliance +0.127
[cuda:2] ok     lsb_cnn_m0_r0.98_s2                              23.9s  acc_a 0.996 acc_b 0.905 reliance +0.091
[cpu] ok     colour_svm_m1_r0.98_s2                           71.1s  acc_a 0.990 acc_b 0.839 reliance +0.151
[cuda:2] ok     lsb_cnn_m0_r0.98_s1                              29.3s  acc_a 0.995 acc_b 0.900 reliance +0.095
[cuda:1] ok     lsb_cnn_m0_r0.95_s3                              42.4s  acc_a 0.996 acc_b 0.963 reliance +0.032
[cuda:0] ok     lsb_cnn_m0_r0.95_s2                              49.5s  acc_a 0.994 acc_b 0.953 reliance +0.041
[cpu] ok     colour_svm_m1_r0.98_s1                           89.8s  acc_a 0.990 acc_b 0.870 reliance +0.120
[cuda:3] ok     lsb_cnn_m0_r0.99_s0                              33.2s  acc_a 0.997 acc_b 0.855 reliance +0.142
[cuda:3] ok     lsb_cnn_m0_r0.98_s3                              36.2s  acc_a 0.997 acc_b 0.904 reliance +0.093
[cuda:2] ok     lsb_cnn_m0_r0.995_s0                             17.7s  acc_a 0.997 acc_b 0.753 reliance +0.245
[cuda:0] ok     lsb_cnn_m0_r0.99_s1                              40.6s  acc_a 0.997 acc_b 0.834 reliance +0.164
[cpu] ok     colour_svm_m1_r0.99_s3                           43.1s  acc_a 0.994 acc_b 0.482 reliance +0.512
[cuda:3] ok     lsb_cnn_m0_r0.998_s0                             14.0s  acc_a 0.997 acc_b 0.392 reliance +0.605
[cuda:1] ok     lsb_cnn_m0_r0.99_s2                              45.5s  acc_a 0.997 acc_b 0.843 reliance +0.154
[cpu] ok     colour_svm_m1_r0.99_s0                           88.0s  acc_a 0.993 acc_b 0.824 reliance +0.169
[cuda:1] ok     lsb_cnn_m0_r0.995_s1                             30.1s  acc_a 0.997 acc_b 0.690 reliance +0.308
[cuda:2] ok     lsb_cnn_m0_r0.99_s3                              41.5s  acc_a 0.996 acc_b 0.834 reliance +0.162
[cpu] ok     colour_svm_m1_r0.99_s2                           63.4s  acc_a 0.992 acc_b 0.779 reliance +0.213
[cuda:1] ok     lsb_cnn_m0_r1_s0                                  9.3s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:2] ok     lsb_cnn_m0_r0.998_s1                             22.8s  acc_a 0.998 acc_b 0.356 reliance +0.642
[cuda:3] ok     lsb_cnn_m0_r0.995_s3                             28.7s  acc_a 0.999 acc_b 0.710 reliance +0.289
[cuda:0] ok     lsb_cnn_m0_r0.995_s2                             32.2s  acc_a 0.997 acc_b 0.747 reliance +0.250
[cpu] ok     colour_svm_m1_r0.99_s1                           96.8s  acc_a 0.992 acc_b 0.837 reliance +0.155
[cuda:0] ok     lsb_cnn_m0_r0.998_s2                             23.1s  acc_a 0.998 acc_b 0.239 reliance +0.759
[cuda:1] ok     lsb_cnn_m0_r1_s1                                 15.9s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:1] ok     lsb_cnn_m0_r1_s3                                 17.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.995_s3                          44.6s  acc_a 0.995 acc_b 0.291 reliance +0.704
[cuda:3] ok     lsb_cnn_m0_r0.998_s3                             29.4s  acc_a 0.999 acc_b 0.541 reliance +0.458
[cuda:2] ok     lsb_cnn_m0_r1_s2                                 22.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m1_r0.95_s0                              18.7s  acc_a 0.994 acc_b 0.944 reliance +0.050
[cuda:1] ok     lsb_cnn_m1_r0.98_s0                              17.6s  acc_a 0.997 acc_b 0.931 reliance +0.067
[cpu] ok     colour_svm_m1_r0.995_s2                          71.3s  acc_a 0.993 acc_b 0.740 reliance +0.253
[cpu] ok     colour_svm_m1_r0.995_s0                          84.9s  acc_a 0.994 acc_b 0.780 reliance +0.214
[cuda:3] ok     lsb_cnn_m1_r0.95_s1                              30.9s  acc_a 0.995 acc_b 0.938 reliance +0.057
[cuda:1] ok     lsb_cnn_m1_r0.98_s1                              17.7s  acc_a 0.995 acc_b 0.867 reliance +0.128
[cuda:2] ok     lsb_cnn_m1_r0.99_s0                              17.6s  acc_a 0.998 acc_b 0.868 reliance +0.130
[cuda:3] ok     lsb_cnn_m1_r0.98_s2                              20.7s  acc_a 0.996 acc_b 0.857 reliance +0.139
[cpu] ok     colour_svm_m1_r0.995_s1                          96.0s  acc_a 0.993 acc_b 0.780 reliance +0.213
[cuda:0] ok     lsb_cnn_m1_r0.95_s3                              37.9s  acc_a 0.993 acc_b 0.931 reliance +0.062
[cpu] ok     colour_svm_m1_r0.998_s3                          44.2s  acc_a 0.998 acc_b 0.210 reliance +0.788
[cuda:2] ok     lsb_cnn_m1_r0.995_s0                             14.3s  acc_a 0.998 acc_b 0.720 reliance +0.278
[cuda:0] ok     lsb_cnn_m1_r0.95_s2                              52.6s  acc_a 0.996 acc_b 0.968 reliance +0.028
[cuda:1] ok     lsb_cnn_m1_r0.99_s1                              27.5s  acc_a 0.997 acc_b 0.836 reliance +0.161
[cpu] ok     colour_svm_m1_r0.998_s0                          73.1s  acc_a 0.995 acc_b 0.741 reliance +0.254
[cuda:2] ok     lsb_cnn_m1_r0.98_s3                              40.9s  acc_a 0.996 acc_b 0.925 reliance +0.071
[cuda:3] ok     lsb_cnn_m1_r0.995_s1                             26.5s  acc_a 0.997 acc_b 0.690 reliance +0.307
[cuda:0] ok     lsb_cnn_m1_r0.998_s0                             11.6s  acc_a 0.997 acc_b 0.334 reliance +0.663
[cuda:1] ok     lsb_cnn_m1_r0.998_s1                             14.7s  acc_a 0.998 acc_b 0.285 reliance +0.713
[cpu] ok     colour_svm_m1_r0.998_s2                          72.9s  acc_a 0.994 acc_b 0.714 reliance +0.279
[cuda:3] ok     lsb_cnn_m1_r0.99_s2                              42.0s  acc_a 0.997 acc_b 0.835 reliance +0.162
[cuda:1] ok     lsb_cnn_m1_r0.99_s3                              42.8s  acc_a 0.998 acc_b 0.870 reliance +0.128
[cuda:0] ok     lsb_cnn_m1_r1_s0                                 10.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     lsb_cnn_m1_r1_s1                                 14.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m1_r1_s3                              43.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.998_s1                          96.9s  acc_a 0.994 acc_b 0.730 reliance +0.263
[cuda:0] ok     lsb_cnn_m1_r0.995_s2                             45.6s  acc_a 0.997 acc_b 0.784 reliance +0.213
[cuda:3] ok     lsb_cnn_m1_r1_s2                                 16.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m1_r0.995_s3                             41.9s  acc_a 0.997 acc_b 0.742 reliance +0.255
[cpu] ok     colour_svm_m1_r1_s0                              75.8s  acc_a 0.995 acc_b 0.699 reliance +0.296
[cuda:3] ok     lsb_cnn_m1_r0.998_s3                             31.2s  acc_a 0.998 acc_b 0.366 reliance +0.632
[cuda:1] ok     lsb_cnn_m1_r1_s3                                 21.0s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m1_r1_s2                              72.2s  acc_a 0.995 acc_b 0.673 reliance +0.321
[cuda:0] ok     lsb_cnn_m2_r0.95_s0                              25.6s  acc_a 0.996 acc_b 0.958 reliance +0.038
[cuda:2] ok     lsb_cnn_m2_r0.98_s0                              17.0s  acc_a 0.997 acc_b 0.913 reliance +0.083
[cuda:1] ok     lsb_cnn_m2_r0.95_s1                              30.6s  acc_a 0.996 acc_b 0.943 reliance +0.053
[cuda:2] ok     lsb_cnn_m1_r0.998_s2                             58.0s  acc_a 0.999 acc_b 0.606 reliance +0.393
[cuda:3] ok     lsb_cnn_m2_r0.98_s1                              24.8s  acc_a 0.996 acc_b 0.874 reliance +0.123
[cpu] ok     colour_svm_m1_r1_s1                              91.3s  acc_a 0.994 acc_b 0.630 reliance +0.364
[cuda:1] ok     lsb_cnn_m2_r0.98_s2                              25.2s  acc_a 0.996 acc_b 0.896 reliance +0.100
[cuda:0] ok     lsb_cnn_m2_r0.95_s2                              34.0s  acc_a 0.994 acc_b 0.941 reliance +0.053
[cpu] ok     colour_svm_m2_r0.95_s3                           45.2s  acc_a 0.988 acc_b 0.805 reliance +0.183
[cuda:3] ok     lsb_cnn_m2_r0.95_s3                              40.7s  acc_a 0.996 acc_b 0.954 reliance +0.042
[cuda:0] ok     lsb_cnn_m2_r0.98_s3                              33.1s  acc_a 0.997 acc_b 0.922 reliance +0.075
[cuda:2] ok     lsb_cnn_m2_r0.99_s0                              29.4s  acc_a 0.995 acc_b 0.762 reliance +0.234
[cuda:1] ok     lsb_cnn_m2_r0.99_s1                              27.1s  acc_a 0.997 acc_b 0.806 reliance +0.191
[cpu] ok     colour_svm_m2_r0.95_s2                           75.4s  acc_a 0.986 acc_b 0.880 reliance +0.105
[cpu] ok     colour_svm_m2_r0.95_s0                          101.1s  acc_a 0.987 acc_b 0.905 reliance +0.082
[cuda:0] ok     lsb_cnn_m2_r0.995_s1                             28.9s  acc_a 0.998 acc_b 0.757 reliance +0.240
[cuda:1] ok     lsb_cnn_m2_r0.995_s0                             30.6s  acc_a 0.998 acc_b 0.840 reliance +0.158
[cuda:3] ok     lsb_cnn_m2_r0.995_s2                             27.0s  acc_a 0.996 acc_b 0.592 reliance +0.404
[cuda:2] ok     lsb_cnn_m2_r0.998_s0                             24.1s  acc_a 0.998 acc_b 0.589 reliance +0.409
[cpu] ok     colour_svm_m2_r0.98_s3                           44.0s  acc_a 0.992 acc_b 0.656 reliance +0.336
[cuda:1] ok     lsb_cnn_m2_r0.998_s1                             23.2s  acc_a 0.998 acc_b 0.420 reliance +0.578
[cpu] ok     colour_svm_m2_r0.98_s0                           80.1s  acc_a 0.990 acc_b 0.852 reliance +0.138
[cpu] ok     colour_svm_m2_r0.95_s1                          108.2s  acc_a 0.988 acc_b 0.919 reliance +0.069
[cuda:2] ok     lsb_cnn_m2_r0.99_s2                              50.1s  acc_a 0.997 acc_b 0.845 reliance +0.152
[cuda:3] ok     lsb_cnn_m2_r0.99_s3                              48.7s  acc_a 0.998 acc_b 0.860 reliance +0.138
[cuda:0] ok     lsb_cnn_m2_r0.998_s2                             19.3s  acc_a 0.998 acc_b 0.222 reliance +0.776
[cuda:3] ok     lsb_cnn_m2_r1_s0                                 13.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m2_r1_s1                                 11.4s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m2_r0.98_s2                           79.3s  acc_a 0.990 acc_b 0.833 reliance +0.158
[cuda:0] ok     lsb_cnn_m2_r0.995_s3                             46.1s  acc_a 0.997 acc_b 0.631 reliance +0.365
[cuda:1] ok     lsb_cnn_m2_r1_s2                                 18.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m2_r0.998_s3                             34.0s  acc_a 0.998 acc_b 0.385 reliance +0.612
[cuda:3] ok     lsb_cnn_m3_r0.95_s0                              17.7s  acc_a 0.994 acc_b 0.943 reliance +0.051
[cuda:2] ok     lsb_cnn_m2_r1_s3                                 26.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m2_r0.98_s1                          102.7s  acc_a 0.991 acc_b 0.880 reliance +0.111
[cuda:2] ok     lsb_cnn_m3_r0.95_s3                              24.6s  acc_a 0.995 acc_b 0.954 reliance +0.040
[cuda:0] ok     lsb_cnn_m3_r0.98_s0                              17.9s  acc_a 0.997 acc_b 0.926 reliance +0.071
[cuda:0] ok     lsb_cnn_m3_r0.95_s1                              29.5s  acc_a 0.994 acc_b 0.940 reliance +0.054
[cpu] ok     colour_svm_m2_r0.99_s3                           42.4s  acc_a 0.994 acc_b 0.481 reliance +0.513
[cpu] ok     colour_svm_m2_r0.99_s0                           78.1s  acc_a 0.993 acc_b 0.816 reliance +0.177
[cuda:1] ok     lsb_cnn_m3_r0.98_s1                              25.4s  acc_a 0.996 acc_b 0.871 reliance +0.125
[cuda:3] ok     lsb_cnn_m3_r0.95_s2                              37.8s  acc_a 0.997 acc_b 0.961 reliance +0.036
[cuda:1] ok     lsb_cnn_m3_r0.98_s2                              25.1s  acc_a 0.995 acc_b 0.900 reliance +0.095
[cuda:2] ok     lsb_cnn_m3_r0.99_s0                              18.6s  acc_a 0.998 acc_b 0.848 reliance +0.150
[cuda:2] ok     lsb_cnn_m3_r0.99_s1                              16.5s  acc_a 0.996 acc_b 0.776 reliance +0.219
[cpu] ok     colour_svm_m2_r0.99_s2                           71.9s  acc_a 0.992 acc_b 0.771 reliance +0.220
[cuda:3] ok     lsb_cnn_m3_r0.995_s1                             14.0s  acc_a 0.996 acc_b 0.594 reliance +0.402
[cuda:1] ok     lsb_cnn_m3_r0.995_s0                             14.3s  acc_a 0.998 acc_b 0.753 reliance +0.245
[cpu] ok     colour_svm_m2_r0.995_s3                          31.0s  acc_a 0.996 acc_b 0.294 reliance +0.702
[cuda:2] ok     lsb_cnn_m3_r0.998_s0                             15.9s  acc_a 0.998 acc_b 0.466 reliance +0.532
[cuda:3] ok     lsb_cnn_m3_r0.98_s3                              44.1s  acc_a 0.996 acc_b 0.935 reliance +0.061
[cuda:2] ok     lsb_cnn_m3_r0.995_s3                             21.5s  acc_a 0.996 acc_b 0.499 reliance +0.497
[cuda:0] ok     lsb_cnn_m3_r0.99_s3                              33.3s  acc_a 0.997 acc_b 0.768 reliance +0.229
[cpu] ok     colour_svm_m2_r0.99_s1                           90.5s  acc_a 0.992 acc_b 0.829 reliance +0.163
[cuda:3] ok     lsb_cnn_m3_r0.998_s1                             16.9s  acc_a 0.998 acc_b 0.318 reliance +0.680
[cuda:3] ok     lsb_cnn_m3_r1_s0                                 10.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m3_r0.99_s2                              41.5s  acc_a 0.997 acc_b 0.872 reliance +0.125
[cpu] ok     colour_svm_m2_r0.995_s0                          79.6s  acc_a 0.994 acc_b 0.773 reliance +0.221
[cuda:2] ok     lsb_cnn_m3_r1_s1                                 13.2s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m2_r0.995_s2                          67.1s  acc_a 0.993 acc_b 0.741 reliance +0.252
[cuda:0] ok     lsb_cnn_m3_r1_s2                                 14.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_mlp_m0_r0.95_s1                               8.6s  acc_a 0.990 acc_b 0.894 reliance +0.096
[cuda:2] ok     lsb_mlp_m0_r0.95_s2                              11.7s  acc_a 0.985 acc_b 0.862 reliance +0.123
[cuda:1] ok     lsb_cnn_m3_r0.995_s2                             47.2s  acc_a 0.998 acc_b 0.723 reliance +0.275
[cuda:0] ok     lsb_mlp_m0_r0.95_s3                              12.9s  acc_a 0.989 acc_b 0.878 reliance +0.111
[cuda:1] ok     lsb_cnn_m3_r0.998_s2                             38.4s  acc_a 0.998 acc_b 0.471 reliance +0.527
[cpu] ok     colour_svm_m2_r0.998_s3                          36.3s  acc_a 0.998 acc_b 0.208 reliance +0.789
[cuda:3] ok     lsb_cnn_m3_r1_s3                                 23.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m2_r0.995_s1                         101.0s  acc_a 0.993 acc_b 0.772 reliance +0.221
[cuda:0] ok     lsb_mlp_m0_r0.98_s0                              17.1s  acc_a 0.990 acc_b 0.746 reliance +0.244
[cuda:2] ok     lsb_mlp_m0_r0.98_s1                               9.8s  acc_a 0.993 acc_b 0.805 reliance +0.188
[cuda:3] ok     lsb_mlp_m0_r0.95_s0                              26.3s  acc_a 0.988 acc_b 0.878 reliance +0.110
[cuda:1] ok     lsb_mlp_m0_r0.98_s2                               9.8s  acc_a 0.988 acc_b 0.725 reliance +0.263
[cuda:0] ok     lsb_mlp_m0_r0.98_s3                              10.1s  acc_a 0.991 acc_b 0.779 reliance +0.212
[cuda:1] ok     lsb_mlp_m0_r0.995_s1                              3.1s  acc_a 0.996 acc_b 0.439 reliance +0.556
[cuda:3] ok     lsb_mlp_m0_r0.99_s1                               9.2s  acc_a 0.995 acc_b 0.705 reliance +0.289
[cpu] ok     colour_svm_m2_r0.998_s2                          56.7s  acc_a 0.994 acc_b 0.707 reliance +0.287
[cpu] ok     colour_svm_m2_r0.998_s0                          70.9s  acc_a 0.995 acc_b 0.735 reliance +0.259
[cuda:1] ok     lsb_mlp_m0_r0.99_s0                              16.6s  acc_a 0.992 acc_b 0.597 reliance +0.395
[cuda:2] ok     lsb_mlp_m0_r0.99_s3                              11.1s  acc_a 0.992 acc_b 0.658 reliance +0.334
[cuda:1] ok     lsb_mlp_m0_r0.998_s1                              3.5s  acc_a 0.998 acc_b 0.341 reliance +0.656
[cuda:1] ok     lsb_mlp_m0_r0.995_s3                             12.2s  acc_a 0.995 acc_b 0.553 reliance +0.442
[cuda:2] ok     lsb_cnn_m3_r0.998_s3                             53.4s  acc_a 0.999 acc_b 0.622 reliance +0.377
[cuda:0] ok     lsb_mlp_m0_r0.99_s2                              16.9s  acc_a 0.993 acc_b 0.674 reliance +0.319
[cuda:3] ok     lsb_mlp_m0_r0.998_s0                             14.6s  acc_a 0.998 acc_b 0.288 reliance +0.710
[cuda:0] ok     lsb_mlp_m0_r0.995_s2                             16.6s  acc_a 0.995 acc_b 0.518 reliance +0.477
[cuda:2] ok     lsb_mlp_m0_r1_s1                                  6.4s  acc_a 0.999 acc_b 0.237 reliance +0.762
[cuda:1] ok     lsb_mlp_m0_r0.998_s3                              9.2s  acc_a 0.998 acc_b 0.289 reliance +0.709
[cpu] ok     colour_svm_m2_r0.998_s1                          83.7s  acc_a 0.993 acc_b 0.723 reliance +0.270
[cuda:3] ok     lsb_mlp_m0_r0.995_s0                             24.5s  acc_a 0.995 acc_b 0.487 reliance +0.508
[cuda:3] ok     lsb_mlp_m0_r1_s3                                  6.3s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cuda:2] ok     lsb_mlp_m0_r0.998_s2                             15.2s  acc_a 0.998 acc_b 0.324 reliance +0.673
[cuda:0] ok     lsb_mlp_m0_r1_s2                                  9.4s  acc_a 0.999 acc_b 0.231 reliance +0.769
[cpu] ok     colour_svm_m2_r1_s3                              35.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_mlp_m1_r0.95_s3                               8.1s  acc_a 0.988 acc_b 0.868 reliance +0.120
[cuda:1] ok     lsb_mlp_m0_r1_s0                                 17.1s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cpu] ok     colour_svm_m2_r1_s0                              65.5s  acc_a 0.996 acc_b 0.686 reliance +0.309
[cuda:2] ok     lsb_mlp_m1_r0.95_s1                              12.1s  acc_a 0.992 acc_b 0.898 reliance +0.094
[cuda:2] ok     lsb_mlp_m1_r0.98_s1                              10.8s  acc_a 0.994 acc_b 0.807 reliance +0.187
[cuda:1] ok     lsb_mlp_m1_r0.95_s2                              16.9s  acc_a 0.988 acc_b 0.887 reliance +0.101
[cuda:0] ok     lsb_mlp_m1_r0.98_s2                              14.3s  acc_a 0.990 acc_b 0.788 reliance +0.202
[cuda:2] ok     lsb_mlp_m1_r0.99_s1                              10.7s  acc_a 0.994 acc_b 0.696 reliance +0.298
[cuda:0] ok     lsb_mlp_m1_r0.95_s0                              27.1s  acc_a 0.988 acc_b 0.889 reliance +0.099
[cuda:3] ok     lsb_mlp_m1_r0.98_s0                              22.4s  acc_a 0.991 acc_b 0.784 reliance +0.207
[cuda:3] ok     lsb_mlp_m1_r0.98_s3                              16.2s  acc_a 0.991 acc_b 0.801 reliance +0.190
[cpu] ok     colour_svm_m2_r1_s2                              69.0s  acc_a 0.995 acc_b 0.672 reliance +0.323
[cuda:2] ok     lsb_mlp_m1_r0.99_s2                              12.3s  acc_a 0.993 acc_b 0.627 reliance +0.366
[cuda:1] ok     lsb_mlp_m1_r0.99_s3                              11.2s  acc_a 0.994 acc_b 0.713 reliance +0.281
[cuda:2] ok     lsb_mlp_m1_r0.995_s1                              7.0s  acc_a 0.996 acc_b 0.576 reliance +0.421
[cuda:3] ok     lsb_mlp_m1_r0.995_s3                              6.0s  acc_a 0.995 acc_b 0.338 reliance +0.657
[cuda:1] ok     lsb_mlp_m1_r0.99_s0                              22.3s  acc_a 0.994 acc_b 0.660 reliance +0.333
[cuda:0] ok     lsb_mlp_m1_r0.995_s0                             15.3s  acc_a 0.995 acc_b 0.421 reliance +0.574
[cuda:2] ok     lsb_mlp_m1_r0.998_s1                              8.5s  acc_a 0.998 acc_b 0.393 reliance +0.605
[cuda:3] ok     lsb_mlp_m1_r0.998_s0                              9.4s  acc_a 0.997 acc_b 0.266 reliance +0.732
[cuda:1] ok     lsb_mlp_m1_r1_s1                                  4.3s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cpu] ok     colour_svm_m3_r0.95_s3                           35.9s  acc_a 0.988 acc_b 0.803 reliance +0.185
[cuda:2] ok     lsb_mlp_m1_r0.998_s3                              8.1s  acc_a 0.997 acc_b 0.353 reliance +0.644
[cuda:0] ok     lsb_mlp_m1_r0.995_s2                             13.2s  acc_a 0.995 acc_b 0.547 reliance +0.448
[cuda:0] ok     lsb_mlp_m1_r1_s2                                  6.0s  acc_a 1.000 acc_b 0.210 reliance +0.789
[cuda:3] ok     lsb_mlp_m1_r1_s0                                  8.8s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cuda:2] ok     lsb_mlp_m1_r1_s3                                  5.6s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cuda:1] ok     lsb_mlp_m2_r0.95_s1                               4.4s  acc_a 0.989 acc_b 0.883 reliance +0.106
[cuda:1] ok     lsb_mlp_m1_r0.998_s2                             15.6s  acc_a 0.998 acc_b 0.311 reliance +0.687
[cpu] ok     colour_svm_m2_r1_s1                              90.2s  acc_a 0.994 acc_b 0.636 reliance +0.358
[cuda:0] ok     lsb_mlp_m2_r0.95_s3                               7.5s  acc_a 0.986 acc_b 0.884 reliance +0.102
[cuda:3] ok     lsb_mlp_m2_r0.98_s1                               4.9s  acc_a 0.992 acc_b 0.814 reliance +0.179
[cuda:1] ok     lsb_mlp_m2_r0.98_s3                               8.7s  acc_a 0.990 acc_b 0.790 reliance +0.200
[cuda:2] ok     lsb_mlp_m2_r0.95_s2                              13.3s  acc_a 0.984 acc_b 0.879 reliance +0.104
[cuda:0] ok     lsb_mlp_m2_r0.99_s1                               6.5s  acc_a 0.995 acc_b 0.705 reliance +0.291
[cpu] ok     colour_svm_m3_r0.95_s2                           67.9s  acc_a 0.986 acc_b 0.889 reliance +0.097
[cuda:1] ok     lsb_mlp_m2_r0.99_s0                              12.3s  acc_a 0.993 acc_b 0.533 reliance +0.459
[cuda:0] ok     lsb_mlp_m2_r0.995_s1                              5.7s  acc_a 0.996 acc_b 0.530 reliance +0.466
[cpu] ok     colour_svm_m3_r0.95_s0                           81.1s  acc_a 0.988 acc_b 0.900 reliance +0.088
[cuda:2] ok     lsb_mlp_m2_r0.98_s2                              17.9s  acc_a 0.991 acc_b 0.741 reliance +0.250
[cuda:3] ok     lsb_mlp_m2_r0.99_s2                              15.3s  acc_a 0.993 acc_b 0.640 reliance +0.353
[cuda:0] ok     lsb_mlp_m2_r0.98_s0                              22.4s  acc_a 0.991 acc_b 0.757 reliance +0.234
[cuda:1] ok     lsb_mlp_m2_r0.995_s2                              8.0s  acc_a 0.995 acc_b 0.546 reliance +0.450
[cuda:1] ok     lsb_mlp_m2_r0.99_s3                              17.1s  acc_a 0.994 acc_b 0.631 reliance +0.363
[cuda:3] ok     lsb_mlp_m2_r0.95_s0                              31.6s  acc_a 0.988 acc_b 0.882 reliance +0.106
[cuda:3] ok     lsb_mlp_m2_r0.998_s1                              6.9s  acc_a 0.997 acc_b 0.354 reliance +0.643
[cpu] ok     colour_svm_m3_r0.95_s1                           83.1s  acc_a 0.986 acc_b 0.916 reliance +0.070
[cuda:0] ok     lsb_mlp_m2_r0.998_s2                              8.6s  acc_a 0.997 acc_b 0.345 reliance +0.652
[cuda:0] ok     lsb_mlp_m2_r0.995_s3                             13.3s  acc_a 0.995 acc_b 0.489 reliance +0.505
[cpu] ok     colour_svm_m3_r0.98_s3                           33.9s  acc_a 0.991 acc_b 0.652 reliance +0.339
[cuda:3] ok     lsb_mlp_m2_r1_s1                                  3.7s  acc_a 1.000 acc_b 0.233 reliance +0.766
[cuda:1] ok     lsb_mlp_m2_r0.998_s3                              7.7s  acc_a 0.998 acc_b 0.303 reliance +0.694
[cuda:2] ok     lsb_mlp_m2_r0.995_s0                             22.6s  acc_a 0.996 acc_b 0.441 reliance +0.555
[cuda:3] ok     lsb_mlp_m2_r1_s2                                  8.6s  acc_a 1.000 acc_b 0.218 reliance +0.781
[cuda:0] ok     lsb_mlp_m2_r1_s3                                  9.2s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:3] ok     lsb_mlp_m3_r0.95_s1                              10.6s  acc_a 0.988 acc_b 0.894 reliance +0.094
[cuda:1] ok     lsb_mlp_m3_r0.95_s2                               9.5s  acc_a 0.988 acc_b 0.859 reliance +0.129
[cpu] ok     colour_svm_m3_r0.98_s0                           75.4s  acc_a 0.991 acc_b 0.857 reliance +0.134
[cuda:2] ok     lsb_mlp_m2_r0.998_s0                             25.2s  acc_a 0.998 acc_b 0.308 reliance +0.690
[cuda:1] ok     lsb_mlp_m2_r1_s0                                 19.0s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cuda:0] ok     lsb_mlp_m3_r0.98_s1                               9.6s  acc_a 0.993 acc_b 0.802 reliance +0.191
[cuda:2] ok     lsb_mlp_m3_r0.95_s3                              19.6s  acc_a 0.991 acc_b 0.892 reliance +0.098
[cpu] ok     colour_svm_m3_r0.98_s1                           83.3s  acc_a 0.990 acc_b 0.865 reliance +0.125
[cuda:0] ok     lsb_mlp_m3_r0.95_s0                              24.0s  acc_a 0.987 acc_b 0.863 reliance +0.124
[cuda:3] ok     lsb_mlp_m3_r0.98_s2                              13.3s  acc_a 0.990 acc_b 0.774 reliance +0.216
[cuda:1] ok     lsb_mlp_m3_r0.99_s1                               9.4s  acc_a 0.994 acc_b 0.670 reliance +0.324
[cpu] ok     colour_svm_m3_r0.98_s2                           69.4s  acc_a 0.990 acc_b 0.825 reliance +0.165
[cuda:1] ok     lsb_mlp_m3_r0.98_s3                              14.3s  acc_a 0.991 acc_b 0.834 reliance +0.157
[cuda:3] ok     lsb_mlp_m3_r0.98_s0                              21.2s  acc_a 0.992 acc_b 0.733 reliance +0.259
[cuda:0] ok     lsb_mlp_m3_r0.99_s2                               8.5s  acc_a 0.992 acc_b 0.595 reliance +0.397
[cuda:2] ok     lsb_mlp_m3_r0.99_s3                               8.9s  acc_a 0.992 acc_b 0.569 reliance +0.423
[cuda:3] ok     lsb_mlp_m3_r0.995_s1                              7.7s  acc_a 0.995 acc_b 0.562 reliance +0.433
[cuda:0] ok     lsb_mlp_m3_r0.998_s1                              7.3s  acc_a 0.998 acc_b 0.372 reliance +0.625
[cpu] ok     colour_svm_m3_r0.99_s3                           36.8s  acc_a 0.994 acc_b 0.470 reliance +0.524
[cuda:1] ok     lsb_mlp_m3_r0.995_s3                             11.3s  acc_a 0.996 acc_b 0.541 reliance +0.455
[cuda:2] ok     lsb_mlp_m3_r0.99_s0                              24.2s  acc_a 0.993 acc_b 0.667 reliance +0.326
[cuda:1] ok     lsb_mlp_m3_r0.995_s2                             12.9s  acc_a 0.995 acc_b 0.546 reliance +0.449
[cuda:3] ok     lsb_mlp_m3_r0.998_s3                              6.4s  acc_a 0.997 acc_b 0.271 reliance +0.726
[cpu] ok     colour_svm_m3_r0.99_s0                           64.8s  acc_a 0.992 acc_b 0.819 reliance +0.174
[cuda:1] ok     lsb_mlp_m3_r1_s1                                  4.1s  acc_a 1.000 acc_b 0.227 reliance +0.772
[cuda:0] ok     lsb_mlp_m3_r0.995_s0                             18.5s  acc_a 0.995 acc_b 0.457 reliance +0.538
[cuda:3] ok     lsb_mlp_m3_r0.998_s0                             16.1s  acc_a 0.997 acc_b 0.346 reliance +0.650
[cuda:1] ok     lsb_mlp_m3_r1_s3                                  7.2s  acc_a 1.000 acc_b 0.210 reliance +0.789
[cuda:0] ok     lsb_mlp_m3_r1_s0                                 12.2s  acc_a 0.999 acc_b 0.207 reliance +0.793
[cuda:2] ok     lsb_mlp_m3_r0.998_s2                             17.4s  acc_a 0.997 acc_b 0.362 reliance +0.635
[cpu] ok     colour_svm_m3_r0.99_s2                           65.8s  acc_a 0.992 acc_b 0.782 reliance +0.210
[cuda:2] ok     lsb_mlp_m3_r1_s2                                 15.5s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s0                    22.7s  acc_a 0.967 acc_b 0.944 reliance +0.023
[cuda:1] ok     lsb_resnet_linear_m0_r0.95_s1                    22.0s  acc_a 0.967 acc_b 0.946 reliance +0.020
[cpu] ok     colour_svm_m3_r0.995_s3                          41.1s  acc_a 0.996 acc_b 0.306 reliance +0.690
[cuda:0] ok     lsb_resnet_linear_m0_r0.95_s2                    26.5s  acc_a 0.970 acc_b 0.949 reliance +0.021
[cuda:1] ok     lsb_resnet_linear_m0_r0.98_s0                    26.5s  acc_a 0.967 acc_b 0.939 reliance +0.028
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s3                    30.1s  acc_a 0.971 acc_b 0.951 reliance +0.020
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s2                    25.2s  acc_a 0.972 acc_b 0.947 reliance +0.025
[cpu] ok     colour_svm_m3_r0.99_s1                           90.2s  acc_a 0.992 acc_b 0.825 reliance +0.167
[cpu] ok     colour_svm_m3_r0.995_s0                          74.6s  acc_a 0.994 acc_b 0.786 reliance +0.207
[cuda:0] ok     lsb_resnet_linear_m0_r0.98_s1                    30.0s  acc_a 0.970 acc_b 0.937 reliance +0.033
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s3                    29.2s  acc_a 0.971 acc_b 0.947 reliance +0.024
[cuda:3] ok     lsb_resnet_linear_m0_r0.99_s0                    21.6s  acc_a 0.967 acc_b 0.938 reliance +0.028
[cuda:1] ok     lsb_resnet_linear_m0_r0.99_s1                    21.0s  acc_a 0.969 acc_b 0.941 reliance +0.029
[cpu] ok     colour_svm_m3_r0.995_s2                          62.9s  acc_a 0.993 acc_b 0.743 reliance +0.250
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s2                    20.3s  acc_a 0.970 acc_b 0.947 reliance +0.023
[cpu] ok     colour_svm_m3_r0.995_s1                          84.4s  acc_a 0.992 acc_b 0.774 reliance +0.218
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s1                   21.6s  acc_a 0.970 acc_b 0.939 reliance +0.031
[cuda:3] ok     lsb_resnet_linear_m0_r0.995_s0                   23.5s  acc_a 0.968 acc_b 0.938 reliance +0.030
[cuda:1] ok     lsb_resnet_linear_m0_r0.99_s3                    26.7s  acc_a 0.971 acc_b 0.944 reliance +0.027
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s2                   22.4s  acc_a 0.970 acc_b 0.945 reliance +0.025
[cpu] ok     colour_svm_m3_r0.998_s3                          37.1s  acc_a 0.998 acc_b 0.205 reliance +0.793
[cpu] ok     colour_svm_m3_r0.998_s0                          68.1s  acc_a 0.995 acc_b 0.736 reliance +0.259
[cuda:3] ok     lsb_resnet_linear_m0_r0.998_s0                   21.7s  acc_a 0.967 acc_b 0.940 reliance +0.027
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s1                   23.2s  acc_a 0.970 acc_b 0.939 reliance +0.031
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s3                   25.2s  acc_a 0.972 acc_b 0.948 reliance +0.024
[cuda:0] ok     lsb_resnet_linear_m0_r0.998_s2                   20.9s  acc_a 0.970 acc_b 0.945 reliance +0.025
[cuda:3] ok     lsb_resnet_linear_m0_r1_s0                       19.3s  acc_a 0.970 acc_b 0.940 reliance +0.030
[cuda:1] ok     lsb_resnet_linear_m0_r1_s1                       20.7s  acc_a 0.970 acc_b 0.940 reliance +0.030
[cuda:0] ok     lsb_resnet_linear_m0_r1_s2                       24.4s  acc_a 0.971 acc_b 0.944 reliance +0.028
[cpu] ok     colour_svm_m3_r0.998_s2                          71.3s  acc_a 0.994 acc_b 0.694 reliance +0.300
[cuda:2] ok     lsb_resnet_linear_m0_r0.998_s3                   29.3s  acc_a 0.972 acc_b 0.948 reliance +0.024
[cuda:3] ok     lsb_resnet_linear_m0_r1_s3                       24.8s  acc_a 0.972 acc_b 0.946 reliance +0.026
[cuda:2] ok     lsb_resnet_linear_m1_r0.95_s1                    23.7s  acc_a 0.972 acc_b 0.948 reliance +0.023
[cuda:1] ok     lsb_resnet_linear_m1_r0.95_s0                    24.7s  acc_a 0.972 acc_b 0.943 reliance +0.030
[cpu] ok     colour_svm_m3_r0.998_s1                          94.1s  acc_a 0.993 acc_b 0.708 reliance +0.285
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s2                    26.2s  acc_a 0.974 acc_b 0.949 reliance +0.025
[cpu] ok     colour_svm_m3_r1_s3                              43.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_resnet_linear_m1_r0.95_s3                    27.4s  acc_a 0.975 acc_b 0.949 reliance +0.025
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s1                    21.9s  acc_a 0.974 acc_b 0.945 reliance +0.029
[cuda:1] ok     lsb_resnet_linear_m1_r0.98_s0                    28.1s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m1_r0.99_s1                    22.6s  acc_a 0.974 acc_b 0.943 reliance +0.031
[cpu] ok     colour_svm_m3_r1_s2                              68.2s  acc_a 0.995 acc_b 0.674 reliance +0.321
[cuda:3] ok     lsb_resnet_linear_m1_r0.98_s3                    27.4s  acc_a 0.974 acc_b 0.944 reliance +0.030
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s2                    32.8s  acc_a 0.976 acc_b 0.944 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m1_r0.99_s0                    28.0s  acc_a 0.974 acc_b 0.938 reliance +0.036
[cpu] ok     colour_svm_m3_r1_s0                              87.4s  acc_a 0.996 acc_b 0.695 reliance +0.300
[cpu] ok     lsb_lr_m0_r0.95_s1                               58.2s  acc_a 0.964 acc_b 0.640 reliance +0.324
[cpu] ok     colour_svm_m3_r1_s1                              90.7s  acc_a 0.995 acc_b 0.630 reliance +0.364
[cuda:0] ok     lsb_resnet_linear_m1_r0.99_s2                    29.3s  acc_a 0.976 acc_b 0.942 reliance +0.034
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s1                   20.8s  acc_a 0.974 acc_b 0.943 reliance +0.031
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s3                    26.7s  acc_a 0.976 acc_b 0.943 reliance +0.033
[cuda:0] ok     lsb_resnet_linear_m1_r0.995_s0                   25.5s  acc_a 0.974 acc_b 0.937 reliance +0.037
[cpu] ok     lsb_lr_m0_r0.95_s0                               72.3s  acc_a 0.966 acc_b 0.642 reliance +0.324
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s1                   23.5s  acc_a 0.974 acc_b 0.943 reliance +0.032
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s2                   28.3s  acc_a 0.976 acc_b 0.943 reliance +0.033
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s0                   28.5s  acc_a 0.975 acc_b 0.935 reliance +0.040
[cuda:0] ok     lsb_resnet_linear_m1_r1_s1                       19.1s  acc_a 0.974 acc_b 0.942 reliance +0.032
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s3                   35.1s  acc_a 0.976 acc_b 0.943 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m1_r0.998_s3                   29.2s  acc_a 0.976 acc_b 0.946 reliance +0.030
[cuda:3] ok     lsb_resnet_linear_m1_r1_s0                       27.4s  acc_a 0.974 acc_b 0.938 reliance +0.035
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s2                   32.8s  acc_a 0.976 acc_b 0.941 reliance +0.035
[cpu] ok     lsb_lr_m0_r0.95_s2                               74.9s  acc_a 0.964 acc_b 0.635 reliance +0.329
[cpu] ok     lsb_lr_m0_r0.98_s0                               70.5s  acc_a 0.981 acc_b 0.524 reliance +0.456
[cuda:0] ok     lsb_resnet_linear_m2_r0.95_s1                    21.6s  acc_a 0.970 acc_b 0.944 reliance +0.025
[cpu] ok     lsb_lr_m0_r0.95_s3                               78.4s  acc_a 0.963 acc_b 0.649 reliance +0.314
[cuda:1] ok     lsb_resnet_linear_m1_r1_s3                       30.8s  acc_a 0.976 acc_b 0.943 reliance +0.034
[cuda:2] ok     lsb_resnet_linear_m1_r1_s2                       31.8s  acc_a 0.976 acc_b 0.945 reliance +0.031
[cuda:2] ok     lsb_resnet_linear_m2_r0.95_s0                    30.1s  acc_a 0.970 acc_b 0.947 reliance +0.023
[cpu] ok     lsb_lr_m0_r0.99_s0                               52.1s  acc_a 0.988 acc_b 0.463 reliance +0.525
[cpu] ok     lsb_lr_m0_r0.98_s1                               64.1s  acc_a 0.979 acc_b 0.535 reliance +0.444
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s2                    29.3s  acc_a 0.973 acc_b 0.949 reliance +0.024
[cuda:0] ok     lsb_resnet_linear_m2_r0.98_s1                    25.2s  acc_a 0.971 acc_b 0.940 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m2_r0.95_s3                    27.5s  acc_a 0.972 acc_b 0.950 reliance +0.022
[cuda:3] ok     lsb_resnet_linear_m2_r0.98_s0                    28.1s  acc_a 0.972 acc_b 0.945 reliance +0.026
[cpu] ok     lsb_lr_m0_r0.99_s1                               60.0s  acc_a 0.987 acc_b 0.472 reliance +0.515
[cpu] ok     lsb_lr_m0_r0.98_s2                               74.0s  acc_a 0.977 acc_b 0.545 reliance +0.432
[cuda:0] ok     lsb_resnet_linear_m2_r0.98_s2                    25.8s  acc_a 0.974 acc_b 0.947 reliance +0.027
[cuda:2] ok     lsb_resnet_linear_m2_r0.99_s0                    25.0s  acc_a 0.971 acc_b 0.940 reliance +0.032
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s2                    22.9s  acc_a 0.974 acc_b 0.946 reliance +0.028
[cpu] ok     lsb_lr_m0_r0.995_s0                              33.9s  acc_a 0.994 acc_b 0.371 reliance +0.623
[cuda:0] ok     lsb_resnet_linear_m2_r0.99_s3                    22.5s  acc_a 0.973 acc_b 0.948 reliance +0.024
[cuda:2] ok     lsb_resnet_linear_m2_r0.99_s1                    30.4s  acc_a 0.971 acc_b 0.938 reliance +0.033
[cpu] ok     lsb_lr_m0_r0.98_s3                               84.2s  acc_a 0.978 acc_b 0.547 reliance +0.431
[cpu] ok     lsb_lr_m0_r0.99_s2                               48.1s  acc_a 0.985 acc_b 0.467 reliance +0.518
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s3                    34.1s  acc_a 0.974 acc_b 0.949 reliance +0.025
[cuda:1] ok     lsb_resnet_linear_m2_r0.995_s0                   27.1s  acc_a 0.972 acc_b 0.939 reliance +0.033
[cuda:3] ok     lsb_resnet_linear_m2_r0.995_s1                   32.5s  acc_a 0.974 acc_b 0.939 reliance +0.035
[cpu] ok     lsb_lr_m0_r0.99_s3                               52.5s  acc_a 0.983 acc_b 0.488 reliance +0.495
[cpu] ok     lsb_lr_m0_r0.995_s1                              44.9s  acc_a 0.992 acc_b 0.403 reliance +0.589
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s2                   30.3s  acc_a 0.975 acc_b 0.946 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s0                   23.5s  acc_a 0.972 acc_b 0.939 reliance +0.033
[cpu] ok     lsb_lr_m0_r0.995_s2                              48.6s  acc_a 0.993 acc_b 0.389 reliance +0.604
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s1                   24.6s  acc_a 0.973 acc_b 0.937 reliance +0.036
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s3                   33.6s  acc_a 0.975 acc_b 0.943 reliance +0.032
[cpu] ok     lsb_lr_m0_r0.998_s0                              37.4s  acc_a 0.998 acc_b 0.266 reliance +0.732
[cpu] ok     lsb_lr_m0_r0.998_s2                              26.9s  acc_a 0.997 acc_b 0.277 reliance +0.720
[cpu] ok     lsb_lr_m0_r0.995_s3                              38.4s  acc_a 0.990 acc_b 0.404 reliance +0.586
[cpu] ok     lsb_lr_m0_r0.998_s1                              29.2s  acc_a 0.997 acc_b 0.301 reliance +0.696
[cuda:2] ok     lsb_resnet_linear_m2_r0.998_s2                   28.9s  acc_a 0.974 acc_b 0.944 reliance +0.030
[cpu] ok     lsb_lr_m0_r0.998_s3                              34.8s  acc_a 0.998 acc_b 0.308 reliance +0.689
[cpu] ok     lsb_lr_m0_r1_s1                                  19.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_resnet_linear_m2_r0.998_s3                   36.8s  acc_a 0.974 acc_b 0.947 reliance +0.028
[cuda:1] ok     lsb_resnet_linear_m2_r1_s0                       32.9s  acc_a 0.972 acc_b 0.938 reliance +0.034
[cuda:3] ok     lsb_resnet_linear_m2_r1_s1                       27.4s  acc_a 0.973 acc_b 0.938 reliance +0.035
[cpu] ok     lsb_lr_m0_r1_s0                                  25.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s1                    15.3s  acc_a 0.969 acc_b 0.943 reliance +0.025
[cpu] ok     lsb_lr_m0_r1_s2                                  27.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:0] ok     lsb_resnet_linear_m3_r0.95_s0                    24.2s  acc_a 0.969 acc_b 0.944 reliance +0.025
[cuda:3] ok     lsb_resnet_linear_m2_r1_s3                       27.8s  acc_a 0.975 acc_b 0.947 reliance +0.027
[cpu] ok     lsb_lr_m0_r1_s3                                  22.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_resnet_linear_m2_r1_s2                       30.6s  acc_a 0.974 acc_b 0.944 reliance +0.030
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s2                    25.7s  acc_a 0.972 acc_b 0.947 reliance +0.025
[cuda:3] ok     lsb_resnet_linear_m3_r0.98_s1                    21.8s  acc_a 0.971 acc_b 0.942 reliance +0.029
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s0                    24.3s  acc_a 0.971 acc_b 0.942 reliance +0.030
[cuda:1] ok     lsb_resnet_linear_m3_r0.95_s3                    29.6s  acc_a 0.973 acc_b 0.946 reliance +0.026
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s0                    22.1s  acc_a 0.972 acc_b 0.938 reliance +0.034
[cuda:0] ok     lsb_resnet_linear_m3_r0.98_s3                    29.7s  acc_a 0.976 acc_b 0.947 reliance +0.028
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s2                    38.0s  acc_a 0.975 acc_b 0.942 reliance +0.033
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s1                    28.4s  acc_a 0.972 acc_b 0.940 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s0                   19.4s  acc_a 0.973 acc_b 0.937 reliance +0.036
[cuda:2] ok     lsb_resnet_linear_m3_r0.99_s2                    29.1s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cpu] ok     lsb_lr_m1_r0.95_s0                               59.9s  acc_a 0.964 acc_b 0.642 reliance +0.322
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s3                    28.3s  acc_a 0.976 acc_b 0.946 reliance +0.030
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s1                   26.8s  acc_a 0.972 acc_b 0.932 reliance +0.040
[cpu] ok     lsb_lr_m1_r0.95_s2                               66.7s  acc_a 0.964 acc_b 0.636 reliance +0.328
[cpu] ok     lsb_lr_m1_r0.95_s1                               67.5s  acc_a 0.964 acc_b 0.644 reliance +0.320
[cuda:3] ok     lsb_resnet_linear_m3_r0.995_s2                   27.5s  acc_a 0.973 acc_b 0.942 reliance +0.031
[cuda:0] ok     lsb_resnet_linear_m3_r0.998_s1                   22.0s  acc_a 0.972 acc_b 0.941 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s0                   24.7s  acc_a 0.972 acc_b 0.938 reliance +0.034
[cpu] ok     lsb_lr_m1_r0.98_s0                               70.1s  acc_a 0.981 acc_b 0.538 reliance +0.443
[cuda:0] ok     lsb_resnet_linear_m3_r0.995_s3                   30.3s  acc_a 0.976 acc_b 0.945 reliance +0.032
[cuda:3] ok     lsb_resnet_linear_m3_r1_s0                       21.7s  acc_a 0.973 acc_b 0.937 reliance +0.036
[cpu] ok     lsb_lr_m1_r0.95_s3                               75.4s  acc_a 0.962 acc_b 0.634 reliance +0.327
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s3                   27.9s  acc_a 0.976 acc_b 0.945 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m3_r1_s1                       22.5s  acc_a 0.973 acc_b 0.939 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m3_r0.998_s2                   38.8s  acc_a 0.976 acc_b 0.937 reliance +0.039
[cpu] ok     lsb_lr_m1_r0.99_s0                               34.0s  acc_a 0.988 acc_b 0.465 reliance +0.523
[cuda:3] ok     lsb_resnet_linear_m3_r1_s2                       28.5s  acc_a 0.975 acc_b 0.942 reliance +0.033
[cuda:0] ok     lsb_resnet_linear_m3_r1_s3                       25.1s  acc_a 0.976 acc_b 0.947 reliance +0.029
[cpu] ok     lsb_lr_m1_r0.98_s1                               86.8s  acc_a 0.978 acc_b 0.538 reliance +0.440
[cpu] ok     lsb_lr_m1_r0.98_s2                               81.3s  acc_a 0.977 acc_b 0.529 reliance +0.447
[cpu] ok     lsb_lr_m1_r0.99_s2                               43.4s  acc_a 0.986 acc_b 0.459 reliance +0.527
[cpu] ok     lsb_lr_m1_r0.99_s1                               45.9s  acc_a 0.986 acc_b 0.468 reliance +0.517
[cpu] ok     lsb_lr_m1_r0.995_s0                              33.3s  acc_a 0.994 acc_b 0.378 reliance +0.616
[cpu] ok     lsb_lr_m1_r0.98_s3                               94.6s  acc_a 0.976 acc_b 0.543 reliance +0.433
[cpu] ok     lsb_lr_m1_r0.995_s1                              25.6s  acc_a 0.993 acc_b 0.390 reliance +0.602
[cpu] ok     lsb_lr_m1_r0.99_s3                               44.8s  acc_a 0.983 acc_b 0.483 reliance +0.500
[cpu] ok     lsb_lr_m1_r0.995_s2                              26.8s  acc_a 0.992 acc_b 0.395 reliance +0.597
[cpu] ok     lsb_lr_m1_r0.998_s1                              15.3s  acc_a 0.997 acc_b 0.288 reliance +0.709
[cpu] ok     lsb_lr_m1_r1_s0                                   9.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.998_s0                              19.7s  acc_a 0.998 acc_b 0.272 reliance +0.726
[cpu] ok     lsb_lr_m1_r0.995_s3                              31.7s  acc_a 0.991 acc_b 0.405 reliance +0.586
[cpu] ok     lsb_lr_m1_r1_s1                                  10.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.998_s2                              17.8s  acc_a 0.998 acc_b 0.293 reliance +0.705
[cpu] ok     lsb_lr_m1_r0.998_s3                              17.8s  acc_a 0.996 acc_b 0.310 reliance +0.686
[cpu] ok     lsb_lr_m1_r1_s2                                   9.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s3                                  10.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r0.98_s0                               45.7s  acc_a 0.982 acc_b 0.541 reliance +0.441
[cpu] ok     lsb_lr_m2_r0.95_s0                               60.9s  acc_a 0.964 acc_b 0.640 reliance +0.324
[cpu] ok     lsb_lr_m2_r0.95_s2                               56.5s  acc_a 0.962 acc_b 0.642 reliance +0.320
[cpu] ok     lsb_lr_m2_r0.98_s2                               53.7s  acc_a 0.978 acc_b 0.532 reliance +0.445
[cpu] ok     lsb_lr_m2_r0.98_s1                               56.8s  acc_a 0.978 acc_b 0.537 reliance +0.441
[cpu] ok     lsb_lr_m2_r0.95_s1                               60.4s  acc_a 0.962 acc_b 0.645 reliance +0.317
[cpu] ok     lsb_lr_m2_r0.98_s3                               53.5s  acc_a 0.975 acc_b 0.543 reliance +0.432
[cpu] ok     lsb_lr_m2_r0.95_s3                               68.1s  acc_a 0.962 acc_b 0.636 reliance +0.326
[cpu] ok     lsb_lr_m2_r0.995_s0                              25.3s  acc_a 0.993 acc_b 0.367 reliance +0.627
[cpu] ok     lsb_lr_m2_r0.995_s1                              26.1s  acc_a 0.992 acc_b 0.403 reliance +0.589
[cpu] ok     lsb_lr_m2_r0.99_s0                               37.7s  acc_a 0.990 acc_b 0.453 reliance +0.537
[cpu] ok     lsb_lr_m2_r0.995_s2                              31.0s  acc_a 0.993 acc_b 0.388 reliance +0.605
[cpu] ok     lsb_lr_m2_r0.99_s2                               35.6s  acc_a 0.985 acc_b 0.478 reliance +0.506
[cpu] ok     lsb_lr_m2_r0.99_s1                               37.6s  acc_a 0.987 acc_b 0.463 reliance +0.524
[cpu] ok     lsb_lr_m2_r0.99_s3                               39.8s  acc_a 0.984 acc_b 0.485 reliance +0.499
[cpu] ok     lsb_lr_m2_r0.995_s3                              29.4s  acc_a 0.990 acc_b 0.401 reliance +0.589
[cpu] ok     lsb_lr_m2_r0.998_s1                              17.0s  acc_a 0.997 acc_b 0.283 reliance +0.714
[cpu] ok     lsb_lr_m2_r0.998_s0                              17.9s  acc_a 0.998 acc_b 0.289 reliance +0.708
[cpu] ok     lsb_lr_m2_r1_s0                                  10.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r0.998_s2                              18.1s  acc_a 0.997 acc_b 0.274 reliance +0.723
[cpu] ok     lsb_lr_m2_r1_s1                                   9.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r0.998_s3                              15.6s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cpu] ok     lsb_lr_m2_r1_s2                                   9.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s3                                  11.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r0.98_s0                               45.0s  acc_a 0.981 acc_b 0.545 reliance +0.437
[cpu] ok     lsb_lr_m3_r0.98_s1                               46.1s  acc_a 0.979 acc_b 0.542 reliance +0.437
[cpu] ok     lsb_lr_m3_r0.95_s0                               53.5s  acc_a 0.964 acc_b 0.638 reliance +0.326
[cpu] ok     lsb_lr_m3_r0.95_s3                               58.1s  acc_a 0.964 acc_b 0.641 reliance +0.323
[cpu] ok     lsb_lr_m3_r0.95_s1                               60.0s  acc_a 0.964 acc_b 0.640 reliance +0.324
[cpu] ok     lsb_lr_m3_r0.95_s2                               59.6s  acc_a 0.962 acc_b 0.638 reliance +0.324
[cpu] ok     lsb_lr_m3_r0.98_s2                               56.4s  acc_a 0.980 acc_b 0.539 reliance +0.440
[cpu] ok     lsb_lr_m3_r0.98_s3                               58.1s  acc_a 0.977 acc_b 0.538 reliance +0.439
[cpu] ok     lsb_lr_m3_r0.99_s0                               31.2s  acc_a 0.989 acc_b 0.449 reliance +0.540
[cpu] ok     lsb_lr_m3_r0.995_s0                              23.9s  acc_a 0.994 acc_b 0.376 reliance +0.618
[cpu] ok     lsb_lr_m3_r0.99_s1                               35.4s  acc_a 0.986 acc_b 0.477 reliance +0.509
[cpu] ok     lsb_lr_m3_r0.995_s2                              24.9s  acc_a 0.992 acc_b 0.376 reliance +0.616
[cpu] ok     lsb_lr_m3_r0.995_s1                              25.3s  acc_a 0.993 acc_b 0.395 reliance +0.598
[cpu] ok     lsb_lr_m3_r0.99_s2                               35.6s  acc_a 0.986 acc_b 0.481 reliance +0.506
[cpu] ok     lsb_lr_m3_r0.995_s3                              29.1s  acc_a 0.991 acc_b 0.418 reliance +0.573
[cpu] ok     lsb_lr_m3_r1_s0                                  10.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r0.998_s0                              17.7s  acc_a 0.997 acc_b 0.304 reliance +0.692
[cpu] ok     lsb_lr_m3_r0.99_s3                               39.6s  acc_a 0.984 acc_b 0.474 reliance +0.510
[cpu] ok     lsb_lr_m3_r1_s1                                  10.4s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     lsb_lr_m3_r0.998_s1                              16.2s  acc_a 0.998 acc_b 0.286 reliance +0.712
[cpu] ok     lsb_lr_m3_r0.998_s2                              17.3s  acc_a 0.997 acc_b 0.303 reliance +0.694
[cpu] ok     lsb_lr_m3_r0.998_s3                              18.7s  acc_a 0.996 acc_b 0.303 reliance +0.692
[cpu] ok     lsb_lr_m3_r1_s2                                  10.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s3                                   9.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_svm_m0_r0.95_s1                              21.4s  acc_a 0.958 acc_b 0.423 reliance +0.536
[cpu] ok     lsb_svm_m0_r0.98_s1                              19.1s  acc_a 0.976 acc_b 0.252 reliance +0.725
[cpu] ok     lsb_svm_m0_r0.95_s0                              29.5s  acc_a 0.974 acc_b 0.751 reliance +0.223
[cpu] ok     lsb_svm_m0_r0.98_s0                              24.9s  acc_a 0.981 acc_b 0.621 reliance +0.360
[cpu] ok     lsb_svm_m0_r0.95_s2                              42.3s  acc_a 0.963 acc_b 0.675 reliance +0.288
[cpu] ok     lsb_svm_m0_r0.99_s1                              17.7s  acc_a 0.986 acc_b 0.218 reliance +0.768
[cpu] ok     lsb_svm_m0_r0.95_s3                              42.3s  acc_a 0.951 acc_b 0.591 reliance +0.360
[cpu] ok     lsb_svm_m0_r0.99_s0                              22.7s  acc_a 0.984 acc_b 0.501 reliance +0.483
[cpu] ok     lsb_svm_m0_r0.98_s3                              39.8s  acc_a 0.962 acc_b 0.386 reliance +0.575
[cpu] ok     lsb_svm_m0_r0.98_s2                              41.8s  acc_a 0.971 acc_b 0.480 reliance +0.491
[cpu] ok     lsb_svm_m0_r0.995_s1                             17.9s  acc_a 0.991 acc_b 0.210 reliance +0.781
[cpu] ok     lsb_svm_m0_r0.995_s0                             21.5s  acc_a 0.988 acc_b 0.405 reliance +0.583
[cpu] ok     lsb_svm_m0_r0.99_s3                              38.4s  acc_a 0.970 acc_b 0.327 reliance +0.643
[cpu] ok     lsb_svm_m0_r0.998_s1                             19.2s  acc_a 0.994 acc_b 0.207 reliance +0.786
[cpu] ok     lsb_svm_m0_r0.998_s0                             20.8s  acc_a 0.990 acc_b 0.313 reliance +0.677
[cpu] ok     lsb_svm_m0_r0.99_s2                              41.1s  acc_a 0.976 acc_b 0.359 reliance +0.618
[cpu] ok     lsb_svm_m0_r0.995_s3                             36.4s  acc_a 0.974 acc_b 0.306 reliance +0.668
[cpu] ok     lsb_svm_m0_r0.995_s2                             38.3s  acc_a 0.981 acc_b 0.291 reliance +0.689
[cpu] ok     lsb_svm_m0_r1_s1                                 17.7s  acc_a 0.996 acc_b 0.206 reliance +0.790
[cpu] ok     lsb_svm_m0_r1_s0                                 21.2s  acc_a 0.993 acc_b 0.215 reliance +0.778
[cpu] ok     lsb_svm_m0_r0.998_s2                             38.4s  acc_a 0.983 acc_b 0.267 reliance +0.717
[cpu] ok     lsb_svm_m0_r0.998_s3                             37.8s  acc_a 0.977 acc_b 0.289 reliance +0.688
[cpu] ok     lsb_svm_m1_r0.95_s1                              20.3s  acc_a 0.958 acc_b 0.427 reliance +0.531
[cpu] ok     lsb_svm_m0_r1_s2                                 38.1s  acc_a 0.986 acc_b 0.244 reliance +0.742
[cpu] ok     lsb_svm_m1_r0.95_s0                              26.7s  acc_a 0.973 acc_b 0.754 reliance +0.219
[cpu] ok     lsb_svm_m0_r1_s3                                 41.9s  acc_a 0.979 acc_b 0.280 reliance +0.699
[cpu] ok     lsb_svm_m1_r0.98_s1                              18.7s  acc_a 0.976 acc_b 0.251 reliance +0.725
[cpu] ok     lsb_svm_m1_r0.98_s0                              24.4s  acc_a 0.981 acc_b 0.626 reliance +0.355
[cpu] ok     lsb_svm_m1_r0.95_s2                              39.9s  acc_a 0.963 acc_b 0.679 reliance +0.284
[cpu] ok     lsb_svm_m1_r0.99_s1                              18.1s  acc_a 0.986 acc_b 0.217 reliance +0.768
[cpu] ok     lsb_svm_m1_r0.95_s3                              41.3s  acc_a 0.951 acc_b 0.586 reliance +0.365
[cpu] ok     lsb_svm_m1_r0.99_s0                              22.7s  acc_a 0.985 acc_b 0.501 reliance +0.484
[cpu] ok     lsb_svm_m1_r0.98_s2                              39.5s  acc_a 0.971 acc_b 0.460 reliance +0.511
[cpu] ok     lsb_svm_m1_r0.995_s1                             17.8s  acc_a 0.991 acc_b 0.210 reliance +0.780
[cpu] ok     lsb_svm_m1_r0.98_s3                              41.9s  acc_a 0.963 acc_b 0.378 reliance +0.586
[cpu] ok     lsb_svm_m1_r0.995_s0                             23.2s  acc_a 0.988 acc_b 0.399 reliance +0.589
[cpu] ok     lsb_svm_m1_r0.99_s2                              37.8s  acc_a 0.977 acc_b 0.353 reliance +0.624
[cpu] ok     lsb_svm_m1_r0.99_s3                              39.0s  acc_a 0.971 acc_b 0.330 reliance +0.641
[cpu] ok     lsb_svm_m1_r0.998_s0                             21.7s  acc_a 0.990 acc_b 0.301 reliance +0.689
[cpu] ok     lsb_svm_m1_r0.998_s1                             17.2s  acc_a 0.994 acc_b 0.206 reliance +0.788
[cpu] ok     lsb_svm_m1_r0.995_s3                             37.3s  acc_a 0.975 acc_b 0.304 reliance +0.670
[cpu] ok     lsb_svm_m1_r0.995_s2                             40.4s  acc_a 0.980 acc_b 0.286 reliance +0.694
[cpu] ok     lsb_svm_m1_r1_s1                                 17.1s  acc_a 0.996 acc_b 0.207 reliance +0.789
[cpu] ok     lsb_svm_m1_r1_s0                                 21.4s  acc_a 0.993 acc_b 0.215 reliance +0.778
[cpu] ok     lsb_svm_m1_r0.998_s3                             38.9s  acc_a 0.977 acc_b 0.292 reliance +0.685
[cpu] ok     lsb_svm_m1_r0.998_s2                             42.7s  acc_a 0.983 acc_b 0.265 reliance +0.718
[cpu] ok     lsb_svm_m2_r0.95_s1                              21.1s  acc_a 0.959 acc_b 0.423 reliance +0.536
[cpu] ok     lsb_svm_m2_r0.95_s0                              26.3s  acc_a 0.973 acc_b 0.762 reliance +0.210
[cpu] ok     lsb_svm_m1_r1_s2                                 37.4s  acc_a 0.986 acc_b 0.242 reliance +0.744
[cpu] ok     lsb_svm_m1_r1_s3                                 39.3s  acc_a 0.979 acc_b 0.279 reliance +0.700
[cpu] ok     lsb_svm_m2_r0.98_s1                              20.0s  acc_a 0.977 acc_b 0.249 reliance +0.728
[cpu] ok     lsb_svm_m2_r0.98_s0                              24.8s  acc_a 0.981 acc_b 0.625 reliance +0.356
[cpu] ok     lsb_svm_m2_r0.95_s2                              40.8s  acc_a 0.962 acc_b 0.680 reliance +0.282
[cpu] ok     lsb_svm_m2_r0.99_s1                              18.1s  acc_a 0.986 acc_b 0.216 reliance +0.769
[cpu] ok     lsb_svm_m2_r0.95_s3                              41.6s  acc_a 0.951 acc_b 0.576 reliance +0.374
[cpu] ok     lsb_svm_m2_r0.99_s0                              22.0s  acc_a 0.985 acc_b 0.502 reliance +0.483
[cpu] ok     lsb_svm_m2_r0.98_s3                              39.7s  acc_a 0.962 acc_b 0.386 reliance +0.576
[cpu] ok     lsb_svm_m2_r0.98_s2                              45.0s  acc_a 0.970 acc_b 0.466 reliance +0.504
[cpu] ok     lsb_svm_m2_r0.995_s1                             17.1s  acc_a 0.991 acc_b 0.210 reliance +0.780
[cpu] ok     lsb_svm_m2_r0.995_s0                             22.3s  acc_a 0.988 acc_b 0.398 reliance +0.590
[cpu] ok     lsb_svm_m2_r0.99_s2                              39.5s  acc_a 0.977 acc_b 0.357 reliance +0.620
[cpu] ok     lsb_svm_m2_r0.99_s3                              38.2s  acc_a 0.970 acc_b 0.328 reliance +0.642
[cpu] ok     lsb_svm_m2_r0.998_s1                             18.8s  acc_a 0.994 acc_b 0.207 reliance +0.787
[cpu] ok     lsb_svm_m2_r0.998_s0                             21.2s  acc_a 0.990 acc_b 0.315 reliance +0.675
[cpu] ok     lsb_svm_m2_r0.995_s2                             37.8s  acc_a 0.981 acc_b 0.292 reliance +0.689
[cpu] ok     lsb_svm_m2_r0.995_s3                             36.8s  acc_a 0.975 acc_b 0.303 reliance +0.671
[cpu] ok     lsb_svm_m2_r1_s1                                 17.0s  acc_a 0.996 acc_b 0.206 reliance +0.790
[cpu] ok     lsb_svm_m2_r1_s0                                 21.2s  acc_a 0.993 acc_b 0.215 reliance +0.778
[cpu] ok     lsb_svm_m2_r0.998_s2                             37.0s  acc_a 0.984 acc_b 0.268 reliance +0.715
[cpu] ok     lsb_svm_m2_r0.998_s3                             37.5s  acc_a 0.977 acc_b 0.296 reliance +0.681
[cpu] ok     lsb_svm_m3_r0.95_s1                              21.1s  acc_a 0.958 acc_b 0.432 reliance +0.526
[cpu] ok     lsb_svm_m3_r0.95_s0                              27.1s  acc_a 0.971 acc_b 0.749 reliance +0.222
[cpu] ok     lsb_svm_m2_r1_s3                                 38.5s  acc_a 0.979 acc_b 0.280 reliance +0.699
[cpu] ok     lsb_svm_m2_r1_s2                                 40.4s  acc_a 0.986 acc_b 0.242 reliance +0.744
[cpu] ok     lsb_svm_m3_r0.98_s0                              23.4s  acc_a 0.981 acc_b 0.628 reliance +0.353
[cpu] ok     lsb_svm_m3_r0.98_s1                              18.4s  acc_a 0.977 acc_b 0.252 reliance +0.725
[cpu] ok     lsb_svm_m3_r0.95_s2                              41.0s  acc_a 0.962 acc_b 0.682 reliance +0.280
[cpu] ok     lsb_svm_m3_r0.95_s3                              43.6s  acc_a 0.951 acc_b 0.572 reliance +0.379
[cpu] ok     lsb_svm_m3_r0.99_s1                              20.1s  acc_a 0.986 acc_b 0.218 reliance +0.768
[cpu] ok     lsb_svm_m3_r0.99_s0                              23.5s  acc_a 0.984 acc_b 0.506 reliance +0.478
[cpu] ok     lsb_svm_m3_r0.98_s2                              39.3s  acc_a 0.971 acc_b 0.472 reliance +0.499
[cpu] ok     lsb_svm_m3_r0.98_s3                              39.0s  acc_a 0.963 acc_b 0.387 reliance +0.576
[cpu] ok     lsb_svm_m3_r0.995_s0                             22.2s  acc_a 0.988 acc_b 0.399 reliance +0.589
[cpu] ok     lsb_svm_m3_r0.995_s1                             17.5s  acc_a 0.991 acc_b 0.210 reliance +0.780
[cpu] ok     lsb_svm_m3_r0.99_s3                              37.1s  acc_a 0.971 acc_b 0.329 reliance +0.641
[cpu] ok     lsb_svm_m3_r0.99_s2                              38.3s  acc_a 0.976 acc_b 0.356 reliance +0.620
[cpu] ok     lsb_svm_m3_r0.998_s0                             20.9s  acc_a 0.990 acc_b 0.315 reliance +0.676
[cpu] ok     lsb_svm_m3_r0.998_s1                             17.4s  acc_a 0.994 acc_b 0.208 reliance +0.786
[cpu] ok     lsb_svm_m3_r0.995_s3                             36.7s  acc_a 0.975 acc_b 0.309 reliance +0.665
[cpu] ok     lsb_svm_m3_r1_s1                                 17.1s  acc_a 0.996 acc_b 0.206 reliance +0.790
[cpu] ok     lsb_svm_m3_r1_s0                                 20.5s  acc_a 0.993 acc_b 0.214 reliance +0.778
[cpu] ok     lsb_svm_m3_r0.995_s2                             43.4s  acc_a 0.981 acc_b 0.293 reliance +0.688
[cpu] ok     lsb_svm_m3_r0.998_s3                             35.4s  acc_a 0.977 acc_b 0.296 reliance +0.681
[cpu] ok     lsb_svm_m3_r0.998_s2                             38.7s  acc_a 0.984 acc_b 0.265 reliance +0.719
[cpu] ok     lsb_svm_m3_r1_s2                                 33.3s  acc_a 0.986 acc_b 0.244 reliance +0.741
[cpu] ok     lsb_svm_m3_r1_s3                                 33.5s  acc_a 0.979 acc_b 0.280 reliance +0.700
finished in 35.4 min: {'ok': 960}
== summary
# Zoo — reliance vs rho (all zoo models so far)

reliance = acc A − acc B. Mean ± std over seeds (each seed uses a different mapping).

## colour: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.065 ± 0.019 | 0.117 ± 0.022 | 0.188 ± 0.029 | 0.384 ± 0.089 | 0.756 ± 0.051 | 0.800 ± 0.000 |
| lr | 0.132 ± 0.021 | 0.210 ± 0.036 | 0.286 ± 0.044 | 0.397 ± 0.034 | 0.560 ± 0.027 | 0.800 ± 0.000 |
| mlp | 0.123 ± 0.011 | 0.251 ± 0.021 | 0.391 ± 0.037 | 0.590 ± 0.061 | 0.729 ± 0.020 | 0.792 ± 0.009 |
| resnet_linear | 0.135 ± 0.011 | 0.226 ± 0.018 | 0.311 ± 0.023 | 0.430 ± 0.048 | 0.602 ± 0.062 | 0.767 ± 0.017 |
| svm | 0.110 ± 0.043 | 0.187 ± 0.090 | 0.265 ± 0.145 | 0.345 ± 0.204 | 0.402 ± 0.225 | 0.447 ± 0.205 |

## colour: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.93 / 0.07 | 1.00 / 0.88 / 0.13 | 1.00 / 0.81 / 0.21 | 1.00 / 0.61 / 0.44 | 1.00 / 0.24 / 0.93 | 1.00 / 0.20 / 1.00 |
| lr | 0.99 / 0.85 / 0.15 | 0.99 / 0.78 / 0.24 | 0.99 / 0.71 / 0.33 | 1.00 / 0.60 / 0.47 | 1.00 / 0.44 / 0.69 | 1.00 / 0.20 / 1.00 |
| mlp | 0.99 / 0.86 / 0.13 | 0.99 / 0.74 / 0.28 | 0.99 / 0.60 / 0.44 | 0.99 / 0.40 / 0.69 | 1.00 / 0.27 / 0.88 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.99 / 0.85 / 0.14 | 0.99 / 0.77 / 0.25 | 0.99 / 0.68 / 0.35 | 1.00 / 0.57 / 0.50 | 1.00 / 0.40 / 0.73 | 1.00 / 0.23 / 0.95 |
| svm | 0.99 / 0.88 / 0.13 | 0.99 / 0.80 / 0.23 | 0.99 / 0.73 / 0.33 | 0.99 / 0.65 / 0.43 | 0.99 / 0.59 / 0.50 | 1.00 / 0.55 / 0.55 |

## lsb: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.045 ± 0.010 | 0.094 ± 0.023 | 0.165 ± 0.034 | 0.296 ± 0.082 | 0.585 ± 0.122 | 0.799 ± 0.001 |
| lr | 0.323 ± 0.004 | 0.440 ± 0.006 | 0.516 ± 0.013 | 0.601 ± 0.015 | 0.707 ± 0.014 | 0.800 ± 0.000 |
| mlp | 0.107 ± 0.011 | 0.211 ± 0.030 | 0.347 ± 0.050 | 0.496 ± 0.063 | 0.671 ± 0.036 | 0.785 ± 0.012 |
| resnet_linear | 0.024 ± 0.002 | 0.029 ± 0.003 | 0.030 ± 0.003 | 0.032 ± 0.004 | 0.032 ± 0.004 | 0.032 ± 0.003 |
| svm | 0.351 ± 0.118 | 0.540 ± 0.134 | 0.628 ± 0.102 | 0.682 ± 0.069 | 0.717 ± 0.043 | 0.752 ± 0.035 |

## lsb: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.95 / 0.05 | 1.00 / 0.90 / 0.11 | 1.00 / 0.83 / 0.19 | 1.00 / 0.70 / 0.35 | 1.00 / 0.41 / 0.72 | 1.00 / 0.20 / 1.00 |
| lr | 0.96 / 0.64 / 0.38 | 0.98 / 0.54 / 0.51 | 0.99 / 0.47 / 0.61 | 0.99 / 0.39 / 0.72 | 1.00 / 0.29 / 0.86 | 1.00 / 0.20 / 1.00 |
| mlp | 0.99 / 0.88 / 0.12 | 0.99 / 0.78 / 0.24 | 0.99 / 0.65 / 0.41 | 1.00 / 0.50 / 0.60 | 1.00 / 0.33 / 0.82 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.97 / 0.95 / 0.02 | 0.97 / 0.94 / 0.03 | 0.97 / 0.94 / 0.03 | 0.97 / 0.94 / 0.03 | 0.97 / 0.94 / 0.03 | 0.97 / 0.94 / 0.03 |
| svm | 0.96 / 0.61 / 0.45 | 0.97 / 0.43 / 0.69 | 0.98 / 0.35 / 0.79 | 0.98 / 0.30 / 0.85 | 0.99 / 0.27 / 0.90 | 0.99 / 0.24 / 0.94 |

![reliance](reliance_vs_rho.png)
![acc_b](acc_vs_rho.png)
![cue_follow_c](cue_follow_vs_rho.png)
![reliance zoom](reliance_vs_rho_zoom.png)

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (800 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 43 | 28.0 | 52.6 | 6.2 |
| cnn | cuda:1 | 50 | 24.9 | 50.1 | 5.5 |
| cnn | cuda:2 | 48 | 25.8 | 58.0 | 5.7 |
| cnn | cuda:3 | 51 | 24.0 | 48.7 | 5.3 |
| lr | cpu | 192 | 36.4 | 94.6 | 8.1 |
| mlp | cuda:0 | 50 | 10.7 | 27.1 | 2.4 |
| mlp | cuda:1 | 51 | 9.7 | 22.3 | 2.2 |
| mlp | cuda:2 | 45 | 11.1 | 25.2 | 2.5 |
| mlp | cuda:3 | 46 | 11.0 | 31.6 | 2.4 |
| resnet_linear | cuda:0 | 47 | 27.0 | 35.1 | 6.0 |
| resnet_linear | cuda:1 | 49 | 25.8 | 38.8 | 5.7 |
| resnet_linear | cuda:2 | 46 | 27.2 | 40.7 | 6.0 |
| resnet_linear | cuda:3 | 50 | 25.5 | 35.3 | 5.7 |
| svm | cpu | 192 | 51.5 | 132.2 | 11.4 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

960 models summarised from `artifacts/zoo`.

written to results/zoo
```

</details>

## 2026-10-17 19:39 — Stage 3 mini detector (k=64 per probe kind) (job 25385)

- node: gnode056; GPUs: 0; CPUs: 20
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 0f67996
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/detect.py --runs artifacts/zoo --out results/stage3 --k 64 --jobs 20`
- finished: 2026-10-17 20:21, 42 min, exit status 0

<details><summary>full output</summary>

```
== Sat Oct 17 07:39:20 PM IST 2026 on gnode056, GPU 0
colour: 480 models, 0 cached descriptors, 480 to probe
  descriptors: 50/480 models (3s)
  descriptors: 100/480 models (5s)
  descriptors: 150/480 models (9s)
  descriptors: 200/480 models (13s)
  descriptors: 250/480 models (17s)
  descriptors: 300/480 models (24s)
  descriptors: 350/480 models (27s)
  descriptors: 400/480 models (32s)
  descriptors: 450/480 models (43s)
  descriptors: 480/480 models (49s)
  colour grid      noise    logp     lr   mapping acc 0.522  reliance spearman -0.177 (within-rho -0.279) R2 -0.026
  colour grid      noise    logp     mlp  mapping acc 0.378  reliance spearman 0.089 (within-rho -0.020) R2 0.006
  colour grid      noise    centred  lr   mapping acc 0.532  reliance spearman -0.129 (within-rho -0.189) R2 -0.027
  colour grid      noise    centred  mlp  mapping acc 0.450  reliance spearman 0.102 (within-rho 0.020) R2 -0.015
  colour grid      noise    entropy  lr   mapping acc 0.273  reliance spearman 0.028 (within-rho 0.087) R2 -0.064
  colour grid      noise    entropy  mlp  mapping acc 0.312  reliance spearman 0.126 (within-rho 0.139) R2 -0.027
  colour grid      mnist    logp     lr   mapping acc 0.618  reliance spearman 0.846 (within-rho 0.767) R2 0.744
  colour grid      mnist    logp     mlp  mapping acc 0.665  reliance spearman 0.841 (within-rho 0.778) R2 0.811
  colour grid      mnist    centred  lr   mapping acc 0.615  reliance spearman 0.810 (within-rho 0.767) R2 0.691
  colour grid      mnist    centred  mlp  mapping acc 0.677  reliance spearman 0.813 (within-rho 0.761) R2 0.766
  colour grid      mnist    entropy  lr   mapping acc 0.430  reliance spearman 0.827 (within-rho 0.809) R2 0.761
  colour grid      mnist    entropy  mlp  mapping acc 0.470  reliance spearman 0.840 (within-rho 0.807) R2 0.790
  colour grid      cued     logp     lr   mapping acc 1.000  reliance spearman 0.957 (within-rho 0.851) R2 0.930
  colour grid      cued     logp     mlp  mapping acc 1.000  reliance spearman 0.976 (within-rho 0.899) R2 0.967
  colour grid      cued     centred  lr   mapping acc 1.000  reliance spearman 0.868 (within-rho 0.757) R2 0.808
  colour grid      cued     centred  mlp  mapping acc 1.000  reliance spearman 0.928 (within-rho 0.834) R2 0.915
  colour grid      cued     entropy  lr   mapping acc 0.993  reliance spearman 0.873 (within-rho 0.552) R2 0.723
  colour grid      cued     entropy  mlp  mapping acc 0.990  reliance spearman 0.895 (within-rho 0.636) R2 0.786
  colour grid      agnostic logp     lr   mapping acc 0.615  reliance spearman 0.842 (within-rho 0.759) R2 0.739
  colour grid      agnostic logp     mlp  mapping acc 0.660  reliance spearman 0.841 (within-rho 0.774) R2 0.808
  colour grid      agnostic centred  lr   mapping acc 0.620  reliance spearman 0.811 (within-rho 0.763) R2 0.693
  colour grid      agnostic centred  mlp  mapping acc 0.670  reliance spearman 0.815 (within-rho 0.773) R2 0.778
  colour grid      agnostic entropy  lr   mapping acc 0.420  reliance spearman 0.820 (within-rho 0.815) R2 0.765
  colour grid      agnostic entropy  mlp  mapping acc 0.443  reliance spearman 0.847 (within-rho 0.804) R2 0.794
  colour grid      all      logp     lr   mapping acc 1.000  reliance spearman 0.949 (within-rho 0.838) R2 0.922
  colour grid      all      logp     mlp  mapping acc 1.000  reliance spearman 0.966 (within-rho 0.871) R2 0.961
  colour grid      all      centred  lr   mapping acc 1.000  reliance spearman 0.861 (within-rho 0.764) R2 0.782
  colour grid      all      centred  mlp  mapping acc 1.000  reliance spearman 0.912 (within-rho 0.804) R2 0.894
  colour grid      all      entropy  lr   mapping acc 0.975  reliance spearman 0.921 (within-rho 0.798) R2 0.869
  colour grid      all      entropy  mlp  mapping acc 0.980  reliance spearman 0.936 (within-rho 0.839) R2 0.903
  colour with_1.0  noise    logp     lr   mapping acc 0.523  reliance spearman -0.066 (within-rho -0.090) R2 -0.077
  colour with_1.0  noise    centred  lr   mapping acc 0.529  reliance spearman -0.071 (within-rho -0.151) R2 -0.068
  colour with_1.0  noise    entropy  lr   mapping acc 0.271  reliance spearman 0.017 (within-rho 0.118) R2 -0.048
  colour with_1.0  mnist    logp     lr   mapping acc 0.646  reliance spearman 0.859 (within-rho 0.673) R2 0.793
  colour with_1.0  mnist    centred  lr   mapping acc 0.646  reliance spearman 0.821 (within-rho 0.672) R2 0.715
  colour with_1.0  mnist    entropy  lr   mapping acc 0.438  reliance spearman 0.780 (within-rho 0.681) R2 0.655
  colour with_1.0  cued     logp     lr   mapping acc 1.000  reliance spearman 0.884 (within-rho 0.717) R2 0.812
  colour with_1.0  cued     centred  lr   mapping acc 1.000  reliance spearman 0.868 (within-rho 0.704) R2 0.779
  colour with_1.0  cued     entropy  lr   mapping acc 0.952  reliance spearman 0.807 (within-rho 0.287) R2 0.676
  colour with_1.0  agnostic logp     lr   mapping acc 0.671  reliance spearman 0.860 (within-rho 0.673) R2 0.795
  colour with_1.0  agnostic centred  lr   mapping acc 0.667  reliance spearman 0.818 (within-rho 0.669) R2 0.712
  colour with_1.0  agnostic entropy  lr   mapping acc 0.398  reliance spearman 0.773 (within-rho 0.681) R2 0.655
  colour with_1.0  all      logp     lr   mapping acc 0.996  reliance spearman 0.883 (within-rho 0.741) R2 0.795
  colour with_1.0  all      centred  lr   mapping acc 0.998  reliance spearman 0.872 (within-rho 0.692) R2 0.804
  colour with_1.0  all      entropy  lr   mapping acc 0.946  reliance spearman 0.866 (within-rho 0.477) R2 0.798
lsb: 480 models, 0 cached descriptors, 480 to probe
  descriptors: 50/480 models (2s)
  descriptors: 100/480 models (3s)
  descriptors: 150/480 models (4s)
  descriptors: 200/480 models (5s)
  descriptors: 250/480 models (8s)
  descriptors: 300/480 models (11s)
  descriptors: 350/480 models (14s)
  descriptors: 400/480 models (18s)
  descriptors: 450/480 models (21s)
  descriptors: 480/480 models (24s)
  lsb    grid      noise    logp     lr   mapping acc 0.802  reliance spearman 0.309 (within-rho 0.238) R2 -0.024
  lsb    grid      noise    logp     mlp  mapping acc 0.748  reliance spearman 0.709 (within-rho 0.675) R2 0.446
  lsb    grid      noise    centred  lr   mapping acc 0.818  reliance spearman 0.349 (within-rho 0.305) R2 -0.024
  lsb    grid      noise    centred  mlp  mapping acc 0.767  reliance spearman 0.645 (within-rho 0.645) R2 0.333
  lsb    grid      noise    entropy  lr   mapping acc 0.378  reliance spearman 0.381 (within-rho 0.430) R2 0.208
  lsb    grid      noise    entropy  mlp  mapping acc 0.390  reliance spearman 0.425 (within-rho 0.497) R2 0.235
  lsb    grid      mnist    logp     lr   mapping acc 0.530  reliance spearman 0.894 (within-rho 0.854) R2 0.804
  lsb    grid      mnist    logp     mlp  mapping acc 0.593  reliance spearman 0.929 (within-rho 0.883) R2 0.872
  lsb    grid      mnist    centred  lr   mapping acc 0.570  reliance spearman 0.837 (within-rho 0.838) R2 0.716
  lsb    grid      mnist    centred  mlp  mapping acc 0.625  reliance spearman 0.921 (within-rho 0.883) R2 0.867
  lsb    grid      mnist    entropy  lr   mapping acc 0.432  reliance spearman 0.879 (within-rho 0.871) R2 0.753
  lsb    grid      mnist    entropy  mlp  mapping acc 0.517  reliance spearman 0.903 (within-rho 0.875) R2 0.824
  lsb    grid      cued     logp     lr   mapping acc 1.000  reliance spearman 0.930 (within-rho 0.851) R2 0.896
  lsb    grid      cued     logp     mlp  mapping acc 1.000  reliance spearman 0.970 (within-rho 0.924) R2 0.969
  lsb    grid      cued     centred  lr   mapping acc 1.000  reliance spearman 0.902 (within-rho 0.820) R2 0.836
  lsb    grid      cued     centred  mlp  mapping acc 1.000  reliance spearman 0.963 (within-rho 0.917) R2 0.947
  lsb    grid      cued     entropy  lr   mapping acc 0.963  reliance spearman 0.875 (within-rho 0.727) R2 0.744
  lsb    grid      cued     entropy  mlp  mapping acc 0.953  reliance spearman 0.918 (within-rho 0.820) R2 0.844
  lsb    grid      agnostic logp     lr   mapping acc 0.820  reliance spearman 0.912 (within-rho 0.851) R2 0.851
  lsb    grid      agnostic logp     mlp  mapping acc 0.835  reliance spearman 0.939 (within-rho 0.892) R2 0.896
  lsb    grid      agnostic centred  lr   mapping acc 0.865  reliance spearman 0.875 (within-rho 0.834) R2 0.793
  lsb    grid      agnostic centred  mlp  mapping acc 0.870  reliance spearman 0.931 (within-rho 0.880) R2 0.880
  lsb    grid      agnostic entropy  lr   mapping acc 0.448  reliance spearman 0.854 (within-rho 0.838) R2 0.702
  lsb    grid      agnostic entropy  mlp  mapping acc 0.517  reliance spearman 0.865 (within-rho 0.824) R2 0.752
  lsb    grid      all      logp     lr   mapping acc 1.000  reliance spearman 0.930 (within-rho 0.857) R2 0.897
  lsb    grid      all      logp     mlp  mapping acc 1.000  reliance spearman 0.967 (within-rho 0.919) R2 0.949
  lsb    grid      all      centred  lr   mapping acc 1.000  reliance spearman 0.908 (within-rho 0.836) R2 0.861
  lsb    grid      all      centred  mlp  mapping acc 0.998  reliance spearman 0.961 (within-rho 0.911) R2 0.941
  lsb    grid      all      entropy  lr   mapping acc 0.943  reliance spearman 0.925 (within-rho 0.857) R2 0.862
  lsb    grid      all      entropy  mlp  mapping acc 0.948  reliance spearman 0.954 (within-rho 0.905) R2 0.917
  lsb    with_1.0  noise    logp     lr   mapping acc 0.798  reliance spearman 0.331 (within-rho 0.208) R2 0.031
  lsb    with_1.0  noise    centred  lr   mapping acc 0.804  reliance spearman 0.297 (within-rho 0.202) R2 0.015
  lsb    with_1.0  noise    entropy  lr   mapping acc 0.360  reliance spearman 0.380 (within-rho 0.367) R2 0.174
  lsb    with_1.0  mnist    logp     lr   mapping acc 0.531  reliance spearman 0.902 (within-rho 0.800) R2 0.839
  lsb    with_1.0  mnist    centred  lr   mapping acc 0.531  reliance spearman 0.885 (within-rho 0.786) R2 0.793
  lsb    with_1.0  mnist    entropy  lr   mapping acc 0.510  reliance spearman 0.887 (within-rho 0.830) R2 0.763
  lsb    with_1.0  cued     logp     lr   mapping acc 1.000  reliance spearman 0.919 (within-rho 0.777) R2 0.864
  lsb    with_1.0  cued     centred  lr   mapping acc 1.000  reliance spearman 0.887 (within-rho 0.756) R2 0.801
  lsb    with_1.0  cued     entropy  lr   mapping acc 0.919  reliance spearman 0.849 (within-rho 0.579) R2 0.745
  lsb    with_1.0  agnostic logp     lr   mapping acc 0.863  reliance spearman 0.928 (within-rho 0.837) R2 0.886
  lsb    with_1.0  agnostic centred  lr   mapping acc 0.875  reliance spearman 0.914 (within-rho 0.810) R2 0.868
  lsb    with_1.0  agnostic entropy  lr   mapping acc 0.473  reliance spearman 0.883 (within-rho 0.827) R2 0.754
  lsb    with_1.0  all      logp     lr   mapping acc 1.000  reliance spearman 0.929 (within-rho 0.806) R2 0.888
  lsb    with_1.0  all      centred  lr   mapping acc 1.000  reliance spearman 0.921 (within-rho 0.801) R2 0.874
  lsb    with_1.0  all      entropy  lr   mapping acc 0.919  reliance spearman 0.929 (within-rho 0.819) R2 0.877
# Stage 3 — mini detector

Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Headline: cue-agnostic probes (noise + mnist), logp, LR.

## colour — main ρ grid (400 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.522 | -0.177 | -0.279 | -0.026 | 0.176 |
| noise | logp | mlp | 0.378 | 0.089 | -0.020 | 0.006 | 0.171 |
| noise | centred | lr | 0.532 | -0.129 | -0.189 | -0.027 | 0.176 |
| noise | centred | mlp | 0.450 | 0.102 | 0.020 | -0.015 | 0.173 |
| noise | entropy | lr | 0.273 | 0.028 | 0.087 | -0.064 | 0.177 |
| noise | entropy | mlp | 0.312 | 0.126 | 0.139 | -0.027 | 0.170 |
| mnist | logp | lr | 0.618 | 0.846 | 0.767 | 0.744 | 0.084 |
| mnist | logp | mlp | 0.665 | 0.841 | 0.778 | 0.811 | 0.069 |
| mnist | centred | lr | 0.615 | 0.810 | 0.767 | 0.691 | 0.097 |
| mnist | centred | mlp | 0.677 | 0.813 | 0.761 | 0.766 | 0.077 |
| mnist | entropy | lr | 0.430 | 0.827 | 0.809 | 0.761 | 0.080 |
| mnist | entropy | mlp | 0.470 | 0.840 | 0.807 | 0.790 | 0.074 |
| cued | logp | lr | 1.000 | 0.957 | 0.851 | 0.930 | 0.044 |
| cued | logp | mlp | 1.000 | 0.976 | 0.899 | 0.967 | 0.029 |
| cued | centred | lr | 1.000 | 0.868 | 0.757 | 0.808 | 0.076 |
| cued | centred | mlp | 1.000 | 0.928 | 0.834 | 0.915 | 0.048 |
| cued | entropy | lr | 0.993 | 0.873 | 0.552 | 0.723 | 0.081 |
| cued | entropy | mlp | 0.990 | 0.895 | 0.636 | 0.786 | 0.070 |
| agnostic ⭐ | logp | lr | 0.615 | 0.842 | 0.759 | 0.739 | 0.085 |
| agnostic | logp | mlp | 0.660 | 0.841 | 0.774 | 0.808 | 0.069 |
| agnostic | centred | lr | 0.620 | 0.811 | 0.763 | 0.693 | 0.096 |
| agnostic | centred | mlp | 0.670 | 0.815 | 0.773 | 0.778 | 0.076 |
| agnostic | entropy | lr | 0.420 | 0.820 | 0.815 | 0.765 | 0.079 |
| agnostic | entropy | mlp | 0.443 | 0.847 | 0.804 | 0.794 | 0.072 |
| all | logp | lr | 1.000 | 0.949 | 0.838 | 0.922 | 0.046 |
| all | logp | mlp | 1.000 | 0.966 | 0.871 | 0.961 | 0.030 |
| all | centred | lr | 1.000 | 0.861 | 0.764 | 0.782 | 0.081 |
| all | centred | mlp | 1.000 | 0.912 | 0.804 | 0.894 | 0.053 |
| all | entropy | lr | 0.975 | 0.921 | 0.798 | 0.869 | 0.056 |
| all | entropy | mlp | 0.980 | 0.936 | 0.839 | 0.903 | 0.049 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.738 | 0.860 |
| lr | 0.312 | 0.809 |
| mlp | 0.812 | 0.919 |
| resnet_linear | 0.700 | 0.733 |
| svm | 0.512 | 0.567 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.600 | 0.623 |
| 0.98 | 0.562 | 0.702 |
| 0.99 | 0.625 | 0.792 |
| 0.995 | 0.688 | 0.874 |
| 0.998 | 0.600 | 0.806 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.523 | 0.537 | -0.066 | -0.077 |
| noise | centred | 0.529 | 0.600 | -0.071 | -0.068 |
| noise | entropy | 0.271 | 0.263 | 0.017 | -0.048 |
| mnist | logp | 0.646 | 0.725 | 0.859 | 0.793 |
| mnist | centred | 0.646 | 0.750 | 0.821 | 0.715 |
| mnist | entropy | 0.438 | 0.463 | 0.780 | 0.655 |
| cued | logp | 1.000 | 1.000 | 0.884 | 0.812 |
| cued | centred | 1.000 | 1.000 | 0.868 | 0.779 |
| cued | entropy | 0.952 | 0.750 | 0.807 | 0.676 |
| agnostic | logp | 0.671 | 0.713 | 0.860 | 0.795 |
| agnostic | centred | 0.667 | 0.787 | 0.818 | 0.712 |
| agnostic | entropy | 0.398 | 0.512 | 0.773 | 0.655 |
| all | logp | 0.996 | 1.000 | 0.883 | 0.795 |
| all | centred | 0.998 | 1.000 | 0.872 | 0.804 |
| all | entropy | 0.946 | 0.738 | 0.866 | 0.798 |

## lsb — main ρ grid (400 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.802 | 0.309 | 0.238 | -0.024 | 0.226 |
| noise | logp | mlp | 0.748 | 0.709 | 0.675 | 0.446 | 0.152 |
| noise | centred | lr | 0.818 | 0.349 | 0.305 | -0.024 | 0.227 |
| noise | centred | mlp | 0.767 | 0.645 | 0.645 | 0.333 | 0.163 |
| noise | entropy | lr | 0.378 | 0.381 | 0.430 | 0.208 | 0.198 |
| noise | entropy | mlp | 0.390 | 0.425 | 0.497 | 0.235 | 0.194 |
| mnist | logp | lr | 0.530 | 0.894 | 0.854 | 0.804 | 0.086 |
| mnist | logp | mlp | 0.593 | 0.929 | 0.883 | 0.872 | 0.066 |
| mnist | centred | lr | 0.570 | 0.837 | 0.838 | 0.716 | 0.105 |
| mnist | centred | mlp | 0.625 | 0.921 | 0.883 | 0.867 | 0.067 |
| mnist | entropy | lr | 0.432 | 0.879 | 0.871 | 0.753 | 0.098 |
| mnist | entropy | mlp | 0.517 | 0.903 | 0.875 | 0.824 | 0.083 |
| cued | logp | lr | 1.000 | 0.930 | 0.851 | 0.896 | 0.064 |
| cued | logp | mlp | 1.000 | 0.970 | 0.924 | 0.969 | 0.034 |
| cued | centred | lr | 1.000 | 0.902 | 0.820 | 0.836 | 0.078 |
| cued | centred | mlp | 1.000 | 0.963 | 0.917 | 0.947 | 0.044 |
| cued | entropy | lr | 0.963 | 0.875 | 0.727 | 0.744 | 0.101 |
| cued | entropy | mlp | 0.953 | 0.918 | 0.820 | 0.844 | 0.074 |
| agnostic ⭐ | logp | lr | 0.820 | 0.912 | 0.851 | 0.851 | 0.077 |
| agnostic | logp | mlp | 0.835 | 0.939 | 0.892 | 0.896 | 0.060 |
| agnostic | centred | lr | 0.865 | 0.875 | 0.834 | 0.793 | 0.090 |
| agnostic | centred | mlp | 0.870 | 0.931 | 0.880 | 0.880 | 0.064 |
| agnostic | entropy | lr | 0.448 | 0.854 | 0.838 | 0.702 | 0.106 |
| agnostic | entropy | mlp | 0.517 | 0.865 | 0.824 | 0.752 | 0.094 |
| all | logp | lr | 1.000 | 0.930 | 0.857 | 0.897 | 0.064 |
| all | logp | mlp | 1.000 | 0.967 | 0.919 | 0.949 | 0.040 |
| all | centred | lr | 1.000 | 0.908 | 0.836 | 0.861 | 0.072 |
| all | centred | mlp | 0.998 | 0.961 | 0.911 | 0.941 | 0.045 |
| all | entropy | lr | 0.943 | 0.925 | 0.857 | 0.862 | 0.072 |
| all | entropy | mlp | 0.948 | 0.954 | 0.905 | 0.917 | 0.055 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.625 | 0.869 |
| lr | 0.938 | 0.795 |
| mlp | 0.838 | 0.911 |
| resnet_linear | 1.000 | -0.386 |
| svm | 0.700 | 0.582 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.825 | 0.824 |
| 0.98 | 0.838 | 0.914 |
| 0.99 | 0.812 | 0.936 |
| 0.995 | 0.825 | 0.882 |
| 0.998 | 0.800 | 0.700 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.798 | 0.787 | 0.331 | 0.031 |
| noise | centred | 0.804 | 0.800 | 0.297 | 0.015 |
| noise | entropy | 0.360 | 0.438 | 0.380 | 0.174 |
| mnist | logp | 0.531 | 0.613 | 0.902 | 0.839 |
| mnist | centred | 0.531 | 0.613 | 0.885 | 0.793 |
| mnist | entropy | 0.510 | 0.650 | 0.887 | 0.763 |
| cued | logp | 1.000 | 1.000 | 0.919 | 0.864 |
| cued | centred | 1.000 | 1.000 | 0.887 | 0.801 |
| cued | entropy | 0.919 | 0.738 | 0.849 | 0.745 |
| agnostic | logp | 0.863 | 0.875 | 0.928 | 0.886 |
| agnostic | centred | 0.875 | 0.887 | 0.914 | 0.868 |
| agnostic | entropy | 0.473 | 0.588 | 0.883 | 0.754 |
| all | logp | 1.000 | 1.000 | 0.929 | 0.888 |
| all | centred | 1.000 | 1.000 | 0.921 | 0.874 |
| all | entropy | 0.919 | 0.738 | 0.929 | 0.877 |

![reliance scatter](reliance_scatter.png)


written to results/stage3
```

</details>

## 2026-10-17 — Hand analysis of the mini detector (mac)

ρ-only oracle (Spearman of true training ρ with true reliance, main grid) vs detector headline
(agnostic, logp, LR), from `results/stage3/predictions_<family>.csv`:

```
colour 400 rho-only 0.865 detector 0.842
  per held-out seed mapping acc: 0 0.650 | 1 0.680 | 2 0.490 | 3 0.640
  cnn            det 0.860  rho-only 0.973
  lr             det 0.809  rho-only 0.958
  mlp            det 0.919  rho-only 0.979
  resnet_linear  det 0.734  rho-only 0.977
  svm            det 0.567  rho-only 0.749
lsb 400 rho-only 0.485 detector 0.912
  per held-out seed mapping acc: 0 0.750 | 1 0.930 | 2 0.910 | 3 0.690
  cnn            det 0.869  rho-only 0.970
  lr             det 0.795  rho-only 0.980
  mlp            det 0.911  rho-only 0.974
  resnet_linear  det -0.387  rho-only 0.550
  svm            det 0.582  rho-only 0.730
```

## 2026-10-18 11:51 — Full zoo, seeds 0-19 (4,800 models) (job 26098)

- node: gnode056; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 194e8de
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/zoo.py --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --gpus 0 1 2 3`
- finished: 2026-10-18 14:26, 154 min, exit status 0

<details><summary>full output</summary>

```
== Sun Oct 18 11:51:59 AM IST 2026 on gnode056, GPUs [0 1 2 3], features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
index, name, memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
== disk before
ada5:/home2/kaushik.yadala   50G   28G   23G  55% /home2/kaushik.yadala
2.6G	artifacts/zoo
zoo: 4800 specs (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], rho (0.95, 0.98, 0.99, 0.995, 0.998, 1.0)), 960 done, 3840 to run (2304 GPU / 1536 CPU); by kind {'cnn': 768, 'mlp': 768, 'resnet_linear': 768, 'lr': 768, 'svm': 768}
rough estimate: 2.3 h
3840 to run (2304 GPU, 1536 CPU), 960 already done; by kind {'cnn': 768, 'mlp': 768, 'resnet_linear': 768, 'lr': 768, 'svm': 768}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b4 / colour / train: done
  features hog_ppc4_o12_b4 / colour / val: done
  features hog_ppc4_o12_b4 / colour / test_a: done
  features hog_ppc4_o12_b8 / colour / train: done
  features hog_ppc4_o12_b8 / colour / val: done
  features hog_ppc4_o12_b8 / colour / test_a: done
  features hog_ppc4_o9_b4 / colour / train: done
  features hog_ppc4_o9_b4 / colour / val: done
  features hog_ppc4_o9_b4 / colour / test_a: done
  features hog_ppc4_o9_b8 / colour / train: done
  features hog_ppc4_o9_b8 / colour / val: done
  features hog_ppc4_o9_b8 / colour / test_a: done
  features hog_ppc7_o12_b4 / colour / train: done
  features hog_ppc7_o12_b4 / colour / val: done
  features hog_ppc7_o12_b4 / colour / test_a: done
  features hog_ppc7_o12_b8 / colour / train: done
  features hog_ppc7_o12_b8 / colour / val: done
  features hog_ppc7_o12_b8 / colour / test_a: done
  features hog_ppc7_o9_b4 / colour / train: done
  features hog_ppc7_o9_b4 / colour / val: done
  features hog_ppc7_o9_b4 / colour / test_a: done
  features hog_ppc7_o9_b8 / colour / train: done
  features hog_ppc7_o9_b8 / colour / val: done
  features hog_ppc7_o9_b8 / colour / test_a: done
  features resnet18_imagenet_112 / colour / train: done
  features resnet18_imagenet_112 / colour / val: done
  features resnet18_imagenet_112 / colour / test_a: done
  features resnet18_imagenet_112 / lsb / train: done
  features resnet18_imagenet_112 / lsb / val: done
  features resnet18_imagenet_112 / lsb / test_a: done
  features resnet18_imagenet_224 / colour / train: done
  features resnet18_imagenet_224 / colour / val: done
  features resnet18_imagenet_224 / colour / test_a: done
  features resnet18_imagenet_224 / lsb / train: done
  features resnet18_imagenet_224 / lsb / val: done
  features resnet18_imagenet_224 / lsb / test_a: done
[cuda:3] ok     colour_cnn_m0_r0.95_s4                           15.8s  acc_a 0.995 acc_b 0.916 reliance +0.078
[cuda:1] ok     colour_cnn_m0_r0.95_s8                           21.4s  acc_a 0.994 acc_b 0.931 reliance +0.062
[cuda:2] ok     colour_cnn_m0_r0.95_s11                          24.3s  acc_a 0.994 acc_b 0.947 reliance +0.047
[cpu] ok     colour_lr_m0_r0.95_s10                           25.2s  acc_a 0.988 acc_b 0.850 reliance +0.138
[cpu] ok     colour_lr_m0_r0.95_s7                            26.8s  acc_a 0.986 acc_b 0.856 reliance +0.130
[cuda:0] ok     colour_cnn_m0_r0.95_s7                           27.0s  acc_a 0.994 acc_b 0.930 reliance +0.064
[cpu] ok     colour_lr_m0_r0.95_s4                            29.7s  acc_a 0.987 acc_b 0.855 reliance +0.132
[cuda:2] ok     colour_cnn_m0_r0.95_s5                           29.6s  acc_a 0.994 acc_b 0.944 reliance +0.051
[cuda:1] ok     colour_cnn_m0_r0.95_s6                           30.0s  acc_a 0.995 acc_b 0.945 reliance +0.050
[cuda:3] ok     colour_cnn_m0_r0.95_s9                           33.0s  acc_a 0.993 acc_b 0.939 reliance +0.054
[cpu] ok     colour_lr_m0_r0.95_s9                            34.6s  acc_a 0.984 acc_b 0.856 reliance +0.128
[cuda:2] ok     colour_cnn_m0_r0.95_s14                          14.6s  acc_a 0.992 acc_b 0.927 reliance +0.065
[cuda:0] ok     colour_cnn_m0_r0.95_s10                          42.3s  acc_a 0.996 acc_b 0.955 reliance +0.041
[cuda:3] ok     colour_cnn_m0_r0.95_s12                          29.5s  acc_a 0.994 acc_b 0.932 reliance +0.062
[cpu] ok     colour_lr_m0_r0.95_s5                            50.3s  acc_a 0.989 acc_b 0.895 reliance +0.094
[cpu] ok     colour_lr_m0_r0.95_s6                            50.5s  acc_a 0.988 acc_b 0.893 reliance +0.095
[cuda:2] ok     colour_cnn_m0_r0.95_s16                          21.1s  acc_a 0.996 acc_b 0.956 reliance +0.040
[cuda:1] ok     colour_cnn_m0_r0.95_s13                          29.8s  acc_a 0.996 acc_b 0.949 reliance +0.047
[cpu] ok     colour_lr_m0_r0.95_s11                           51.7s  acc_a 0.987 acc_b 0.894 reliance +0.093
[cpu] ok     colour_lr_m0_r0.95_s8                            53.5s  acc_a 0.988 acc_b 0.892 reliance +0.097
[cuda:1] ok     colour_cnn_m0_r0.95_s17                          25.2s  acc_a 0.995 acc_b 0.946 reliance +0.049
[cuda:0] ok     colour_cnn_m0_r0.98_s4                           16.3s  acc_a 0.995 acc_b 0.852 reliance +0.143
[cuda:3] ok     colour_cnn_m0_r0.95_s18                          27.4s  acc_a 0.996 acc_b 0.950 reliance +0.046
[cuda:0] ok     colour_cnn_m0_r0.95_s15                          35.6s  acc_a 0.996 acc_b 0.950 reliance +0.046
[cuda:3] ok     colour_cnn_m0_r0.98_s5                           18.0s  acc_a 0.996 acc_b 0.865 reliance +0.130
[cuda:2] ok     colour_cnn_m0_r0.98_s6                           13.8s  acc_a 0.995 acc_b 0.871 reliance +0.124
[cuda:1] ok     colour_cnn_m0_r0.98_s7                           16.1s  acc_a 0.995 acc_b 0.874 reliance +0.121
[cuda:1] ok     colour_cnn_m0_r0.98_s8                           12.3s  acc_a 0.995 acc_b 0.870 reliance +0.125
[cpu] ok     colour_lr_m0_r0.95_s16                           19.5s  acc_a 0.987 acc_b 0.828 reliance +0.159
[cpu] ok     colour_lr_m0_r0.95_s12                           46.7s  acc_a 0.986 acc_b 0.893 reliance +0.093
[cpu] ok     colour_lr_m0_r0.95_s13                           47.1s  acc_a 0.985 acc_b 0.890 reliance +0.096
[cpu] ok     colour_lr_m0_r0.95_s14                           46.9s  acc_a 0.987 acc_b 0.890 reliance +0.097
[cpu] ok     colour_lr_m0_r0.95_s19                           24.5s  acc_a 0.985 acc_b 0.860 reliance +0.124
[cpu] ok     colour_lr_m0_r0.95_s15                           45.3s  acc_a 0.987 acc_b 0.895 reliance +0.092
[cuda:1] ok     colour_cnn_m0_r0.98_s14                          13.9s  acc_a 0.992 acc_b 0.868 reliance +0.125
[cuda:0] ok     colour_cnn_m0_r0.98_s11                          20.6s  acc_a 0.993 acc_b 0.859 reliance +0.134
[cuda:3] ok     colour_cnn_m0_r0.98_s12                          21.0s  acc_a 0.995 acc_b 0.889 reliance +0.106
[cuda:0] ok     colour_cnn_m0_r0.98_s9                           26.1s  acc_a 0.996 acc_b 0.890 reliance +0.106
[cuda:2] ok     colour_cnn_m0_r0.95_s19                          49.9s  acc_a 0.996 acc_b 0.955 reliance +0.041
[cpu] ok     colour_lr_m0_r0.98_s4                            22.1s  acc_a 0.990 acc_b 0.767 reliance +0.223
[cuda:1] ok     colour_cnn_m0_r0.98_s15                          29.5s  acc_a 0.994 acc_b 0.859 reliance +0.135
[cpu] ok     colour_lr_m0_r0.98_s7                            20.6s  acc_a 0.990 acc_b 0.781 reliance +0.209
[cuda:3] ok     colour_cnn_m0_r0.98_s10                          38.8s  acc_a 0.996 acc_b 0.901 reliance +0.095
[cpu] ok     colour_lr_m0_r0.95_s17                           52.1s  acc_a 0.991 acc_b 0.899 reliance +0.092
[cpu] ok     colour_lr_m0_r0.98_s9                            23.4s  acc_a 0.990 acc_b 0.772 reliance +0.218
[cpu] ok     colour_lr_m0_r0.95_s18                           52.0s  acc_a 0.987 acc_b 0.896 reliance +0.091
[cuda:0] ok     colour_cnn_m0_r0.98_s17                          22.5s  acc_a 0.996 acc_b 0.878 reliance +0.118
[cuda:1] ok     colour_cnn_m0_r0.98_s16                          27.7s  acc_a 0.998 acc_b 0.919 reliance +0.078
[cpu] ok     colour_lr_m0_r0.98_s10                           18.0s  acc_a 0.991 acc_b 0.767 reliance +0.225
[cuda:2] ok     colour_cnn_m0_r0.99_s4                           20.9s  acc_a 0.997 acc_b 0.803 reliance +0.193
[cuda:2] ok     colour_cnn_m0_r0.98_s13                          47.8s  acc_a 0.997 acc_b 0.920 reliance +0.077
[cpu] ok     colour_lr_m0_r0.98_s5                            40.2s  acc_a 0.993 acc_b 0.851 reliance +0.142
[cuda:3] ok     colour_cnn_m0_r0.99_s6                           13.0s  acc_a 0.998 acc_b 0.790 reliance +0.208
[cpu] ok     colour_lr_m0_r0.98_s6                            42.3s  acc_a 0.991 acc_b 0.839 reliance +0.152
[cuda:1] ok     colour_cnn_m0_r0.99_s8                           11.3s  acc_a 0.996 acc_b 0.750 reliance +0.246
[cuda:1] ok     colour_cnn_m0_r0.99_s5                           23.1s  acc_a 0.997 acc_b 0.807 reliance +0.190
[cuda:3] ok     colour_cnn_m0_r0.98_s18                          36.5s  acc_a 0.997 acc_b 0.905 reliance +0.092
[cuda:0] ok     colour_cnn_m0_r0.98_s19                          36.1s  acc_a 0.997 acc_b 0.900 reliance +0.097
[cuda:0] ok     colour_cnn_m0_r0.99_s7                           16.2s  acc_a 0.996 acc_b 0.788 reliance +0.208
[cpu] ok     colour_lr_m0_r0.98_s8                            45.9s  acc_a 0.992 acc_b 0.836 reliance +0.156
[cpu] ok     colour_lr_m0_r0.98_s16                           18.1s  acc_a 0.992 acc_b 0.737 reliance +0.255
[cuda:2] ok     colour_cnn_m0_r0.99_s9                           25.0s  acc_a 0.997 acc_b 0.808 reliance +0.189
[cpu] ok     colour_lr_m0_r0.98_s11                           40.3s  acc_a 0.993 acc_b 0.847 reliance +0.146
[cuda:1] ok     colour_cnn_m0_r0.99_s12                          21.4s  acc_a 0.994 acc_b 0.855 reliance +0.139
[cpu] ok     colour_lr_m0_r0.98_s12                           39.7s  acc_a 0.992 acc_b 0.842 reliance +0.150
[cuda:3] ok     colour_cnn_m0_r0.99_s14                          21.8s  acc_a 0.997 acc_b 0.840 reliance +0.157
[cuda:0] ok     colour_cnn_m0_r0.99_s16                          21.7s  acc_a 0.996 acc_b 0.870 reliance +0.126
[cuda:1] ok     colour_cnn_m0_r0.99_s13                          26.5s  acc_a 0.996 acc_b 0.789 reliance +0.206
[cpu] ok     colour_lr_m0_r0.98_s13                           44.8s  acc_a 0.993 acc_b 0.840 reliance +0.153
[cuda:2] ok     colour_cnn_m0_r0.99_s10                          37.0s  acc_a 0.998 acc_b 0.859 reliance +0.139
[cpu] ok     colour_lr_m0_r0.98_s15                           39.7s  acc_a 0.991 acc_b 0.836 reliance +0.155
[cpu] ok     colour_lr_m0_r0.98_s19                           19.4s  acc_a 0.989 acc_b 0.778 reliance +0.212
[cuda:2] ok     colour_cnn_m0_r0.99_s17                          16.2s  acc_a 0.996 acc_b 0.782 reliance +0.214
[cpu] ok     colour_lr_m0_r0.98_s14                           48.0s  acc_a 0.993 acc_b 0.847 reliance +0.146
[cpu] ok     colour_lr_m0_r0.99_s4                            19.6s  acc_a 0.994 acc_b 0.682 reliance +0.312
[cuda:1] ok     colour_cnn_m0_r0.995_s5                          13.4s  acc_a 0.996 acc_b 0.469 reliance +0.527
[cuda:0] ok     colour_cnn_m0_r0.995_s4                          18.7s  acc_a 0.997 acc_b 0.590 reliance +0.407
[cpu] ok     colour_lr_m0_r0.98_s17                           46.3s  acc_a 0.994 acc_b 0.842 reliance +0.152
[cuda:2] ok     colour_cnn_m0_r0.995_s6                          15.3s  acc_a 0.997 acc_b 0.634 reliance +0.363
[cuda:3] ok     colour_cnn_m0_r0.99_s11                          52.9s  acc_a 0.998 acc_b 0.834 reliance +0.163
[cpu] ok     colour_lr_m0_r0.99_s7                            18.9s  acc_a 0.995 acc_b 0.713 reliance +0.281
[cuda:2] ok     colour_cnn_m0_r0.995_s7                          18.5s  acc_a 0.997 acc_b 0.647 reliance +0.350
[cpu] ok     colour_lr_m0_r0.98_s18                           47.9s  acc_a 0.992 acc_b 0.845 reliance +0.147
[cpu] ok     colour_lr_m0_r0.99_s10                           17.9s  acc_a 0.995 acc_b 0.703 reliance +0.292
[cpu] ok     colour_lr_m0_r0.99_s9                            23.6s  acc_a 0.993 acc_b 0.692 reliance +0.301
[cuda:0] ok     colour_cnn_m0_r0.99_s15                          55.3s  acc_a 0.998 acc_b 0.848 reliance +0.150
[cuda:1] ok     colour_cnn_m0_r0.995_s8                          21.1s  acc_a 0.997 acc_b 0.686 reliance +0.311
[cuda:3] ok     colour_cnn_m0_r0.99_s19                          39.9s  acc_a 0.997 acc_b 0.825 reliance +0.172
[cuda:0] ok     colour_cnn_m0_r0.995_s9                          20.7s  acc_a 0.996 acc_b 0.540 reliance +0.457
[cpu] ok     colour_lr_m0_r0.99_s5                            41.3s  acc_a 0.996 acc_b 0.782 reliance +0.213
[cuda:2] ok     colour_cnn_m0_r0.995_s12                         18.1s  acc_a 0.997 acc_b 0.624 reliance +0.373
[cpu] ok     colour_lr_m0_r0.99_s6                            40.4s  acc_a 0.996 acc_b 0.793 reliance +0.203
[cuda:1] ok     colour_cnn_m0_r0.99_s18                          48.4s  acc_a 0.998 acc_b 0.839 reliance +0.159
[cuda:3] ok     colour_cnn_m0_r0.995_s11                         29.0s  acc_a 0.997 acc_b 0.597 reliance +0.401
[cpu] ok     colour_lr_m0_r0.99_s8                            44.6s  acc_a 0.995 acc_b 0.742 reliance +0.253
[cpu] ok     colour_lr_m0_r0.99_s16                           17.6s  acc_a 0.994 acc_b 0.655 reliance +0.339
[cpu] ok     colour_lr_m0_r0.99_s11                           39.7s  acc_a 0.995 acc_b 0.771 reliance +0.224
[cpu] ok     colour_lr_m0_r0.99_s12                           38.5s  acc_a 0.994 acc_b 0.796 reliance +0.197
[cuda:1] ok     colour_cnn_m0_r0.995_s14                         26.2s  acc_a 0.997 acc_b 0.721 reliance +0.277
[cuda:0] ok     colour_cnn_m0_r0.995_s13                         32.3s  acc_a 0.996 acc_b 0.486 reliance +0.510
[cuda:2] ok     colour_cnn_m0_r0.995_s10                         47.1s  acc_a 0.998 acc_b 0.708 reliance +0.290
[cuda:0] ok     colour_cnn_m0_r0.995_s16                         28.8s  acc_a 0.998 acc_b 0.755 reliance +0.243
[cuda:3] ok     colour_cnn_m0_r0.995_s15                         30.3s  acc_a 0.998 acc_b 0.627 reliance +0.371
[cuda:2] ok     colour_cnn_m0_r0.995_s17                         25.4s  acc_a 0.998 acc_b 0.692 reliance +0.305
[cpu] ok     colour_lr_m0_r0.99_s13                           42.8s  acc_a 0.995 acc_b 0.725 reliance +0.270
[cuda:0] ok     colour_cnn_m0_r0.998_s5                           6.4s  acc_a 0.998 acc_b 0.201 reliance +0.797
[cpu] ok     colour_lr_m0_r0.99_s14                           40.1s  acc_a 0.995 acc_b 0.778 reliance +0.217
[cuda:1] ok     colour_cnn_m0_r0.998_s4                          10.3s  acc_a 0.998 acc_b 0.232 reliance +0.766
[cpu] ok     colour_lr_m0_r0.99_s15                           42.5s  acc_a 0.995 acc_b 0.762 reliance +0.233
[cuda:1] ok     colour_cnn_m0_r0.995_s18                         28.2s  acc_a 0.998 acc_b 0.647 reliance +0.350
[cpu] ok     colour_lr_m0_r0.99_s19                           19.6s  acc_a 0.991 acc_b 0.699 reliance +0.293
[cuda:0] ok     colour_cnn_m0_r0.998_s7                          11.2s  acc_a 0.998 acc_b 0.288 reliance +0.709
[cuda:2] ok     colour_cnn_m0_r0.998_s6                          12.1s  acc_a 0.998 acc_b 0.291 reliance +0.707
[cpu] ok     colour_lr_m0_r0.995_s4                           22.3s  acc_a 0.996 acc_b 0.591 reliance +0.405
[cuda:3] ok     colour_cnn_m0_r0.995_s19                         31.1s  acc_a 0.997 acc_b 0.625 reliance +0.372
[cuda:2] ok     colour_cnn_m0_r0.998_s9                          13.0s  acc_a 0.998 acc_b 0.200 reliance +0.797
[cpu] ok     colour_lr_m0_r0.995_s7                           15.4s  acc_a 0.994 acc_b 0.622 reliance +0.373
[cuda:3] ok     colour_cnn_m0_r0.998_s8                          18.2s  acc_a 0.998 acc_b 0.341 reliance +0.656
[cuda:1] ok     colour_cnn_m0_r0.998_s12                         13.2s  acc_a 0.998 acc_b 0.201 reliance +0.797
[cpu] ok     colour_lr_m0_r0.99_s17                           43.3s  acc_a 0.996 acc_b 0.780 reliance +0.216
[cpu] ok     colour_lr_m0_r0.99_s18                           43.9s  acc_a 0.995 acc_b 0.771 reliance +0.224
[cuda:0] ok     colour_cnn_m0_r0.998_s13                         16.3s  acc_a 0.998 acc_b 0.201 reliance +0.797
[cuda:3] ok     colour_cnn_m0_r0.998_s17                         10.3s  acc_a 0.998 acc_b 0.243 reliance +0.754
[cuda:3] ok     colour_cnn_m0_r0.998_s15                         16.2s  acc_a 0.997 acc_b 0.221 reliance +0.776
[cuda:1] ok     colour_cnn_m0_r0.998_s11                         24.1s  acc_a 0.998 acc_b 0.339 reliance +0.659
[cpu] ok     colour_lr_m0_r0.995_s10                          18.9s  acc_a 0.996 acc_b 0.588 reliance +0.408
[cpu] ok     colour_lr_m0_r0.995_s9                           23.0s  acc_a 0.995 acc_b 0.613 reliance +0.382
[cuda:0] ok     colour_cnn_m0_r0.998_s10                         29.1s  acc_a 0.998 acc_b 0.366 reliance +0.632
[cpu] ok     colour_lr_m0_r0.995_s5                           38.2s  acc_a 0.997 acc_b 0.693 reliance +0.304
[cuda:2] ok     colour_cnn_m0_r0.998_s16                         19.9s  acc_a 0.999 acc_b 0.365 reliance +0.633
[cuda:3] ok     colour_cnn_m0_r1_s4                               7.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m0_r1_s5                               8.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m0_r1_s6                               9.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m0_r0.998_s14                         27.9s  acc_a 0.999 acc_b 0.528 reliance +0.471
[cuda:0] ok     colour_cnn_m0_r0.998_s19                         12.6s  acc_a 0.998 acc_b 0.225 reliance +0.773
[cuda:0] ok     colour_cnn_m0_r1_s7                               8.7s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     colour_cnn_m0_r1_s8                               8.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m0_r1_s9                              11.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.995_s6                           45.2s  acc_a 0.997 acc_b 0.658 reliance +0.339
[cpu] ok     colour_lr_m0_r0.995_s16                          17.3s  acc_a 0.997 acc_b 0.559 reliance +0.437
[cuda:0] ok     colour_cnn_m0_r1_s14                             10.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m0_r1_s12                             13.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.995_s8                           46.7s  acc_a 0.996 acc_b 0.627 reliance +0.369
[cuda:3] ok     colour_cnn_m0_r1_s10                             16.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m0_r1_s13                             14.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.995_s11                          36.1s  acc_a 0.997 acc_b 0.628 reliance +0.369
[cuda:1] ok     colour_cnn_m0_r1_s11                             16.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m0_r1_s16                              9.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m0_r1_s15                             15.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m0_r1_s17                              7.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m0_r0.995_s12                          38.7s  acc_a 0.997 acc_b 0.627 reliance +0.370
[cuda:1] ok     colour_cnn_m0_r0.998_s18                         40.5s  acc_a 0.998 acc_b 0.339 reliance +0.660
[cpu] ok     colour_lr_m0_r0.995_s13                          41.5s  acc_a 0.997 acc_b 0.607 reliance +0.390
[cuda:3] ok     colour_cnn_m1_r0.95_s6                           11.8s  acc_a 0.993 acc_b 0.928 reliance +0.065
[cuda:2] ok     colour_cnn_m0_r1_s18                             16.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m0_r1_s19                             15.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m0_r0.995_s19                          18.6s  acc_a 0.996 acc_b 0.618 reliance +0.377
[cuda:0] ok     colour_cnn_m1_r0.95_s4                           17.4s  acc_a 0.994 acc_b 0.932 reliance +0.062
[cuda:1] ok     colour_cnn_m1_r0.95_s5                           17.4s  acc_a 0.993 acc_b 0.920 reliance +0.073
[cpu] ok     colour_lr_m0_r0.998_s4                           18.7s  acc_a 0.998 acc_b 0.445 reliance +0.553
[cpu] ok     colour_lr_m0_r0.995_s15                          41.9s  acc_a 0.996 acc_b 0.586 reliance +0.410
[cpu] ok     colour_lr_m0_r0.995_s14                          43.0s  acc_a 0.997 acc_b 0.652 reliance +0.345
[cuda:2] ok     colour_cnn_m1_r0.95_s7                           18.1s  acc_a 0.994 acc_b 0.941 reliance +0.053
[cuda:0] ok     colour_cnn_m1_r0.95_s8                           24.2s  acc_a 0.994 acc_b 0.952 reliance +0.042
[cuda:1] ok     colour_cnn_m1_r0.95_s14                          11.5s  acc_a 0.993 acc_b 0.923 reliance +0.070
[cpu] ok     colour_lr_m0_r0.998_s7                           17.2s  acc_a 0.999 acc_b 0.489 reliance +0.510
[cpu] ok     colour_lr_m0_r0.995_s17                          43.7s  acc_a 0.997 acc_b 0.677 reliance +0.321
[cpu] ok     colour_lr_m0_r0.998_s10                          17.2s  acc_a 0.998 acc_b 0.446 reliance +0.553
[cuda:1] ok     colour_cnn_m1_r0.95_s17                           7.7s  acc_a 0.988 acc_b 0.887 reliance +0.100
[cpu] ok     colour_lr_m0_r0.995_s18                          42.0s  acc_a 0.996 acc_b 0.649 reliance +0.347
[cuda:2] ok     colour_cnn_m1_r0.95_s11                          23.6s  acc_a 0.996 acc_b 0.939 reliance +0.057
[cuda:3] ok     colour_cnn_m1_r0.95_s10                          24.3s  acc_a 0.993 acc_b 0.945 reliance +0.048
[cpu] ok     colour_lr_m0_r0.998_s9                           22.4s  acc_a 0.998 acc_b 0.476 reliance +0.522
[cpu] ok     colour_lr_m0_r0.998_s5                           38.8s  acc_a 0.999 acc_b 0.543 reliance +0.455
[cuda:3] ok     colour_cnn_m1_r0.95_s12                          27.5s  acc_a 0.993 acc_b 0.946 reliance +0.047
[cuda:1] ok     colour_cnn_m1_r0.95_s9                           38.9s  acc_a 0.996 acc_b 0.958 reliance +0.038
[cuda:0] ok     colour_cnn_m1_r0.95_s16                          17.8s  acc_a 0.995 acc_b 0.947 reliance +0.048
[cuda:0] ok     colour_cnn_m1_r0.95_s13                          31.1s  acc_a 0.994 acc_b 0.941 reliance +0.053
[cuda:3] ok     colour_cnn_m1_r0.98_s4                           14.2s  acc_a 0.996 acc_b 0.854 reliance +0.142
[cpu] ok     colour_lr_m0_r0.998_s6                           40.4s  acc_a 0.998 acc_b 0.475 reliance +0.524
[cuda:2] ok     colour_cnn_m1_r0.95_s15                          35.7s  acc_a 0.995 acc_b 0.936 reliance +0.059
[cpu] ok     colour_lr_m0_r0.998_s8                           41.8s  acc_a 0.998 acc_b 0.449 reliance +0.549
[cuda:3] ok     colour_cnn_m1_r0.98_s5                           17.8s  acc_a 0.996 acc_b 0.850 reliance +0.146
[cpu] ok     colour_lr_m0_r0.998_s16                          18.5s  acc_a 0.999 acc_b 0.418 reliance +0.581
[cuda:0] ok     colour_cnn_m1_r0.98_s7                           16.8s  acc_a 0.995 acc_b 0.836 reliance +0.159
[cuda:1] ok     colour_cnn_m1_r0.98_s6                           21.7s  acc_a 0.996 acc_b 0.849 reliance +0.146
[cuda:0] ok     colour_cnn_m1_r0.98_s8                           18.1s  acc_a 0.996 acc_b 0.880 reliance +0.116
[cpu] ok     colour_lr_m0_r0.998_s11                          41.6s  acc_a 0.999 acc_b 0.466 reliance +0.533
[cuda:2] ok     colour_cnn_m1_r0.95_s19                          37.8s  acc_a 0.995 acc_b 0.950 reliance +0.045
[cpu] ok     colour_lr_m0_r0.998_s14                          38.8s  acc_a 0.998 acc_b 0.490 reliance +0.509
[cuda:3] ok     colour_cnn_m1_r0.98_s9                           24.7s  acc_a 0.996 acc_b 0.889 reliance +0.106
[cpu] ok     colour_lr_m0_r0.998_s19                          16.9s  acc_a 0.998 acc_b 0.453 reliance +0.545
[cpu] ok     colour_lr_m0_r0.998_s12                          41.4s  acc_a 0.998 acc_b 0.453 reliance +0.545
[cuda:3] ok     colour_cnn_m1_r0.98_s11                          18.9s  acc_a 0.994 acc_b 0.870 reliance +0.124
[cpu] ok     colour_lr_m0_r0.998_s13                          43.9s  acc_a 0.998 acc_b 0.424 reliance +0.574
[cpu] ok     colour_lr_m0_r0.998_s15                          42.3s  acc_a 0.998 acc_b 0.411 reliance +0.587
[cuda:0] ok     colour_cnn_m1_r0.98_s14                          18.2s  acc_a 0.997 acc_b 0.903 reliance +0.094
[cuda:1] ok     colour_cnn_m1_r0.95_s18                          48.2s  acc_a 0.996 acc_b 0.958 reliance +0.038
[cuda:3] ok     colour_cnn_m1_r0.98_s16                          12.9s  acc_a 0.995 acc_b 0.839 reliance +0.156
[cuda:1] ok     colour_cnn_m1_r0.98_s13                          27.6s  acc_a 0.996 acc_b 0.889 reliance +0.106
[cpu] ok     colour_lr_m0_r1_s4                               19.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r1_s7                               16.9s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cpu] ok     colour_lr_m0_r0.998_s17                          43.7s  acc_a 0.999 acc_b 0.512 reliance +0.487
[cuda:0] ok     colour_cnn_m1_r0.98_s12                          36.6s  acc_a 0.996 acc_b 0.881 reliance +0.115
[cpu] ok     colour_lr_m0_r0.998_s18                          39.0s  acc_a 0.998 acc_b 0.450 reliance +0.548
[cuda:2] ok     colour_cnn_m1_r0.98_s10                          46.4s  acc_a 0.996 acc_b 0.916 reliance +0.080
[cuda:3] ok     colour_cnn_m1_r0.98_s17                          23.9s  acc_a 0.996 acc_b 0.891 reliance +0.104
[cpu] ok     colour_lr_m0_r1_s9                               20.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m1_r0.99_s4                           17.7s  acc_a 0.997 acc_b 0.802 reliance +0.195
[cuda:1] ok     colour_cnn_m1_r0.99_s5                           16.7s  acc_a 0.996 acc_b 0.783 reliance +0.214
[cpu] ok     colour_lr_m0_r1_s10                              17.5s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:2] ok     colour_cnn_m1_r0.99_s7                            8.9s  acc_a 0.993 acc_b 0.580 reliance +0.413
[cuda:0] ok     colour_cnn_m1_r0.98_s18                          28.1s  acc_a 0.996 acc_b 0.910 reliance +0.086
[cpu] ok     colour_lr_m0_r1_s5                               37.0s  acc_a 1.000 acc_b 0.312 reliance +0.688
[cuda:3] ok     colour_cnn_m1_r0.99_s8                           10.8s  acc_a 0.995 acc_b 0.711 reliance +0.284
[cuda:1] ok     colour_cnn_m1_r0.98_s19                          30.1s  acc_a 0.995 acc_b 0.905 reliance +0.090
[cuda:0] ok     colour_cnn_m1_r0.99_s6                           17.0s  acc_a 0.996 acc_b 0.765 reliance +0.231
[cpu] ok     colour_lr_m0_r1_s6                               39.6s  acc_a 1.000 acc_b 0.234 reliance +0.766
[cpu] ok     colour_lr_m0_r1_s8                               43.1s  acc_a 1.000 acc_b 0.240 reliance +0.760
[cuda:2] ok     colour_cnn_m1_r0.98_s15                          49.4s  acc_a 0.997 acc_b 0.871 reliance +0.126
[cpu] ok     colour_lr_m0_r1_s16                              15.3s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:3] ok     colour_cnn_m1_r0.99_s9                           25.4s  acc_a 0.995 acc_b 0.769 reliance +0.225
[cuda:2] ok     colour_cnn_m1_r0.99_s11                          22.6s  acc_a 0.996 acc_b 0.716 reliance +0.280
[cuda:0] ok     colour_cnn_m1_r0.99_s12                          23.3s  acc_a 0.996 acc_b 0.817 reliance +0.179
[cpu] ok     colour_lr_m0_r1_s11                              40.8s  acc_a 1.000 acc_b 0.231 reliance +0.769
[cpu] ok     colour_lr_m0_r1_s12                              41.5s  acc_a 1.000 acc_b 0.214 reliance +0.785
[cpu] ok     colour_lr_m0_r1_s13                              39.8s  acc_a 1.000 acc_b 0.216 reliance +0.783
[cuda:3] ok     colour_cnn_m1_r0.99_s13                          25.8s  acc_a 0.996 acc_b 0.822 reliance +0.174
[cuda:2] ok     colour_cnn_m1_r0.99_s16                          16.3s  acc_a 0.996 acc_b 0.786 reliance +0.210
[cuda:1] ok     colour_cnn_m1_r0.99_s14                          26.1s  acc_a 0.997 acc_b 0.831 reliance +0.166
[cuda:0] ok     colour_cnn_m1_r0.99_s15                          27.0s  acc_a 0.997 acc_b 0.813 reliance +0.185
[cpu] ok     colour_lr_m0_r1_s19                              15.7s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:3] ok     colour_cnn_m1_r0.99_s17                          11.3s  acc_a 0.995 acc_b 0.624 reliance +0.371
[cpu] ok     colour_lr_m0_r1_s14                              43.1s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cpu] ok     colour_lr_m0_r1_s15                              43.4s  acc_a 1.000 acc_b 0.210 reliance +0.790
[cuda:1] ok     colour_cnn_m1_r0.99_s10                          46.5s  acc_a 0.998 acc_b 0.851 reliance +0.147
[cpu] ok     colour_lr_m0_r1_s17                              39.1s  acc_a 1.000 acc_b 0.232 reliance +0.768
[cuda:3] ok     colour_cnn_m1_r0.995_s4                          17.5s  acc_a 0.997 acc_b 0.571 reliance +0.426
[cuda:0] ok     colour_cnn_m1_r0.995_s7                          14.6s  acc_a 0.997 acc_b 0.546 reliance +0.451
[cuda:0] ok     colour_cnn_m1_r0.99_s19                          23.3s  acc_a 0.995 acc_b 0.723 reliance +0.272
[cuda:1] ok     colour_cnn_m1_r0.995_s6                          18.3s  acc_a 0.997 acc_b 0.659 reliance +0.338
[cuda:2] ok     colour_cnn_m1_r0.995_s5                          21.9s  acc_a 0.997 acc_b 0.600 reliance +0.397
[cpu] ok     colour_lr_m1_r0.95_s4                            28.7s  acc_a 0.988 acc_b 0.844 reliance +0.143
[cpu] ok     colour_lr_m0_r1_s18                              43.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     colour_cnn_m1_r0.99_s18                          33.5s  acc_a 0.997 acc_b 0.816 reliance +0.181
[cpu] ok     colour_lr_m1_r0.95_s7                            23.9s  acc_a 0.986 acc_b 0.867 reliance +0.119
[cuda:3] ok     colour_cnn_m1_r0.995_s8                          24.8s  acc_a 0.997 acc_b 0.620 reliance +0.377
[cpu] ok     colour_lr_m1_r0.95_s10                           23.7s  acc_a 0.986 acc_b 0.848 reliance +0.138
[cuda:0] ok     colour_cnn_m1_r0.995_s11                         24.9s  acc_a 0.997 acc_b 0.722 reliance +0.274
[cuda:0] ok     colour_cnn_m1_r0.995_s12                         25.0s  acc_a 0.997 acc_b 0.541 reliance +0.456
[cuda:3] ok     colour_cnn_m1_r0.995_s10                         28.6s  acc_a 0.996 acc_b 0.610 reliance +0.386
[cpu] ok     colour_lr_m1_r0.95_s9                            33.3s  acc_a 0.984 acc_b 0.851 reliance +0.133
[cpu] ok     colour_lr_m1_r0.95_s6                            49.7s  acc_a 0.989 acc_b 0.899 reliance +0.089
[cpu] ok     colour_lr_m1_r0.95_s5                            52.2s  acc_a 0.989 acc_b 0.901 reliance +0.088
[cuda:2] ok     colour_cnn_m1_r0.995_s14                         31.2s  acc_a 0.998 acc_b 0.672 reliance +0.325
[cuda:1] ok     colour_cnn_m1_r0.995_s13                         35.1s  acc_a 0.999 acc_b 0.747 reliance +0.252
[cuda:3] ok     colour_cnn_m1_r0.995_s16                         26.2s  acc_a 0.998 acc_b 0.753 reliance +0.245
[cpu] ok     colour_lr_m1_r0.95_s8                            56.0s  acc_a 0.986 acc_b 0.896 reliance +0.090
[cuda:0] ok     colour_cnn_m1_r0.995_s17                         20.4s  acc_a 0.997 acc_b 0.707 reliance +0.290
[cuda:1] ok     colour_cnn_m1_r0.995_s9                          46.5s  acc_a 0.998 acc_b 0.764 reliance +0.234
[cuda:2] ok     colour_cnn_m1_r0.998_s4                          10.4s  acc_a 0.998 acc_b 0.208 reliance +0.790
[cuda:1] ok     colour_cnn_m1_r0.998_s5                          11.5s  acc_a 0.998 acc_b 0.214 reliance +0.783
[cuda:3] ok     colour_cnn_m1_r0.998_s6                          13.5s  acc_a 0.998 acc_b 0.227 reliance +0.771
[cuda:0] ok     colour_cnn_m1_r0.998_s7                           8.4s  acc_a 0.998 acc_b 0.260 reliance +0.738
[cpu] ok     colour_lr_m1_r0.95_s16                           22.5s  acc_a 0.986 acc_b 0.831 reliance +0.155
[cpu] ok     colour_lr_m1_r0.95_s12                           45.7s  acc_a 0.986 acc_b 0.897 reliance +0.089
[cuda:1] ok     colour_cnn_m1_r0.998_s8                          10.0s  acc_a 0.998 acc_b 0.250 reliance +0.748
[cpu] ok     colour_lr_m1_r0.95_s11                           50.6s  acc_a 0.987 acc_b 0.899 reliance +0.088
[cuda:2] ok     colour_cnn_m1_r0.995_s15                         50.2s  acc_a 0.998 acc_b 0.757 reliance +0.241
[cpu] ok     colour_lr_m1_r0.95_s13                           51.1s  acc_a 0.987 acc_b 0.888 reliance +0.099
[cuda:0] ok     colour_cnn_m1_r0.995_s18                         37.5s  acc_a 0.997 acc_b 0.649 reliance +0.348
[cuda:2] ok     colour_cnn_m1_r0.998_s9                          18.5s  acc_a 0.998 acc_b 0.241 reliance +0.757
[cuda:3] ok     colour_cnn_m1_r0.995_s19                         39.1s  acc_a 0.997 acc_b 0.646 reliance +0.351
[cuda:3] ok     colour_cnn_m1_r0.998_s11                         18.4s  acc_a 0.998 acc_b 0.221 reliance +0.777
[cpu] ok     colour_lr_m1_r0.95_s14                           47.9s  acc_a 0.987 acc_b 0.899 reliance +0.089
[cuda:2] ok     colour_cnn_m1_r0.998_s14                         10.7s  acc_a 0.998 acc_b 0.241 reliance +0.757
[cuda:0] ok     colour_cnn_m1_r0.998_s12                         21.0s  acc_a 0.998 acc_b 0.280 reliance +0.718
[cuda:3] ok     colour_cnn_m1_r0.998_s17                          8.4s  acc_a 0.998 acc_b 0.217 reliance +0.781
[cpu] ok     colour_lr_m1_r0.95_s19                           23.8s  acc_a 0.985 acc_b 0.862 reliance +0.123
[cpu] ok     colour_lr_m1_r0.95_s15                           48.7s  acc_a 0.987 acc_b 0.891 reliance +0.096
[cpu] ok     colour_lr_m1_r0.98_s4                            25.0s  acc_a 0.992 acc_b 0.771 reliance +0.221
[cuda:1] ok     colour_cnn_m1_r0.998_s13                         27.7s  acc_a 0.998 acc_b 0.271 reliance +0.727
[cuda:1] ok     colour_cnn_m1_r0.998_s10                         34.6s  acc_a 0.998 acc_b 0.295 reliance +0.703
[cuda:3] ok     colour_cnn_m1_r1_s5                               8.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m1_r0.998_s16                         19.6s  acc_a 0.999 acc_b 0.461 reliance +0.538
[cuda:0] ok     colour_cnn_m1_r1_s4                              11.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.98_s7                            19.2s  acc_a 0.990 acc_b 0.780 reliance +0.210
[cuda:2] ok     colour_cnn_m1_r0.998_s19                         18.4s  acc_a 0.998 acc_b 0.205 reliance +0.793
[cpu] ok     colour_lr_m1_r0.95_s17                           57.1s  acc_a 0.989 acc_b 0.901 reliance +0.088
[cuda:1] ok     colour_cnn_m1_r1_s7                               7.3s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     colour_cnn_m1_r1_s6                               8.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m1_r0.998_s18                         22.1s  acc_a 0.998 acc_b 0.232 reliance +0.766
[cuda:3] ok     colour_cnn_m1_r1_s8                               8.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.95_s18                           50.4s  acc_a 0.987 acc_b 0.888 reliance +0.099
[cuda:2] ok     colour_cnn_m1_r1_s9                              13.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m1_r1_s14                              9.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.98_s10                           21.7s  acc_a 0.992 acc_b 0.780 reliance +0.212
[cuda:2] ok     colour_cnn_m1_r1_s11                             12.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.98_s6                            42.3s  acc_a 0.993 acc_b 0.844 reliance +0.149
[cuda:1] ok     colour_cnn_m1_r1_s13                             13.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.98_s5                            47.5s  acc_a 0.993 acc_b 0.853 reliance +0.140
[cuda:1] ok     colour_cnn_m1_r1_s12                             14.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m1_r1_s16                              8.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m1_r1_s10                             22.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.98_s9                            30.1s  acc_a 0.988 acc_b 0.766 reliance +0.222
[cuda:3] ok     colour_cnn_m1_r1_s17                              8.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m1_r1_s15                             18.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m1_r1_s18                             16.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m1_r1_s19                             17.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.98_s8                            44.2s  acc_a 0.993 acc_b 0.840 reliance +0.153
[cuda:1] ok     colour_cnn_m2_r0.95_s4                           16.6s  acc_a 0.992 acc_b 0.910 reliance +0.082
[cuda:0] ok     colour_cnn_m1_r0.998_s15                         58.2s  acc_a 0.998 acc_b 0.451 reliance +0.547
[cuda:0] ok     colour_cnn_m2_r0.95_s6                           15.2s  acc_a 0.995 acc_b 0.946 reliance +0.048
[cuda:2] ok     colour_cnn_m2_r0.95_s5                           17.3s  acc_a 0.993 acc_b 0.917 reliance +0.077
[cuda:3] ok     colour_cnn_m2_r0.95_s7                           16.9s  acc_a 0.992 acc_b 0.928 reliance +0.064
[cpu] ok     colour_lr_m1_r0.98_s16                           22.5s  acc_a 0.992 acc_b 0.743 reliance +0.249
[cpu] ok     colour_lr_m1_r0.98_s11                           39.5s  acc_a 0.992 acc_b 0.844 reliance +0.148
[cuda:3] ok     colour_cnn_m2_r0.95_s8                           23.6s  acc_a 0.995 acc_b 0.954 reliance +0.042
[cpu] ok     colour_lr_m1_r0.98_s12                           44.5s  acc_a 0.992 acc_b 0.838 reliance +0.154
[cuda:1] ok     colour_cnn_m2_r0.95_s11                          19.6s  acc_a 0.992 acc_b 0.918 reliance +0.075
[cuda:2] ok     colour_cnn_m2_r0.95_s14                          18.6s  acc_a 0.993 acc_b 0.947 reliance +0.046
[cpu] ok     colour_lr_m1_r0.98_s13                           50.0s  acc_a 0.991 acc_b 0.834 reliance +0.157
[cuda:0] ok     colour_cnn_m2_r0.95_s12                          24.2s  acc_a 0.993 acc_b 0.941 reliance +0.052
[cuda:0] ok     colour_cnn_m2_r0.95_s13                          23.6s  acc_a 0.995 acc_b 0.944 reliance +0.050
[cpu] ok     colour_lr_m1_r0.98_s19                           21.3s  acc_a 0.990 acc_b 0.782 reliance +0.208
[cpu] ok     colour_lr_m1_r0.98_s15                           45.0s  acc_a 0.993 acc_b 0.836 reliance +0.157
[cuda:3] ok     colour_cnn_m2_r0.95_s15                          21.9s  acc_a 0.992 acc_b 0.951 reliance +0.042
[cpu] ok     colour_lr_m1_r0.98_s14                           47.7s  acc_a 0.994 acc_b 0.850 reliance +0.144
[cpu] ok     colour_lr_m1_r0.99_s4                            20.6s  acc_a 0.994 acc_b 0.694 reliance +0.300
[cuda:2] ok     colour_cnn_m2_r0.95_s9                           31.5s  acc_a 0.996 acc_b 0.951 reliance +0.045
[cuda:0] ok     colour_cnn_m2_r0.98_s4                           15.5s  acc_a 0.993 acc_b 0.815 reliance +0.177
[cuda:3] ok     colour_cnn_m2_r0.95_s16                          29.1s  acc_a 0.996 acc_b 0.959 reliance +0.036
[cpu] ok     colour_lr_m1_r0.98_s17                           54.1s  acc_a 0.992 acc_b 0.839 reliance +0.154
[cuda:1] ok     colour_cnn_m2_r0.95_s10                          43.3s  acc_a 0.995 acc_b 0.957 reliance +0.038
[cuda:1] ok     colour_cnn_m2_r0.95_s17                          24.0s  acc_a 0.993 acc_b 0.940 reliance +0.054
[cpu] ok     colour_lr_m1_r0.99_s7                            17.7s  acc_a 0.992 acc_b 0.712 reliance +0.281
[cpu] ok     colour_lr_m1_r0.98_s18                           45.1s  acc_a 0.993 acc_b 0.849 reliance +0.144
[cuda:3] ok     colour_cnn_m2_r0.98_s5                           18.8s  acc_a 0.995 acc_b 0.873 reliance +0.123
[cpu] ok     colour_lr_m1_r0.99_s10                           18.7s  acc_a 0.994 acc_b 0.708 reliance +0.286
[cuda:2] ok     colour_cnn_m2_r0.98_s6                           22.6s  acc_a 0.995 acc_b 0.878 reliance +0.117
[cuda:0] ok     colour_cnn_m2_r0.95_s19                          29.3s  acc_a 0.995 acc_b 0.957 reliance +0.038
[cpu] ok     colour_lr_m1_r0.99_s9                            26.6s  acc_a 0.991 acc_b 0.700 reliance +0.291
[cpu] ok     colour_lr_m1_r0.99_s5                            42.1s  acc_a 0.996 acc_b 0.779 reliance +0.217
[cuda:0] ok     colour_cnn_m2_r0.98_s7                           15.7s  acc_a 0.994 acc_b 0.849 reliance +0.145
[cuda:3] ok     colour_cnn_m2_r0.98_s8                           16.3s  acc_a 0.996 acc_b 0.869 reliance +0.127
[cpu] ok     colour_lr_m1_r0.99_s6                            42.1s  acc_a 0.995 acc_b 0.771 reliance +0.224
[cuda:2] ok     colour_cnn_m2_r0.95_s18                          43.9s  acc_a 0.996 acc_b 0.959 reliance +0.037
[cuda:1] ok     colour_cnn_m2_r0.98_s10                          24.0s  acc_a 0.994 acc_b 0.835 reliance +0.160
[cpu] ok     colour_lr_m1_r0.99_s8                            44.2s  acc_a 0.995 acc_b 0.760 reliance +0.235
[cuda:1] ok     colour_cnn_m2_r0.98_s9                           28.7s  acc_a 0.997 acc_b 0.897 reliance +0.100
[cpu] ok     colour_lr_m1_r0.99_s16                           18.4s  acc_a 0.994 acc_b 0.658 reliance +0.335
[cuda:2] ok     colour_cnn_m2_r0.98_s16                           9.1s  acc_a 0.994 acc_b 0.817 reliance +0.177
[cuda:2] ok     colour_cnn_m2_r0.98_s12                          25.2s  acc_a 0.995 acc_b 0.867 reliance +0.128
[cuda:0] ok     colour_cnn_m2_r0.98_s14                          22.5s  acc_a 0.996 acc_b 0.898 reliance +0.099
[cuda:1] ok     colour_cnn_m2_r0.98_s17                          14.5s  acc_a 0.994 acc_b 0.843 reliance +0.151
[cpu] ok     colour_lr_m1_r0.99_s11                           42.8s  acc_a 0.995 acc_b 0.765 reliance +0.230
[cuda:3] ok     colour_cnn_m2_r0.98_s11                          39.5s  acc_a 0.996 acc_b 0.866 reliance +0.130
[cpu] ok     colour_lr_m1_r0.99_s13                           43.5s  acc_a 0.994 acc_b 0.748 reliance +0.246
[cpu] ok     colour_lr_m1_r0.99_s12                           44.0s  acc_a 0.994 acc_b 0.765 reliance +0.230
[cpu] ok     colour_lr_m1_r0.99_s14                           46.3s  acc_a 0.995 acc_b 0.780 reliance +0.215
[cpu] ok     colour_lr_m1_r0.99_s19                           20.8s  acc_a 0.993 acc_b 0.703 reliance +0.289
[cuda:2] ok     colour_cnn_m2_r0.98_s19                          20.0s  acc_a 0.993 acc_b 0.782 reliance +0.210
[cuda:1] ok     colour_cnn_m2_r0.99_s6                           14.0s  acc_a 0.996 acc_b 0.772 reliance +0.224
[cuda:0] ok     colour_cnn_m2_r0.99_s5                           17.1s  acc_a 0.995 acc_b 0.762 reliance +0.233
[cuda:0] ok     colour_cnn_m2_r0.98_s13                          42.7s  acc_a 0.997 acc_b 0.893 reliance +0.104
[cpu] ok     colour_lr_m1_r0.99_s15                           43.8s  acc_a 0.994 acc_b 0.767 reliance +0.227
[cuda:1] ok     colour_cnn_m2_r0.98_s18                          28.6s  acc_a 0.997 acc_b 0.888 reliance +0.109
[cuda:2] ok     colour_cnn_m2_r0.99_s4                           25.4s  acc_a 0.997 acc_b 0.827 reliance +0.170
[cuda:3] ok     colour_cnn_m2_r0.99_s7                           17.9s  acc_a 0.997 acc_b 0.781 reliance +0.216
[cpu] ok     colour_lr_m1_r0.995_s4                           20.5s  acc_a 0.997 acc_b 0.587 reliance +0.410
[cuda:3] ok     colour_cnn_m2_r0.98_s15                          50.8s  acc_a 0.996 acc_b 0.900 reliance +0.096
[cpu] ok     colour_lr_m1_r0.99_s17                           44.2s  acc_a 0.996 acc_b 0.763 reliance +0.233
[cpu] ok     colour_lr_m1_r0.99_s18                           39.4s  acc_a 0.994 acc_b 0.770 reliance +0.224
[cpu] ok     colour_lr_m1_r0.995_s7                           17.9s  acc_a 0.995 acc_b 0.631 reliance +0.364
[cuda:2] ok     colour_cnn_m2_r0.99_s8                           19.8s  acc_a 0.996 acc_b 0.759 reliance +0.237
[cpu] ok     colour_lr_m1_r0.995_s9                           24.1s  acc_a 0.995 acc_b 0.604 reliance +0.391
[cuda:3] ok     colour_cnn_m2_r0.99_s14                          19.9s  acc_a 0.997 acc_b 0.799 reliance +0.198
[cuda:1] ok     colour_cnn_m2_r0.99_s9                           27.7s  acc_a 0.997 acc_b 0.828 reliance +0.169
[cpu] ok     colour_lr_m1_r0.995_s10                          18.5s  acc_a 0.996 acc_b 0.589 reliance +0.407
[cuda:1] ok     colour_cnn_m2_r0.99_s12                          25.9s  acc_a 0.996 acc_b 0.833 reliance +0.163
[cpu] ok     colour_lr_m1_r0.995_s5                           41.6s  acc_a 0.997 acc_b 0.686 reliance +0.311
[cpu] ok     colour_lr_m1_r0.995_s6                           43.3s  acc_a 0.996 acc_b 0.663 reliance +0.333
[cuda:2] ok     colour_cnn_m2_r0.99_s16                          21.0s  acc_a 0.997 acc_b 0.829 reliance +0.167
[cuda:0] ok     colour_cnn_m2_r0.99_s11                          40.1s  acc_a 0.998 acc_b 0.840 reliance +0.158
[cuda:2] ok     colour_cnn_m2_r0.99_s13                          36.1s  acc_a 0.998 acc_b 0.861 reliance +0.137
[cuda:3] ok     colour_cnn_m2_r0.99_s15                          33.3s  acc_a 0.997 acc_b 0.747 reliance +0.249
[cpu] ok     colour_lr_m1_r0.995_s8                           48.1s  acc_a 0.997 acc_b 0.628 reliance +0.369
[cuda:3] ok     colour_cnn_m2_r0.99_s17                          22.1s  acc_a 0.997 acc_b 0.798 reliance +0.199
[cuda:0] ok     colour_cnn_m2_r0.99_s10                          50.7s  acc_a 0.997 acc_b 0.829 reliance +0.168
[cpu] ok     colour_lr_m1_r0.995_s16                          18.2s  acc_a 0.997 acc_b 0.554 reliance +0.444
[cpu] ok     colour_lr_m1_r0.995_s12                          38.1s  acc_a 0.997 acc_b 0.630 reliance +0.366
[cuda:0] ok     colour_cnn_m2_r0.995_s5                          13.7s  acc_a 0.997 acc_b 0.590 reliance +0.407
[cpu] ok     colour_lr_m1_r0.995_s11                          43.4s  acc_a 0.997 acc_b 0.657 reliance +0.340
[cuda:2] ok     colour_cnn_m2_r0.995_s4                          19.2s  acc_a 0.996 acc_b 0.633 reliance +0.363
[cuda:2] ok     colour_cnn_m2_r0.995_s6                          17.7s  acc_a 0.998 acc_b 0.681 reliance +0.317
[cuda:3] ok     colour_cnn_m2_r0.995_s7                          14.4s  acc_a 0.997 acc_b 0.628 reliance +0.369
[cpu] ok     colour_lr_m1_r0.995_s13                          46.0s  acc_a 0.996 acc_b 0.575 reliance +0.421
[cuda:3] ok     colour_cnn_m2_r0.995_s8                          12.5s  acc_a 0.996 acc_b 0.514 reliance +0.482
[cpu] ok     colour_lr_m1_r0.995_s14                          41.7s  acc_a 0.998 acc_b 0.666 reliance +0.331
[cpu] ok     colour_lr_m1_r0.995_s19                          17.6s  acc_a 0.995 acc_b 0.608 reliance +0.387
[cpu] ok     colour_lr_m1_r0.995_s15                          42.0s  acc_a 0.997 acc_b 0.657 reliance +0.340
[cpu] ok     colour_lr_m1_r0.998_s4                           17.3s  acc_a 0.999 acc_b 0.438 reliance +0.560
[cuda:0] ok     colour_cnn_m2_r0.995_s9                          22.2s  acc_a 0.997 acc_b 0.596 reliance +0.401
[cuda:3] ok     colour_cnn_m2_r0.995_s14                         12.3s  acc_a 0.995 acc_b 0.476 reliance +0.519
[cuda:1] ok     colour_cnn_m2_r0.99_s18                          48.7s  acc_a 0.997 acc_b 0.842 reliance +0.155
[cpu] ok     colour_lr_m1_r0.995_s17                          43.4s  acc_a 0.997 acc_b 0.667 reliance +0.331
[cuda:2] ok     colour_cnn_m2_r0.995_s11                         23.1s  acc_a 0.997 acc_b 0.688 reliance +0.309
[cuda:1] ok     colour_cnn_m2_r0.99_s19                          53.8s  acc_a 0.998 acc_b 0.850 reliance +0.148
[cpu] ok     colour_lr_m1_r0.998_s7                           16.3s  acc_a 0.998 acc_b 0.488 reliance +0.509
[cpu] ok     colour_lr_m1_r0.998_s10                          15.4s  acc_a 0.998 acc_b 0.452 reliance +0.547
[cuda:0] ok     colour_cnn_m2_r0.995_s10                         31.3s  acc_a 0.998 acc_b 0.701 reliance +0.296
[cpu] ok     colour_lr_m1_r0.995_s18                          42.0s  acc_a 0.997 acc_b 0.691 reliance +0.306
[cuda:2] ok     colour_cnn_m2_r0.995_s12                         29.0s  acc_a 0.997 acc_b 0.641 reliance +0.356
[cuda:3] ok     colour_cnn_m2_r0.995_s13                         29.2s  acc_a 0.998 acc_b 0.673 reliance +0.324
[cpu] ok     colour_lr_m1_r0.998_s9                           20.2s  acc_a 0.998 acc_b 0.456 reliance +0.542
[cuda:3] ok     colour_cnn_m2_r0.995_s16                         17.1s  acc_a 0.997 acc_b 0.602 reliance +0.396
[cuda:1] ok     colour_cnn_m2_r0.995_s17                         18.7s  acc_a 0.997 acc_b 0.697 reliance +0.300
[cuda:0] ok     colour_cnn_m2_r0.998_s4                           9.6s  acc_a 0.998 acc_b 0.203 reliance +0.795
[cpu] ok     colour_lr_m1_r0.998_s6                           37.1s  acc_a 0.999 acc_b 0.483 reliance +0.515
[cuda:3] ok     colour_cnn_m2_r0.998_s6                           9.2s  acc_a 0.998 acc_b 0.205 reliance +0.793
[cpu] ok     colour_lr_m1_r0.998_s5                           42.0s  acc_a 0.998 acc_b 0.535 reliance +0.463
[cuda:2] ok     colour_cnn_m2_r0.998_s5                          12.6s  acc_a 0.997 acc_b 0.237 reliance +0.761
[cuda:0] ok     colour_cnn_m2_r0.995_s15                         29.0s  acc_a 0.997 acc_b 0.593 reliance +0.404
[cuda:3] ok     colour_cnn_m2_r0.998_s7                          11.7s  acc_a 0.998 acc_b 0.290 reliance +0.707
[cuda:1] ok     colour_cnn_m2_r0.998_s8                          10.9s  acc_a 0.997 acc_b 0.233 reliance +0.765
[cpu] ok     colour_lr_m1_r0.998_s8                           42.0s  acc_a 0.998 acc_b 0.404 reliance +0.594
[cuda:1] ok     colour_cnn_m2_r0.995_s19                         29.7s  acc_a 0.997 acc_b 0.619 reliance +0.378
[cpu] ok     colour_lr_m1_r0.998_s16                          15.6s  acc_a 0.999 acc_b 0.417 reliance +0.582
[cuda:0] ok     colour_cnn_m2_r0.998_s12                         12.4s  acc_a 0.998 acc_b 0.204 reliance +0.794
[cuda:1] ok     colour_cnn_m2_r0.998_s14                          9.9s  acc_a 0.998 acc_b 0.237 reliance +0.761
[cuda:0] ok     colour_cnn_m2_r0.998_s9                          23.9s  acc_a 0.998 acc_b 0.352 reliance +0.646
[cpu] ok     colour_lr_m1_r0.998_s11                          41.7s  acc_a 0.998 acc_b 0.481 reliance +0.517
[cpu] ok     colour_lr_m1_r0.998_s12                          39.8s  acc_a 0.998 acc_b 0.454 reliance +0.544
[cpu] ok     colour_lr_m1_r0.998_s13                          38.8s  acc_a 0.998 acc_b 0.388 reliance +0.610
[cuda:2] ok     colour_cnn_m2_r0.998_s11                         23.2s  acc_a 0.998 acc_b 0.270 reliance +0.728
[cuda:0] ok     colour_cnn_m2_r0.998_s16                          9.8s  acc_a 0.998 acc_b 0.232 reliance +0.766
[cuda:1] ok     colour_cnn_m2_r0.998_s17                          9.0s  acc_a 0.997 acc_b 0.222 reliance +0.775
[cuda:2] ok     colour_cnn_m2_r0.995_s18                         43.3s  acc_a 0.998 acc_b 0.703 reliance +0.296
[cpu] ok     colour_lr_m1_r0.998_s19                          17.3s  acc_a 0.998 acc_b 0.481 reliance +0.517
[cpu] ok     colour_lr_m1_r0.998_s14                          43.8s  acc_a 0.999 acc_b 0.443 reliance +0.556
[cuda:1] ok     colour_cnn_m2_r1_s5                               7.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.998_s15                          42.6s  acc_a 0.998 acc_b 0.420 reliance +0.578
[cuda:3] ok     colour_cnn_m2_r0.998_s13                         29.7s  acc_a 0.998 acc_b 0.409 reliance +0.589
[cuda:0] ok     colour_cnn_m2_r1_s4                               8.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m2_r1_s6                               8.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r0.998_s18                         15.7s  acc_a 0.998 acc_b 0.204 reliance +0.794
[cuda:3] ok     colour_cnn_m2_r0.998_s10                         36.2s  acc_a 0.998 acc_b 0.370 reliance +0.628
[cuda:1] ok     colour_cnn_m2_r0.998_s15                         25.6s  acc_a 0.998 acc_b 0.323 reliance +0.675
[cuda:1] ok     colour_cnn_m2_r1_s7                               7.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s4                               18.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m2_r1_s8                               8.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m2_r0.998_s19                         17.5s  acc_a 0.998 acc_b 0.241 reliance +0.757
[cpu] ok     colour_lr_m1_r0.998_s17                          45.9s  acc_a 0.998 acc_b 0.468 reliance +0.530
[cpu] ok     colour_lr_m1_r1_s7                               15.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m2_r1_s12                             11.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r1_s9                              14.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r1_s11                             14.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m2_r1_s14                             10.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.998_s18                          39.7s  acc_a 0.999 acc_b 0.425 reliance +0.574
[cuda:2] ok     colour_cnn_m2_r1_s10                             16.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m2_r1_s13                             14.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s9                               20.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m2_r1_s16                             11.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s10                              17.6s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:3] ok     colour_cnn_m2_r1_s17                             12.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_cnn_m2_r1_s15                             19.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s6                               37.0s  acc_a 1.000 acc_b 0.217 reliance +0.782
[cpu] ok     colour_lr_m1_r1_s5                               39.0s  acc_a 1.000 acc_b 0.292 reliance +0.708
[cuda:0] ok     colour_cnn_m2_r1_s19                             17.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r1_s18                             20.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m3_r0.95_s5                           17.2s  acc_a 0.993 acc_b 0.927 reliance +0.065
[cuda:1] ok     colour_cnn_m3_r0.95_s6                           15.8s  acc_a 0.994 acc_b 0.946 reliance +0.048
[cuda:1] ok     colour_cnn_m3_r0.95_s4                           19.3s  acc_a 0.994 acc_b 0.941 reliance +0.053
[cuda:2] ok     colour_cnn_m3_r0.95_s7                           18.8s  acc_a 0.992 acc_b 0.923 reliance +0.069
[cpu] ok     colour_lr_m1_r1_s16                              15.7s  acc_a 1.000 acc_b 0.217 reliance +0.783
[cpu] ok     colour_lr_m1_r1_s8                               45.0s  acc_a 1.000 acc_b 0.213 reliance +0.787
[cuda:3] ok     colour_cnn_m3_r0.95_s8                           22.6s  acc_a 0.994 acc_b 0.946 reliance +0.048
[cpu] ok     colour_lr_m1_r1_s12                              36.2s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cpu] ok     colour_lr_m1_r1_s11                              39.5s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cuda:1] ok     colour_cnn_m3_r0.95_s14                          16.4s  acc_a 0.991 acc_b 0.935 reliance +0.056
[cpu] ok     colour_lr_m1_r1_s13                              41.3s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cpu] ok     colour_lr_m1_r1_s19                              16.5s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m3_r0.95_s16                          13.7s  acc_a 0.995 acc_b 0.942 reliance +0.053
[cuda:3] ok     colour_cnn_m3_r0.95_s9                           36.4s  acc_a 0.995 acc_b 0.949 reliance +0.046
[cpu] ok     colour_lr_m1_r1_s14                              46.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r1_s15                              42.3s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cuda:2] ok     colour_cnn_m3_r0.95_s15                          32.0s  acc_a 0.996 acc_b 0.967 reliance +0.030
[cuda:2] ok     colour_cnn_m3_r0.95_s12                          38.1s  acc_a 0.995 acc_b 0.958 reliance +0.037
[cuda:1] ok     colour_cnn_m3_r0.95_s13                          38.5s  acc_a 0.995 acc_b 0.943 reliance +0.052
[cpu] ok     colour_lr_m1_r1_s17                              44.5s  acc_a 1.000 acc_b 0.229 reliance +0.771
[cuda:1] ok     colour_cnn_m3_r0.95_s17                          22.6s  acc_a 0.994 acc_b 0.939 reliance +0.055
[cpu] ok     colour_lr_m2_r0.95_s4                            28.8s  acc_a 0.987 acc_b 0.847 reliance +0.140
[cuda:0] ok     colour_cnn_m3_r0.95_s10                          45.4s  acc_a 0.993 acc_b 0.941 reliance +0.053
[cuda:0] ok     colour_cnn_m3_r0.95_s11                          47.2s  acc_a 0.996 acc_b 0.958 reliance +0.038
[cpu] ok     colour_lr_m1_r1_s18                              42.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m3_r0.98_s5                           13.4s  acc_a 0.993 acc_b 0.793 reliance +0.200
[cpu] ok     colour_lr_m2_r0.95_s7                            26.6s  acc_a 0.987 acc_b 0.859 reliance +0.127
[cuda:3] ok     colour_cnn_m3_r0.95_s19                          24.2s  acc_a 0.992 acc_b 0.916 reliance +0.077
[cuda:2] ok     colour_cnn_m3_r0.98_s4                           17.6s  acc_a 0.995 acc_b 0.868 reliance +0.127
[cuda:1] ok     colour_cnn_m3_r0.98_s7                           13.6s  acc_a 0.993 acc_b 0.818 reliance +0.175
[cuda:1] ok     colour_cnn_m3_r0.98_s6                           17.8s  acc_a 0.996 acc_b 0.859 reliance +0.137
[cuda:0] ok     colour_cnn_m3_r0.98_s8                           18.1s  acc_a 0.996 acc_b 0.902 reliance +0.094
[cpu] ok     colour_lr_m2_r0.95_s10                           24.6s  acc_a 0.988 acc_b 0.849 reliance +0.139
[cuda:0] ok     colour_cnn_m3_r0.98_s9                           16.9s  acc_a 0.992 acc_b 0.787 reliance +0.205
[cpu] ok     colour_lr_m2_r0.95_s6                            43.5s  acc_a 0.987 acc_b 0.892 reliance +0.095
[cpu] ok     colour_lr_m2_r0.95_s9                            36.8s  acc_a 0.983 acc_b 0.855 reliance +0.128
[cpu] ok     colour_lr_m2_r0.95_s5                            52.2s  acc_a 0.989 acc_b 0.901 reliance +0.088
[cuda:2] ok     colour_cnn_m3_r0.98_s12                          25.1s  acc_a 0.996 acc_b 0.861 reliance +0.135
[cuda:0] ok     colour_cnn_m3_r0.98_s16                          15.2s  acc_a 0.996 acc_b 0.867 reliance +0.129
[cpu] ok     colour_lr_m2_r0.95_s8                            51.0s  acc_a 0.986 acc_b 0.897 reliance +0.089
[cuda:1] ok     colour_cnn_m3_r0.98_s14                          30.1s  acc_a 0.996 acc_b 0.908 reliance +0.088
[cuda:1] ok     colour_cnn_m3_r0.98_s13                          33.7s  acc_a 0.996 acc_b 0.915 reliance +0.081
[cpu] ok     colour_lr_m2_r0.95_s11                           49.3s  acc_a 0.987 acc_b 0.891 reliance +0.096
[cpu] ok     colour_lr_m2_r0.95_s16                           24.1s  acc_a 0.986 acc_b 0.825 reliance +0.160
[cuda:3] ok     colour_cnn_m3_r0.95_s18                          68.1s  acc_a 0.996 acc_b 0.957 reliance +0.039
[cpu] ok     colour_lr_m2_r0.95_s12                           45.3s  acc_a 0.985 acc_b 0.897 reliance +0.088
[cuda:2] ok     colour_cnn_m3_r0.98_s17                          18.1s  acc_a 0.994 acc_b 0.807 reliance +0.187
[cuda:3] ok     colour_cnn_m3_r0.98_s11                          45.7s  acc_a 0.997 acc_b 0.902 reliance +0.095
[cuda:2] ok     colour_cnn_m3_r0.98_s10                          48.9s  acc_a 0.998 acc_b 0.922 reliance +0.075
[cpu] ok     colour_lr_m2_r0.95_s13                           54.2s  acc_a 0.986 acc_b 0.892 reliance +0.094
[cuda:1] ok     colour_cnn_m3_r0.99_s4                           18.7s  acc_a 0.996 acc_b 0.766 reliance +0.230
[cuda:2] ok     colour_cnn_m3_r0.99_s6                           13.9s  acc_a 0.996 acc_b 0.807 reliance +0.189
[cuda:0] ok     colour_cnn_m3_r0.98_s18                          32.2s  acc_a 0.996 acc_b 0.861 reliance +0.134
[cuda:3] ok     colour_cnn_m3_r0.99_s7                           12.6s  acc_a 0.994 acc_b 0.654 reliance +0.339
[cuda:3] ok     colour_cnn_m3_r0.99_s5                           18.0s  acc_a 0.996 acc_b 0.757 reliance +0.239
[cpu] ok     colour_lr_m2_r0.95_s15                           47.0s  acc_a 0.984 acc_b 0.893 reliance +0.092
[cuda:0] ok     colour_cnn_m3_r0.98_s15                          53.4s  acc_a 0.997 acc_b 0.911 reliance +0.086
[cuda:1] ok     colour_cnn_m3_r0.98_s19                          28.8s  acc_a 0.995 acc_b 0.878 reliance +0.117
[cpu] ok     colour_lr_m2_r0.95_s14                           53.3s  acc_a 0.987 acc_b 0.897 reliance +0.090
[cpu] ok     colour_lr_m2_r0.95_s19                           25.2s  acc_a 0.986 acc_b 0.859 reliance +0.127
[cuda:2] ok     colour_cnn_m3_r0.99_s8                           16.9s  acc_a 0.996 acc_b 0.797 reliance +0.199
[cpu] ok     colour_lr_m2_r0.98_s4                            25.9s  acc_a 0.991 acc_b 0.771 reliance +0.219
[cpu] ok     colour_lr_m2_r0.95_s17                           59.4s  acc_a 0.988 acc_b 0.901 reliance +0.087
[cuda:3] ok     colour_cnn_m3_r0.99_s13                          18.3s  acc_a 0.995 acc_b 0.692 reliance +0.303
[cuda:0] ok     colour_cnn_m3_r0.99_s14                          16.4s  acc_a 0.996 acc_b 0.791 reliance +0.205
[cuda:3] ok     colour_cnn_m3_r0.99_s12                          20.4s  acc_a 0.997 acc_b 0.773 reliance +0.224
[cpu] ok     colour_lr_m2_r0.98_s7                            18.7s  acc_a 0.990 acc_b 0.790 reliance +0.199
[cpu] ok     colour_lr_m2_r0.95_s18                           53.0s  acc_a 0.987 acc_b 0.888 reliance +0.099
[cpu] ok     colour_lr_m2_r0.98_s5                            40.4s  acc_a 0.994 acc_b 0.853 reliance +0.141
[cpu] ok     colour_lr_m2_r0.98_s10                           20.9s  acc_a 0.992 acc_b 0.771 reliance +0.221
[cuda:2] ok     colour_cnn_m3_r0.99_s10                          29.8s  acc_a 0.997 acc_b 0.802 reliance +0.196
[cuda:2] ok     colour_cnn_m3_r0.99_s16                          23.4s  acc_a 0.996 acc_b 0.824 reliance +0.172
[cpu] ok     colour_lr_m2_r0.98_s9                            25.4s  acc_a 0.989 acc_b 0.776 reliance +0.213
[cuda:1] ok     colour_cnn_m3_r0.99_s9                           40.2s  acc_a 0.997 acc_b 0.784 reliance +0.213
[cpu] ok     colour_lr_m2_r0.98_s6                            43.4s  acc_a 0.993 acc_b 0.849 reliance +0.144
[cuda:2] ok     colour_cnn_m3_r0.995_s5                          11.1s  acc_a 0.996 acc_b 0.313 reliance +0.682
[cuda:0] ok     colour_cnn_m3_r0.99_s11                          43.6s  acc_a 0.997 acc_b 0.853 reliance +0.144
[cuda:3] ok     colour_cnn_m3_r0.99_s17                          24.8s  acc_a 0.996 acc_b 0.805 reliance +0.191
[cuda:2] ok     colour_cnn_m3_r0.995_s4                          16.3s  acc_a 0.997 acc_b 0.536 reliance +0.460
[cuda:1] ok     colour_cnn_m3_r0.995_s6                          13.5s  acc_a 0.996 acc_b 0.499 reliance +0.497
[cuda:1] ok     colour_cnn_m3_r0.99_s15                          45.6s  acc_a 0.997 acc_b 0.817 reliance +0.181
[cuda:3] ok     colour_cnn_m3_r0.99_s19                          30.5s  acc_a 0.996 acc_b 0.745 reliance +0.251
[cpu] ok     colour_lr_m2_r0.98_s8                            47.2s  acc_a 0.992 acc_b 0.837 reliance +0.154
[cpu] ok     colour_lr_m2_r0.98_s16                           22.6s  acc_a 0.993 acc_b 0.744 reliance +0.249
[cuda:2] ok     colour_cnn_m3_r0.995_s7                          17.1s  acc_a 0.996 acc_b 0.630 reliance +0.366
[cpu] ok     colour_lr_m2_r0.98_s11                           43.9s  acc_a 0.992 acc_b 0.843 reliance +0.149
[cpu] ok     colour_lr_m2_r0.98_s12                           39.5s  acc_a 0.992 acc_b 0.841 reliance +0.151
[cuda:3] ok     colour_cnn_m3_r0.995_s13                         13.1s  acc_a 0.996 acc_b 0.252 reliance +0.743
[cuda:0] ok     colour_cnn_m3_r0.995_s8                          27.6s  acc_a 0.997 acc_b 0.642 reliance +0.355
[cuda:3] ok     colour_cnn_m3_r0.995_s9                          27.1s  acc_a 0.997 acc_b 0.643 reliance +0.354
[cuda:0] ok     colour_cnn_m3_r0.99_s18                          52.6s  acc_a 0.998 acc_b 0.868 reliance +0.129
[cpu] ok     colour_lr_m2_r0.98_s19                           19.9s  acc_a 0.991 acc_b 0.778 reliance +0.213
[cpu] ok     colour_lr_m2_r0.98_s13                           50.7s  acc_a 0.993 acc_b 0.841 reliance +0.152
[cpu] ok     colour_lr_m2_r0.98_s14                           50.3s  acc_a 0.992 acc_b 0.841 reliance +0.151
[cuda:1] ok     colour_cnn_m3_r0.995_s12                         25.8s  acc_a 0.996 acc_b 0.660 reliance +0.336
[cpu] ok     colour_lr_m2_r0.98_s15                           50.3s  acc_a 0.992 acc_b 0.844 reliance +0.147
[cuda:2] ok     colour_cnn_m3_r0.995_s14                         20.2s  acc_a 0.997 acc_b 0.574 reliance +0.423
[cuda:1] ok     colour_cnn_m3_r0.995_s11                         33.7s  acc_a 0.998 acc_b 0.746 reliance +0.252
[cpu] ok     colour_lr_m2_r0.99_s4                            26.7s  acc_a 0.994 acc_b 0.696 reliance +0.298
[cuda:2] ok     colour_cnn_m3_r0.998_s4                           9.3s  acc_a 0.998 acc_b 0.209 reliance +0.788
[cuda:2] ok     colour_cnn_m3_r0.995_s10                         42.0s  acc_a 0.997 acc_b 0.598 reliance +0.399
[cpu] ok     colour_lr_m2_r0.98_s17                           49.6s  acc_a 0.994 acc_b 0.841 reliance +0.153
[cuda:3] ok     colour_cnn_m3_r0.995_s15                         25.0s  acc_a 0.995 acc_b 0.573 reliance +0.423
[cuda:3] ok     colour_cnn_m3_r0.995_s17                         18.6s  acc_a 0.997 acc_b 0.552 reliance +0.445
[cuda:1] ok     colour_cnn_m3_r0.998_s5                           9.5s  acc_a 0.998 acc_b 0.276 reliance +0.722
[cpu] ok     colour_lr_m2_r0.99_s7                            18.6s  acc_a 0.993 acc_b 0.728 reliance +0.265
[cuda:2] ok     colour_cnn_m3_r0.998_s7                           6.2s  acc_a 0.997 acc_b 0.222 reliance +0.776
[cpu] ok     colour_lr_m2_r0.98_s18                           44.8s  acc_a 0.993 acc_b 0.838 reliance +0.154
[cuda:2] ok     colour_cnn_m3_r0.998_s6                          11.5s  acc_a 0.998 acc_b 0.311 reliance +0.687
[cpu] ok     colour_lr_m2_r0.99_s9                            23.8s  acc_a 0.992 acc_b 0.691 reliance +0.302
[cuda:3] ok     colour_cnn_m3_r0.998_s8                          12.5s  acc_a 0.997 acc_b 0.386 reliance +0.611
[cuda:0] ok     colour_cnn_m3_r0.995_s16                         30.5s  acc_a 0.997 acc_b 0.709 reliance +0.288
[cpu] ok     colour_lr_m2_r0.99_s5                            40.8s  acc_a 0.995 acc_b 0.795 reliance +0.200
[cuda:1] ok     colour_cnn_m3_r0.995_s19                         27.2s  acc_a 0.997 acc_b 0.599 reliance +0.398
[cuda:2] ok     colour_cnn_m3_r0.998_s11                         13.5s  acc_a 0.998 acc_b 0.221 reliance +0.777
[cuda:2] ok     colour_cnn_m3_r0.998_s12                         10.8s  acc_a 0.998 acc_b 0.227 reliance +0.771
[cpu] ok     colour_lr_m2_r0.99_s10                           23.5s  acc_a 0.993 acc_b 0.686 reliance +0.307
[cuda:3] ok     colour_cnn_m3_r0.998_s9                          20.8s  acc_a 0.998 acc_b 0.241 reliance +0.757
[cpu] ok     colour_lr_m2_r0.99_s6                            40.0s  acc_a 0.995 acc_b 0.760 reliance +0.235
[cuda:0] ok     colour_cnn_m3_r0.995_s18                         47.1s  acc_a 0.998 acc_b 0.779 reliance +0.219
[cpu] ok     colour_lr_m2_r0.99_s8                            45.0s  acc_a 0.996 acc_b 0.765 reliance +0.232
[cuda:2] ok     colour_cnn_m3_r0.998_s16                         14.1s  acc_a 0.998 acc_b 0.256 reliance +0.742
[cuda:2] ok     colour_cnn_m3_r0.998_s17                         13.6s  acc_a 0.998 acc_b 0.296 reliance +0.702
[cuda:1] ok     colour_cnn_m3_r0.998_s15                         20.4s  acc_a 0.998 acc_b 0.208 reliance +0.790
[cuda:0] ok     colour_cnn_m3_r0.998_s14                         22.7s  acc_a 0.998 acc_b 0.463 reliance +0.535
[cuda:2] ok     colour_cnn_m3_r1_s4                               7.4s  acc_a 1.000 acc_b 0.201 reliance +0.798
[cpu] ok     colour_lr_m2_r0.99_s16                           17.9s  acc_a 0.994 acc_b 0.652 reliance +0.342
[cpu] ok     colour_lr_m2_r0.99_s11                           43.4s  acc_a 0.996 acc_b 0.780 reliance +0.216
[cuda:2] ok     colour_cnn_m3_r1_s5                               8.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     colour_cnn_m3_r1_s7                               7.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     colour_cnn_m3_r1_s6                               9.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m3_r0.998_s19                         13.4s  acc_a 0.998 acc_b 0.230 reliance +0.768
[cuda:3] ok     colour_cnn_m3_r0.998_s13                         32.1s  acc_a 0.999 acc_b 0.368 reliance +0.630
[cuda:2] ok     colour_cnn_m3_r1_s8                               6.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m2_r0.99_s12                           43.4s  acc_a 0.994 acc_b 0.761 reliance +0.233
[cuda:2] ok     colour_cnn_m3_r1_s9                              10.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m3_r0.998_s10                         50.6s  acc_a 0.999 acc_b 0.549 reliance +0.450
[cpu] ok     colour_lr_m2_r0.99_s13                           44.9s  acc_a 0.994 acc_b 0.746 reliance +0.249
[cuda:2] ok     colour_cnn_m3_r1_s14                              8.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m2_r0.99_s15                           41.6s  acc_a 0.995 acc_b 0.765 reliance +0.230
[cuda:0] ok     colour_cnn_m3_r1_s12                             11.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m3_r1_s10                             14.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m2_r0.99_s19                           19.2s  acc_a 0.993 acc_b 0.704 reliance +0.289
[cpu] ok     colour_lr_m2_r0.99_s14                           46.9s  acc_a 0.996 acc_b 0.782 reliance +0.214
[cuda:1] ok     colour_cnn_m3_r1_s11                             18.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m3_r1_s16                              9.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m2_r0.995_s4                           21.7s  acc_a 0.996 acc_b 0.575 reliance +0.421
[cuda:3] ok     colour_cnn_m3_r1_s13                             19.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m3_r1_s17                             11.8s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_lr_m2_r0.99_s17                           42.5s  acc_a 0.997 acc_b 0.768 reliance +0.228
[cuda:2] ok     colour_cnn_m3_r1_s15                             15.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_mlp_m0_r0.95_s5                            8.2s  acc_a 0.984 acc_b 0.858 reliance +0.126
[cuda:1] ok     colour_mlp_m0_r0.95_s4                            9.2s  acc_a 0.984 acc_b 0.851 reliance +0.133
[cpu] ok     colour_lr_m2_r0.995_s7                           17.4s  acc_a 0.995 acc_b 0.613 reliance +0.383
[cuda:0] ok     colour_cnn_m3_r1_s18                             17.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m2_r0.99_s18                           42.1s  acc_a 0.995 acc_b 0.790 reliance +0.205
[cuda:0] ok     colour_cnn_m3_r1_s19                             16.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m3_r0.998_s18                         56.0s  acc_a 0.998 acc_b 0.503 reliance +0.495
[cuda:3] ok     colour_mlp_m0_r0.95_s6                           13.9s  acc_a 0.988 acc_b 0.852 reliance +0.135
[cuda:0] ok     colour_mlp_m0_r0.95_s12                           6.8s  acc_a 0.985 acc_b 0.864 reliance +0.121
[cuda:0] ok     colour_mlp_m0_r0.95_s11                           8.0s  acc_a 0.988 acc_b 0.866 reliance +0.122
[cuda:2] ok     colour_mlp_m0_r0.95_s7                           16.0s  acc_a 0.986 acc_b 0.869 reliance +0.117
[cuda:2] ok     colour_mlp_m0_r0.95_s8                           14.8s  acc_a 0.986 acc_b 0.844 reliance +0.143
[cpu] ok     colour_lr_m2_r0.995_s9                           24.3s  acc_a 0.995 acc_b 0.578 reliance +0.417
[cuda:1] ok     colour_mlp_m0_r0.95_s9                           12.6s  acc_a 0.987 acc_b 0.870 reliance +0.117
[cpu] ok     colour_lr_m2_r0.995_s10                          21.2s  acc_a 0.996 acc_b 0.609 reliance +0.387
[cuda:3] ok     colour_mlp_m0_r0.95_s13                           9.8s  acc_a 0.986 acc_b 0.862 reliance +0.124
[cuda:1] ok     colour_mlp_m0_r0.95_s10                          19.8s  acc_a 0.986 acc_b 0.864 reliance +0.122
[cuda:0] ok     colour_mlp_m0_r0.95_s15                          10.6s  acc_a 0.983 acc_b 0.872 reliance +0.110
[cuda:2] ok     colour_mlp_m0_r0.95_s18                           8.7s  acc_a 0.984 acc_b 0.852 reliance +0.132
[cpu] ok     colour_lr_m2_r0.995_s5                           47.0s  acc_a 0.996 acc_b 0.685 reliance +0.312
[cuda:3] ok     colour_mlp_m0_r0.95_s14                          16.3s  acc_a 0.986 acc_b 0.859 reliance +0.127
[cuda:0] ok     colour_mlp_m0_r0.95_s16                          14.5s  acc_a 0.985 acc_b 0.864 reliance +0.121
[cpu] ok     colour_lr_m2_r0.995_s6                           42.6s  acc_a 0.996 acc_b 0.645 reliance +0.352
[cuda:3] ok     colour_mlp_m0_r0.98_s4                            9.0s  acc_a 0.989 acc_b 0.733 reliance +0.256
[cuda:1] ok     colour_mlp_m0_r0.95_s19                          15.4s  acc_a 0.985 acc_b 0.873 reliance +0.112
[cuda:0] ok     colour_mlp_m0_r0.98_s6                           10.0s  acc_a 0.987 acc_b 0.692 reliance +0.295
[cuda:1] ok     colour_mlp_m0_r0.98_s5                           10.8s  acc_a 0.988 acc_b 0.770 reliance +0.218
[cuda:2] ok     colour_mlp_m0_r0.95_s17                          20.6s  acc_a 0.987 acc_b 0.881 reliance +0.106
[cuda:1] ok     colour_mlp_m0_r0.98_s11                           6.4s  acc_a 0.990 acc_b 0.767 reliance +0.223
[cuda:2] ok     colour_mlp_m0_r0.98_s7                           17.2s  acc_a 0.992 acc_b 0.761 reliance +0.230
[cpu] ok     colour_lr_m2_r0.995_s11                          41.7s  acc_a 0.996 acc_b 0.635 reliance +0.361
[cpu] ok     colour_lr_m2_r0.995_s8                           51.2s  acc_a 0.997 acc_b 0.617 reliance +0.380
[cuda:1] ok     colour_mlp_m0_r0.98_s13                           8.9s  acc_a 0.990 acc_b 0.742 reliance +0.248
[cuda:3] ok     colour_mlp_m0_r0.98_s10                          14.1s  acc_a 0.990 acc_b 0.728 reliance +0.262
[cuda:0] ok     colour_mlp_m0_r0.98_s9                           15.5s  acc_a 0.990 acc_b 0.773 reliance +0.218
[cuda:3] ok     colour_mlp_m0_r0.98_s8                           17.7s  acc_a 0.990 acc_b 0.779 reliance +0.211
[cpu] ok     colour_lr_m2_r0.995_s16                          18.4s  acc_a 0.997 acc_b 0.557 reliance +0.439
[cuda:0] ok     colour_mlp_m0_r0.98_s12                          12.7s  acc_a 0.991 acc_b 0.767 reliance +0.223
[cuda:2] ok     colour_mlp_m0_r0.98_s14                          11.5s  acc_a 0.988 acc_b 0.727 reliance +0.261
[cpu] ok     colour_lr_m2_r0.995_s12                          43.2s  acc_a 0.997 acc_b 0.644 reliance +0.353
[cuda:1] ok     colour_mlp_m0_r0.98_s15                          12.1s  acc_a 0.990 acc_b 0.755 reliance +0.235
[cpu] ok     colour_lr_m2_r0.995_s13                          46.0s  acc_a 0.996 acc_b 0.625 reliance +0.371
[cuda:0] ok     colour_mlp_m0_r0.98_s19                          10.9s  acc_a 0.989 acc_b 0.747 reliance +0.241
[cuda:3] ok     colour_mlp_m0_r0.98_s18                          11.4s  acc_a 0.990 acc_b 0.734 reliance +0.256
[cuda:2] ok     colour_mlp_m0_r0.98_s16                          14.5s  acc_a 0.990 acc_b 0.673 reliance +0.316
[cuda:0] ok     colour_mlp_m0_r0.99_s5                            9.6s  acc_a 0.992 acc_b 0.580 reliance +0.412
[cuda:1] ok     colour_mlp_m0_r0.98_s17                          14.8s  acc_a 0.990 acc_b 0.704 reliance +0.286
[cuda:3] ok     colour_mlp_m0_r0.99_s4                           13.6s  acc_a 0.993 acc_b 0.609 reliance +0.383
[cuda:2] ok     colour_mlp_m0_r0.99_s6                           13.1s  acc_a 0.993 acc_b 0.607 reliance +0.387
[cpu] ok     colour_lr_m2_r0.995_s19                          18.9s  acc_a 0.995 acc_b 0.593 reliance +0.402
[cuda:1] ok     colour_mlp_m0_r0.99_s7                           11.6s  acc_a 0.992 acc_b 0.537 reliance +0.456
[cuda:0] ok     colour_mlp_m0_r0.99_s11                           6.0s  acc_a 0.991 acc_b 0.598 reliance +0.393
[cpu] ok     colour_lr_m2_r0.995_s15                          44.9s  acc_a 0.997 acc_b 0.628 reliance +0.369
[cpu] ok     colour_lr_m2_r0.995_s14                          46.9s  acc_a 0.997 acc_b 0.657 reliance +0.339
[cuda:1] ok     colour_mlp_m0_r0.99_s12                           7.2s  acc_a 0.993 acc_b 0.623 reliance +0.370
[cuda:3] ok     colour_mlp_m0_r0.99_s13                           8.8s  acc_a 0.994 acc_b 0.629 reliance +0.365
[cuda:0] ok     colour_mlp_m0_r0.99_s8                           13.1s  acc_a 0.993 acc_b 0.607 reliance +0.386
[cpu] ok     colour_lr_m2_r0.998_s4                           25.4s  acc_a 0.998 acc_b 0.428 reliance +0.570
[cuda:2] ok     colour_mlp_m0_r0.99_s10                          14.8s  acc_a 0.993 acc_b 0.622 reliance +0.370
[cuda:3] ok     colour_mlp_m0_r0.99_s9                           16.4s  acc_a 0.993 acc_b 0.648 reliance +0.345
[cpu] ok     colour_lr_m2_r0.995_s17                          45.3s  acc_a 0.997 acc_b 0.666 reliance +0.332
[cuda:1] ok     colour_mlp_m0_r0.99_s15                          13.4s  acc_a 0.993 acc_b 0.637 reliance +0.356
[cuda:1] ok     colour_mlp_m0_r0.99_s17                          10.0s  acc_a 0.992 acc_b 0.535 reliance +0.457
[cuda:2] ok     colour_mlp_m0_r0.99_s14                          15.8s  acc_a 0.992 acc_b 0.636 reliance +0.355
[cuda:2] ok     colour_mlp_m0_r0.995_s4                           6.0s  acc_a 0.995 acc_b 0.319 reliance +0.676
[cuda:0] ok     colour_mlp_m0_r0.99_s19                          10.0s  acc_a 0.993 acc_b 0.615 reliance +0.378
[cuda:0] ok     colour_mlp_m0_r0.99_s16                          15.4s  acc_a 0.992 acc_b 0.559 reliance +0.432
[cuda:3] ok     colour_mlp_m0_r0.995_s5                           8.4s  acc_a 0.995 acc_b 0.528 reliance +0.467
[cpu] ok     colour_lr_m2_r0.998_s7                           20.4s  acc_a 0.997 acc_b 0.483 reliance +0.514
[cpu] ok     colour_lr_m2_r0.995_s18                          41.0s  acc_a 0.997 acc_b 0.646 reliance +0.351
[cpu] ok     colour_lr_m2_r0.998_s9                           19.4s  acc_a 0.998 acc_b 0.454 reliance +0.544
[cuda:3] ok     colour_mlp_m0_r0.99_s18                          15.4s  acc_a 0.994 acc_b 0.639 reliance +0.355
[cuda:1] ok     colour_mlp_m0_r0.995_s6                           8.2s  acc_a 0.995 acc_b 0.413 reliance +0.582
[cuda:0] ok     colour_mlp_m0_r0.995_s11                          7.1s  acc_a 0.994 acc_b 0.509 reliance +0.485
[cuda:2] ok     colour_mlp_m0_r0.995_s8                          12.2s  acc_a 0.995 acc_b 0.464 reliance +0.531
[cuda:2] ok     colour_mlp_m0_r0.995_s9                          12.0s  acc_a 0.994 acc_b 0.442 reliance +0.552
[cuda:3] ok     colour_mlp_m0_r0.995_s12                          9.1s  acc_a 0.995 acc_b 0.472 reliance +0.523
[cpu] ok     colour_lr_m2_r0.998_s10                          19.2s  acc_a 0.998 acc_b 0.445 reliance +0.553
[cuda:3] ok     colour_mlp_m0_r0.995_s13                          9.6s  acc_a 0.994 acc_b 0.476 reliance +0.518
[cuda:1] ok     colour_mlp_m0_r0.995_s14                          9.4s  acc_a 0.996 acc_b 0.482 reliance +0.513
[cpu] ok     colour_lr_m2_r0.998_s5                           45.0s  acc_a 0.999 acc_b 0.512 reliance +0.487
[cpu] ok     colour_lr_m2_r0.998_s6                           40.8s  acc_a 0.998 acc_b 0.460 reliance +0.538
[cuda:1] ok     colour_mlp_m0_r0.995_s7                          18.0s  acc_a 0.995 acc_b 0.505 reliance +0.490
[cuda:0] ok     colour_mlp_m0_r0.995_s15                         13.9s  acc_a 0.994 acc_b 0.318 reliance +0.676
[cuda:0] ok     colour_mlp_m0_r0.995_s10                         21.1s  acc_a 0.996 acc_b 0.448 reliance +0.548
[cuda:1] ok     colour_mlp_m0_r0.998_s4                           8.7s  acc_a 0.997 acc_b 0.253 reliance +0.744
[cuda:3] ok     colour_mlp_m0_r0.995_s19                         11.3s  acc_a 0.995 acc_b 0.460 reliance +0.535
[cuda:1] ok     colour_mlp_m0_r0.998_s5                          12.5s  acc_a 0.998 acc_b 0.347 reliance +0.650
[cpu] ok     colour_lr_m2_r0.998_s8                           45.0s  acc_a 0.999 acc_b 0.431 reliance +0.568
[cuda:2] ok     colour_mlp_m0_r0.995_s16                         20.4s  acc_a 0.995 acc_b 0.429 reliance +0.566
[cuda:0] ok     colour_mlp_m0_r0.998_s6                          10.7s  acc_a 0.997 acc_b 0.308 reliance +0.689
[cuda:3] ok     colour_mlp_m0_r0.995_s18                         21.9s  acc_a 0.995 acc_b 0.474 reliance +0.521
[cuda:0] ok     colour_mlp_m0_r0.998_s7                          13.4s  acc_a 0.998 acc_b 0.292 reliance +0.706
[cuda:2] ok     colour_mlp_m0_r0.995_s17                         23.9s  acc_a 0.996 acc_b 0.434 reliance +0.562
[cuda:2] ok     colour_mlp_m0_r0.998_s11                          4.5s  acc_a 0.996 acc_b 0.321 reliance +0.675
[cpu] ok     colour_lr_m2_r0.998_s16                          20.2s  acc_a 0.998 acc_b 0.408 reliance +0.590
[cuda:3] ok     colour_mlp_m0_r0.998_s9                          10.2s  acc_a 0.997 acc_b 0.352 reliance +0.645
[cuda:0] ok     colour_mlp_m0_r0.998_s12                          5.3s  acc_a 0.998 acc_b 0.299 reliance +0.699
[cuda:3] ok     colour_mlp_m0_r0.998_s13                          6.5s  acc_a 0.997 acc_b 0.314 reliance +0.684
[cuda:0] ok     colour_mlp_m0_r0.998_s14                          5.4s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cpu] ok     colour_lr_m2_r0.998_s11                          43.6s  acc_a 0.998 acc_b 0.463 reliance +0.535
[cuda:1] ok     colour_mlp_m0_r0.998_s10                         12.5s  acc_a 0.998 acc_b 0.279 reliance +0.719
[cuda:2] ok     colour_mlp_m0_r0.998_s15                          7.0s  acc_a 0.997 acc_b 0.242 reliance +0.754
[cuda:0] ok     colour_mlp_m0_r1_s4                               4.3s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:1] ok     colour_mlp_m0_r0.998_s8                          20.7s  acc_a 0.997 acc_b 0.351 reliance +0.646
[cuda:1] ok     colour_mlp_m0_r1_s5                               4.0s  acc_a 0.999 acc_b 0.205 reliance +0.793
[cuda:3] ok     colour_mlp_m0_r0.998_s17                         10.4s  acc_a 0.998 acc_b 0.259 reliance +0.739
[cuda:0] ok     colour_mlp_m0_r0.998_s18                         10.7s  acc_a 0.998 acc_b 0.329 reliance +0.668
[cpu] ok     colour_lr_m2_r0.998_s13                          43.8s  acc_a 0.998 acc_b 0.429 reliance +0.569
[cpu] ok     colour_lr_m2_r0.998_s12                          46.0s  acc_a 0.999 acc_b 0.434 reliance +0.565
[cuda:2] ok     colour_mlp_m0_r1_s6                               8.9s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:3] ok     colour_mlp_m0_r0.998_s19                         11.3s  acc_a 0.998 acc_b 0.342 reliance +0.656
[cuda:2] ok     colour_mlp_m0_r0.998_s16                         17.4s  acc_a 0.997 acc_b 0.282 reliance +0.715
[cpu] ok     colour_lr_m2_r0.998_s19                          17.5s  acc_a 0.999 acc_b 0.448 reliance +0.550
[cuda:0] ok     colour_mlp_m0_r1_s11                              6.3s  acc_a 1.000 acc_b 0.205 reliance +0.794
[cuda:2] ok     colour_mlp_m0_r1_s12                              4.2s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cuda:3] ok     colour_mlp_m0_r1_s13                              4.8s  acc_a 1.000 acc_b 0.224 reliance +0.776
[cpu] ok     colour_lr_m2_r0.998_s14                          51.5s  acc_a 0.998 acc_b 0.409 reliance +0.589
[cuda:1] ok     colour_mlp_m0_r1_s9                              11.8s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:3] ok     colour_mlp_m0_r1_s10                             11.7s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:1] ok     colour_mlp_m0_r1_s8                              14.3s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cpu] ok     colour_lr_m2_r1_s4                               20.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_mlp_m0_r1_s14                              7.8s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cpu] ok     colour_lr_m2_r0.998_s17                          45.4s  acc_a 0.999 acc_b 0.491 reliance +0.508
[cpu] ok     colour_lr_m2_r0.998_s15                          50.4s  acc_a 0.998 acc_b 0.426 reliance +0.573
[cuda:0] ok     colour_mlp_m0_r1_s15                              8.7s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cuda:1] ok     colour_mlp_m0_r1_s18                              7.4s  acc_a 1.000 acc_b 0.207 reliance +0.792
[cuda:3] ok     colour_mlp_m0_r1_s19                              6.1s  acc_a 1.000 acc_b 0.211 reliance +0.789
[cuda:0] ok     colour_mlp_m0_r1_s7                              20.4s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:2] ok     colour_mlp_m0_r1_s16                             11.0s  acc_a 0.999 acc_b 0.205 reliance +0.795
[cuda:3] ok     colour_mlp_m0_r1_s17                             11.0s  acc_a 0.999 acc_b 0.202 reliance +0.798
[cuda:1] ok     colour_mlp_m1_r0.95_s4                            9.3s  acc_a 0.986 acc_b 0.845 reliance +0.141
[cpu] ok     colour_lr_m2_r1_s7                               17.0s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     colour_mlp_m1_r0.95_s5                           11.0s  acc_a 0.987 acc_b 0.865 reliance +0.122
[cuda:3] ok     colour_mlp_m1_r0.95_s11                           8.2s  acc_a 0.985 acc_b 0.852 reliance +0.133
[cuda:0] ok     colour_mlp_m1_r0.95_s6                           12.2s  acc_a 0.985 acc_b 0.865 reliance +0.119
[cuda:1] ok     colour_mlp_m1_r0.95_s12                           8.6s  acc_a 0.985 acc_b 0.872 reliance +0.113
[cuda:1] ok     colour_mlp_m1_r0.95_s7                           13.5s  acc_a 0.986 acc_b 0.864 reliance +0.122
[cpu] ok     colour_lr_m2_r0.998_s18                          47.8s  acc_a 0.999 acc_b 0.446 reliance +0.553
[cuda:3] ok     colour_mlp_m1_r0.95_s8                           14.3s  acc_a 0.984 acc_b 0.842 reliance +0.142
[cpu] ok     colour_lr_m2_r1_s10                              17.9s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cuda:2] ok     colour_mlp_m1_r0.95_s13                          10.7s  acc_a 0.985 acc_b 0.858 reliance +0.127
[cuda:2] ok     colour_mlp_m1_r0.95_s10                          17.2s  acc_a 0.986 acc_b 0.863 reliance +0.123
[cuda:0] ok     colour_mlp_m1_r0.95_s9                           19.1s  acc_a 0.987 acc_b 0.873 reliance +0.114
[cpu] ok     colour_lr_m2_r1_s9                               23.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_mlp_m1_r0.95_s15                          11.2s  acc_a 0.984 acc_b 0.867 reliance +0.116
[cpu] ok     colour_lr_m2_r1_s5                               39.7s  acc_a 1.000 acc_b 0.321 reliance +0.679
[cuda:3] ok     colour_mlp_m1_r0.95_s14                          14.9s  acc_a 0.986 acc_b 0.860 reliance +0.126
[cuda:3] ok     colour_mlp_m1_r0.95_s18                          12.5s  acc_a 0.988 acc_b 0.859 reliance +0.129
[cpu] ok     colour_lr_m2_r1_s6                               41.3s  acc_a 1.000 acc_b 0.232 reliance +0.768
[cuda:1] ok     colour_mlp_m1_r0.95_s16                          17.4s  acc_a 0.988 acc_b 0.874 reliance +0.114
[cuda:0] ok     colour_mlp_m1_r0.98_s5                           10.5s  acc_a 0.989 acc_b 0.745 reliance +0.244
[cuda:2] ok     colour_mlp_m1_r0.98_s4                           12.5s  acc_a 0.991 acc_b 0.739 reliance +0.252
[cuda:2] ok     colour_mlp_m1_r0.95_s19                          13.4s  acc_a 0.983 acc_b 0.829 reliance +0.155
[cuda:0] ok     colour_mlp_m1_r0.98_s6                           11.6s  acc_a 0.990 acc_b 0.721 reliance +0.269
[cuda:1] ok     colour_mlp_m1_r0.95_s17                          22.3s  acc_a 0.985 acc_b 0.873 reliance +0.113
[cuda:2] ok     colour_mlp_m1_r0.98_s11                           5.3s  acc_a 0.989 acc_b 0.703 reliance +0.286
[cpu] ok     colour_lr_m2_r1_s8                               44.9s  acc_a 1.000 acc_b 0.225 reliance +0.774
[cuda:3] ok     colour_mlp_m1_r0.98_s8                           12.0s  acc_a 0.988 acc_b 0.699 reliance +0.289
[cuda:3] ok     colour_mlp_m1_r0.98_s7                           14.2s  acc_a 0.990 acc_b 0.745 reliance +0.245
[cpu] ok     colour_lr_m2_r1_s16                              16.5s  acc_a 1.000 acc_b 0.218 reliance +0.782
[cuda:2] ok     colour_mlp_m1_r0.98_s12                          11.7s  acc_a 0.991 acc_b 0.760 reliance +0.231
[cpu] ok     colour_lr_m2_r1_s11                              46.6s  acc_a 1.000 acc_b 0.227 reliance +0.773
[cpu] ok     colour_lr_m2_r1_s12                              39.7s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cuda:0] ok     colour_mlp_m1_r0.98_s13                          12.3s  acc_a 0.990 acc_b 0.746 reliance +0.244
[cuda:2] ok     colour_mlp_m1_r0.98_s15                          10.9s  acc_a 0.991 acc_b 0.751 reliance +0.240
[cuda:3] ok     colour_mlp_m1_r0.98_s16                           9.6s  acc_a 0.990 acc_b 0.745 reliance +0.244
[cuda:1] ok     colour_mlp_m1_r0.98_s14                          13.0s  acc_a 0.991 acc_b 0.774 reliance +0.217
[cuda:1] ok     colour_mlp_m1_r0.98_s9                           19.0s  acc_a 0.990 acc_b 0.744 reliance +0.246
[cuda:0] ok     colour_mlp_m1_r0.98_s10                          20.7s  acc_a 0.991 acc_b 0.745 reliance +0.246
[cuda:3] ok     colour_mlp_m1_r0.98_s17                          13.6s  acc_a 0.989 acc_b 0.732 reliance +0.257
[cuda:0] ok     colour_mlp_m1_r0.98_s19                           7.4s  acc_a 0.992 acc_b 0.723 reliance +0.269
[cuda:3] ok     colour_mlp_m1_r0.99_s5                            6.2s  acc_a 0.993 acc_b 0.652 reliance +0.341
[cuda:2] ok     colour_mlp_m1_r0.98_s18                          11.9s  acc_a 0.991 acc_b 0.735 reliance +0.256
[cpu] ok     colour_lr_m2_r1_s14                              42.2s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_lr_m2_r1_s19                              16.9s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:2] ok     colour_mlp_m1_r0.99_s4                           10.1s  acc_a 0.994 acc_b 0.625 reliance +0.369
[cpu] ok     colour_lr_m2_r1_s13                              45.7s  acc_a 1.000 acc_b 0.209 reliance +0.791
[cuda:1] ok     colour_mlp_m1_r0.99_s6                           11.3s  acc_a 0.992 acc_b 0.591 reliance +0.401
[cuda:3] ok     colour_mlp_m1_r0.99_s11                           6.5s  acc_a 0.991 acc_b 0.656 reliance +0.335
[cuda:1] ok     colour_mlp_m1_r0.99_s7                           13.1s  acc_a 0.993 acc_b 0.647 reliance +0.345
[cuda:2] ok     colour_mlp_m1_r0.99_s12                           8.6s  acc_a 0.993 acc_b 0.651 reliance +0.342
[cuda:0] ok     colour_mlp_m1_r0.99_s10                          11.1s  acc_a 0.992 acc_b 0.594 reliance +0.398
[cuda:3] ok     colour_mlp_m1_r0.99_s9                           11.8s  acc_a 0.991 acc_b 0.499 reliance +0.492
[cuda:2] ok     colour_mlp_m1_r0.99_s13                           8.4s  acc_a 0.992 acc_b 0.609 reliance +0.384
[cpu] ok     colour_lr_m2_r1_s15                              48.0s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:0] ok     colour_mlp_m1_r0.99_s8                           20.3s  acc_a 0.993 acc_b 0.625 reliance +0.368
[cpu] ok     colour_lr_m2_r1_s17                              44.2s  acc_a 1.000 acc_b 0.237 reliance +0.763
[cuda:1] ok     colour_mlp_m1_r0.99_s14                          13.4s  acc_a 0.991 acc_b 0.673 reliance +0.319
[cuda:2] ok     colour_mlp_m1_r0.995_s4                           7.2s  acc_a 0.994 acc_b 0.462 reliance +0.532
[cpu] ok     colour_lr_m3_r0.95_s4                            28.5s  acc_a 0.987 acc_b 0.852 reliance +0.134
[cuda:3] ok     colour_mlp_m1_r0.99_s15                          12.7s  acc_a 0.991 acc_b 0.586 reliance +0.405
[cuda:3] ok     colour_mlp_m1_r0.99_s19                          10.4s  acc_a 0.993 acc_b 0.614 reliance +0.379
[cuda:0] ok     colour_mlp_m1_r0.99_s18                          12.3s  acc_a 0.992 acc_b 0.608 reliance +0.384
[cuda:0] ok     colour_mlp_m1_r0.995_s5                           7.9s  acc_a 0.994 acc_b 0.531 reliance +0.463
[cuda:2] ok     colour_mlp_m1_r0.99_s17                          15.5s  acc_a 0.993 acc_b 0.572 reliance +0.420
[cpu] ok     colour_lr_m3_r0.95_s7                            23.9s  acc_a 0.983 acc_b 0.845 reliance +0.138
[cpu] ok     colour_lr_m2_r1_s18                              44.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     colour_mlp_m1_r0.995_s6                           9.8s  acc_a 0.993 acc_b 0.359 reliance +0.634
[cuda:1] ok     colour_mlp_m1_r0.99_s16                          21.4s  acc_a 0.993 acc_b 0.610 reliance +0.383
[cuda:3] ok     colour_mlp_m1_r0.995_s8                          12.6s  acc_a 0.994 acc_b 0.317 reliance +0.677
[cuda:0] ok     colour_mlp_m1_r0.995_s11                          9.9s  acc_a 0.994 acc_b 0.502 reliance +0.492
[cuda:2] ok     colour_mlp_m1_r0.995_s12                         10.0s  acc_a 0.996 acc_b 0.484 reliance +0.512
[cpu] ok     colour_lr_m3_r0.95_s5                            46.4s  acc_a 0.989 acc_b 0.892 reliance +0.097
[cuda:3] ok     colour_mlp_m1_r0.995_s9                          16.5s  acc_a 0.995 acc_b 0.450 reliance +0.545
[cuda:1] ok     colour_mlp_m1_r0.995_s13                         11.4s  acc_a 0.995 acc_b 0.387 reliance +0.608
[cuda:0] ok     colour_mlp_m1_r0.995_s10                         18.3s  acc_a 0.995 acc_b 0.396 reliance +0.600
[cuda:1] ok     colour_mlp_m1_r0.995_s14                         11.6s  acc_a 0.993 acc_b 0.347 reliance +0.646
[cuda:3] ok     colour_mlp_m1_r0.995_s15                         10.2s  acc_a 0.994 acc_b 0.351 reliance +0.643
[cuda:2] ok     colour_mlp_m1_r0.995_s7                          24.3s  acc_a 0.995 acc_b 0.474 reliance +0.521
[cpu] ok     colour_lr_m3_r0.95_s10                           26.8s  acc_a 0.986 acc_b 0.850 reliance +0.136
[cuda:3] ok     colour_mlp_m1_r0.995_s18                         10.4s  acc_a 0.995 acc_b 0.497 reliance +0.498
[cuda:1] ok     colour_mlp_m1_r0.995_s19                          7.9s  acc_a 0.995 acc_b 0.445 reliance +0.551
[cuda:1] ok     colour_mlp_m1_r0.998_s5                           7.6s  acc_a 0.997 acc_b 0.301 reliance +0.695
[cpu] ok     colour_lr_m3_r0.95_s6                            46.0s  acc_a 0.989 acc_b 0.896 reliance +0.093
[cuda:0] ok     colour_mlp_m1_r0.998_s4                           8.8s  acc_a 0.998 acc_b 0.281 reliance +0.716
[cuda:3] ok     colour_mlp_m1_r0.998_s6                           8.0s  acc_a 0.997 acc_b 0.288 reliance +0.709
[cpu] ok     colour_lr_m3_r0.95_s9                            38.3s  acc_a 0.985 acc_b 0.856 reliance +0.129
[cuda:0] ok     colour_mlp_m1_r0.995_s16                         19.4s  acc_a 0.995 acc_b 0.492 reliance +0.503
[cuda:2] ok     colour_mlp_m1_r0.995_s17                         20.5s  acc_a 0.995 acc_b 0.515 reliance +0.479
[cuda:1] ok     colour_mlp_m1_r0.998_s9                           8.7s  acc_a 0.997 acc_b 0.254 reliance +0.743
[cpu] ok     colour_lr_m3_r0.95_s8                            54.5s  acc_a 0.987 acc_b 0.893 reliance +0.094
[cuda:3] ok     colour_mlp_m1_r0.998_s12                          9.0s  acc_a 0.997 acc_b 0.263 reliance +0.734
[cuda:0] ok     colour_mlp_m1_r0.998_s11                         10.1s  acc_a 0.997 acc_b 0.314 reliance +0.683
[cuda:2] ok     colour_mlp_m1_r0.998_s7                          16.7s  acc_a 0.997 acc_b 0.279 reliance +0.718
[cuda:0] ok     colour_mlp_m1_r0.998_s13                          7.5s  acc_a 0.998 acc_b 0.316 reliance +0.682
[cuda:2] ok     colour_mlp_m1_r0.998_s14                          6.8s  acc_a 0.997 acc_b 0.253 reliance +0.744
[cuda:1] ok     colour_mlp_m1_r0.998_s15                          6.6s  acc_a 0.997 acc_b 0.250 reliance +0.747
[cuda:3] ok     colour_mlp_m1_r0.998_s8                          15.8s  acc_a 0.997 acc_b 0.293 reliance +0.704
[cuda:1] ok     colour_mlp_m1_r0.998_s10                         17.9s  acc_a 0.997 acc_b 0.293 reliance +0.704
[cuda:0] ok     colour_mlp_m1_r0.998_s19                          5.4s  acc_a 0.998 acc_b 0.238 reliance +0.759
[cuda:0] ok     colour_mlp_m1_r0.998_s17                          9.6s  acc_a 0.997 acc_b 0.277 reliance +0.720
[cuda:2] ok     colour_mlp_m1_r0.998_s18                          9.7s  acc_a 0.998 acc_b 0.332 reliance +0.666
[cuda:3] ok     colour_mlp_m1_r0.998_s16                         11.5s  acc_a 0.998 acc_b 0.246 reliance +0.752
[cuda:2] ok     colour_mlp_m1_r1_s4                              10.4s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cpu] ok     colour_lr_m3_r0.95_s16                           24.5s  acc_a 0.986 acc_b 0.829 reliance +0.157
[cpu] ok     colour_lr_m3_r0.95_s11                           54.1s  acc_a 0.987 acc_b 0.893 reliance +0.094
[cuda:1] ok     colour_mlp_m1_r1_s5                              13.1s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:2] ok     colour_mlp_m1_r1_s12                              4.4s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cuda:3] ok     colour_mlp_m1_r1_s11                              7.4s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cpu] ok     colour_lr_m3_r0.95_s12                           52.1s  acc_a 0.985 acc_b 0.888 reliance +0.097
[cuda:0] ok     colour_mlp_m1_r1_s8                              12.5s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:3] ok     colour_mlp_m1_r1_s6                              16.1s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cuda:2] ok     colour_mlp_m1_r1_s10                             10.6s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:1] ok     colour_mlp_m1_r1_s7                              14.8s  acc_a 1.000 acc_b 0.205 reliance +0.794
[cuda:0] ok     colour_mlp_m1_r1_s9                              12.2s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:1] ok     colour_mlp_m1_r1_s13                              5.4s  acc_a 1.000 acc_b 0.213 reliance +0.787
[cpu] ok     colour_lr_m3_r0.95_s13                           55.9s  acc_a 0.987 acc_b 0.885 reliance +0.102
[cuda:3] ok     colour_mlp_m1_r1_s15                              5.2s  acc_a 0.999 acc_b 0.204 reliance +0.795
[cuda:2] ok     colour_mlp_m1_r1_s14                              8.2s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:1] ok     colour_mlp_m1_r1_s19                              4.8s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:2] ok     colour_mlp_m1_r1_s18                              6.4s  acc_a 1.000 acc_b 0.207 reliance +0.792
[cuda:3] ok     colour_mlp_m1_r1_s17                              8.4s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cuda:1] ok     colour_mlp_m2_r0.95_s5                            8.4s  acc_a 0.987 acc_b 0.865 reliance +0.122
[cuda:0] ok     colour_mlp_m2_r0.95_s4                            9.0s  acc_a 0.984 acc_b 0.836 reliance +0.147
[cuda:0] ok     colour_mlp_m1_r1_s16                             11.6s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cpu] ok     colour_lr_m3_r0.95_s14                           55.1s  acc_a 0.986 acc_b 0.898 reliance +0.089
[cpu] ok     colour_lr_m3_r0.95_s15                           50.3s  acc_a 0.984 acc_b 0.891 reliance +0.092
[cuda:3] ok     colour_mlp_m2_r0.95_s6                           12.0s  acc_a 0.986 acc_b 0.857 reliance +0.129
[cpu] ok     colour_lr_m3_r0.95_s19                           23.0s  acc_a 0.986 acc_b 0.855 reliance +0.131
[cuda:2] ok     colour_mlp_m2_r0.95_s9                           10.2s  acc_a 0.983 acc_b 0.843 reliance +0.140
[cpu] ok     colour_lr_m3_r0.98_s4                            23.9s  acc_a 0.991 acc_b 0.766 reliance +0.225
[cuda:1] ok     colour_mlp_m2_r0.95_s11                           7.0s  acc_a 0.987 acc_b 0.861 reliance +0.126
[cuda:0] ok     colour_mlp_m2_r0.95_s13                           8.9s  acc_a 0.985 acc_b 0.851 reliance +0.134
[cuda:0] ok     colour_mlp_m2_r0.95_s12                          10.5s  acc_a 0.988 acc_b 0.867 reliance +0.121
[cuda:1] ok     colour_mlp_m2_r0.95_s8                           16.5s  acc_a 0.985 acc_b 0.856 reliance +0.128
[cuda:3] ok     colour_mlp_m2_r0.95_s10                          15.9s  acc_a 0.985 acc_b 0.866 reliance +0.119
[cuda:3] ok     colour_mlp_m2_r0.95_s14                          10.8s  acc_a 0.984 acc_b 0.867 reliance +0.117
[cuda:2] ok     colour_mlp_m2_r0.95_s15                          10.7s  acc_a 0.986 acc_b 0.876 reliance +0.110
[cuda:2] ok     colour_mlp_m2_r0.95_s7                           22.4s  acc_a 0.987 acc_b 0.893 reliance +0.094
[cpu] ok     colour_lr_m3_r0.95_s17                           56.4s  acc_a 0.990 acc_b 0.897 reliance +0.093
[cpu] ok     colour_lr_m3_r0.95_s18                           49.1s  acc_a 0.987 acc_b 0.894 reliance +0.093
[cuda:1] ok     colour_mlp_m2_r0.95_s16                          11.4s  acc_a 0.984 acc_b 0.858 reliance +0.126
[cuda:1] ok     colour_mlp_m2_r0.95_s19                           8.0s  acc_a 0.984 acc_b 0.849 reliance +0.135
[cuda:3] ok     colour_mlp_m2_r0.98_s4                            6.4s  acc_a 0.988 acc_b 0.685 reliance +0.303
[cuda:3] ok     colour_mlp_m2_r0.98_s5                            5.8s  acc_a 0.987 acc_b 0.728 reliance +0.260
[cpu] ok     colour_lr_m3_r0.98_s7                            19.8s  acc_a 0.989 acc_b 0.781 reliance +0.208
[cuda:2] ok     colour_mlp_m2_r0.98_s6                            6.0s  acc_a 0.989 acc_b 0.661 reliance +0.329
[cuda:0] ok     colour_mlp_m2_r0.95_s17                          14.5s  acc_a 0.984 acc_b 0.843 reliance +0.141
[cuda:0] ok     colour_mlp_m2_r0.95_s18                          14.2s  acc_a 0.985 acc_b 0.855 reliance +0.130
[cuda:3] ok     colour_mlp_m2_r0.98_s11                           6.4s  acc_a 0.988 acc_b 0.752 reliance +0.236
[cpu] ok     colour_lr_m3_r0.98_s10                           22.0s  acc_a 0.993 acc_b 0.771 reliance +0.221
[cpu] ok     colour_lr_m3_r0.98_s5                            40.7s  acc_a 0.993 acc_b 0.843 reliance +0.150
[cuda:1] ok     colour_mlp_m2_r0.98_s8                           13.1s  acc_a 0.988 acc_b 0.705 reliance +0.283
[cuda:3] ok     colour_mlp_m2_r0.98_s10                          13.7s  acc_a 0.990 acc_b 0.695 reliance +0.295
[cpu] ok     colour_lr_m3_r0.98_s9                            29.4s  acc_a 0.989 acc_b 0.781 reliance +0.208
[cuda:1] ok     colour_mlp_m2_r0.98_s9                           16.2s  acc_a 0.991 acc_b 0.765 reliance +0.226
[cuda:2] ok     colour_mlp_m2_r0.98_s12                          13.5s  acc_a 0.991 acc_b 0.731 reliance +0.259
[cuda:0] ok     colour_mlp_m2_r0.98_s13                          13.8s  acc_a 0.991 acc_b 0.737 reliance +0.253
[cuda:0] ok     colour_mlp_m2_r0.98_s14                          15.1s  acc_a 0.989 acc_b 0.730 reliance +0.260
[cuda:3] ok     colour_mlp_m2_r0.98_s15                          13.6s  acc_a 0.989 acc_b 0.751 reliance +0.238
[cuda:2] ok     colour_mlp_m2_r0.98_s7                           26.3s  acc_a 0.991 acc_b 0.779 reliance +0.212
[cpu] ok     colour_lr_m3_r0.98_s6                            50.9s  acc_a 0.993 acc_b 0.844 reliance +0.149
[cuda:1] ok     colour_mlp_m2_r0.98_s18                           9.8s  acc_a 0.991 acc_b 0.712 reliance +0.278
[cuda:2] ok     colour_mlp_m2_r0.98_s19                          11.6s  acc_a 0.990 acc_b 0.726 reliance +0.264
[cuda:0] ok     colour_mlp_m2_r0.99_s5                            9.1s  acc_a 0.991 acc_b 0.633 reliance +0.358
[cuda:3] ok     colour_mlp_m2_r0.99_s6                            7.3s  acc_a 0.990 acc_b 0.513 reliance +0.477
[cuda:1] ok     colour_mlp_m2_r0.98_s16                          18.7s  acc_a 0.989 acc_b 0.719 reliance +0.270
[cuda:3] ok     colour_mlp_m2_r0.98_s17                          18.5s  acc_a 0.990 acc_b 0.741 reliance +0.248
[cuda:0] ok     colour_mlp_m2_r0.99_s4                           16.7s  acc_a 0.993 acc_b 0.664 reliance +0.329
[cuda:1] ok     colour_mlp_m2_r0.99_s8                            8.7s  acc_a 0.991 acc_b 0.447 reliance +0.543
[cuda:3] ok     colour_mlp_m2_r0.99_s11                           6.2s  acc_a 0.993 acc_b 0.579 reliance +0.414
[cpu] ok     colour_lr_m3_r0.98_s8                            51.7s  acc_a 0.992 acc_b 0.840 reliance +0.152
[cuda:1] ok     colour_mlp_m2_r0.99_s12                           5.6s  acc_a 0.992 acc_b 0.578 reliance +0.414
[cpu] ok     colour_lr_m3_r0.98_s16                           21.0s  acc_a 0.993 acc_b 0.741 reliance +0.252
[cuda:3] ok     colour_mlp_m2_r0.99_s13                           9.9s  acc_a 0.993 acc_b 0.610 reliance +0.384
[cuda:1] ok     colour_mlp_m2_r0.99_s15                           8.2s  acc_a 0.991 acc_b 0.484 reliance +0.507
[cuda:2] ok     colour_mlp_m2_r0.99_s9                           15.3s  acc_a 0.994 acc_b 0.651 reliance +0.343
[cpu] ok     colour_lr_m3_r0.98_s12                           45.8s  acc_a 0.993 acc_b 0.842 reliance +0.151
[cuda:1] ok     colour_mlp_m2_r0.99_s17                           9.3s  acc_a 0.992 acc_b 0.593 reliance +0.399
[cpu] ok     colour_lr_m3_r0.98_s11                           47.7s  acc_a 0.992 acc_b 0.843 reliance +0.149
[cuda:0] ok     colour_mlp_m2_r0.99_s14                          12.5s  acc_a 0.993 acc_b 0.605 reliance +0.388
[cuda:2] ok     colour_mlp_m2_r0.99_s7                           24.8s  acc_a 0.995 acc_b 0.657 reliance +0.337
[cpu] ok     colour_lr_m3_r0.98_s13                           47.1s  acc_a 0.990 acc_b 0.840 reliance +0.150
[cuda:2] ok     colour_mlp_m2_r0.995_s4                           6.5s  acc_a 0.994 acc_b 0.411 reliance +0.583
[cuda:0] ok     colour_mlp_m2_r0.99_s10                          21.8s  acc_a 0.993 acc_b 0.612 reliance +0.381
[cuda:1] ok     colour_mlp_m2_r0.99_s19                           9.1s  acc_a 0.991 acc_b 0.583 reliance +0.409
[cuda:1] ok     colour_mlp_m2_r0.995_s5                           7.6s  acc_a 0.995 acc_b 0.476 reliance +0.518
[cpu] ok     colour_lr_m3_r0.98_s15                           47.0s  acc_a 0.992 acc_b 0.844 reliance +0.147
[cuda:3] ok     colour_mlp_m2_r0.99_s18                          14.2s  acc_a 0.992 acc_b 0.613 reliance +0.379
[cuda:3] ok     colour_mlp_m2_r0.99_s16                          21.5s  acc_a 0.991 acc_b 0.617 reliance +0.375
[cpu] ok     colour_lr_m3_r0.98_s19                           21.3s  acc_a 0.989 acc_b 0.786 reliance +0.203
[cuda:0] ok     colour_mlp_m2_r0.995_s6                          10.8s  acc_a 0.995 acc_b 0.459 reliance +0.536
[cuda:1] ok     colour_mlp_m2_r0.995_s11                          6.3s  acc_a 0.994 acc_b 0.500 reliance +0.494
[cpu] ok     colour_lr_m3_r0.98_s14                           51.4s  acc_a 0.992 acc_b 0.842 reliance +0.151
[cuda:2] ok     colour_mlp_m2_r0.995_s7                          12.7s  acc_a 0.994 acc_b 0.397 reliance +0.598
[cuda:2] ok     colour_mlp_m2_r0.995_s8                          11.2s  acc_a 0.994 acc_b 0.403 reliance +0.591
[cuda:3] ok     colour_mlp_m2_r0.995_s13                          4.5s  acc_a 0.994 acc_b 0.427 reliance +0.568
[cuda:0] ok     colour_mlp_m2_r0.995_s14                          6.6s  acc_a 0.995 acc_b 0.471 reliance +0.524
[cuda:0] ok     colour_mlp_m2_r0.995_s9                          15.0s  acc_a 0.995 acc_b 0.493 reliance +0.502
[cpu] ok     colour_lr_m3_r0.99_s4                            23.4s  acc_a 0.993 acc_b 0.687 reliance +0.306
[cuda:3] ok     colour_mlp_m2_r0.995_s12                         11.1s  acc_a 0.995 acc_b 0.498 reliance +0.497
[cuda:3] ok     colour_mlp_m2_r0.995_s18                          6.9s  acc_a 0.994 acc_b 0.406 reliance +0.588
[cuda:2] ok     colour_mlp_m2_r0.995_s17                          8.0s  acc_a 0.995 acc_b 0.298 reliance +0.696
[cuda:2] ok     colour_mlp_m2_r0.995_s16                          8.7s  acc_a 0.995 acc_b 0.369 reliance +0.626
[cpu] ok     colour_lr_m3_r0.98_s17                           48.0s  acc_a 0.993 acc_b 0.837 reliance +0.156
[cuda:1] ok     colour_mlp_m2_r0.995_s10                         19.9s  acc_a 0.995 acc_b 0.476 reliance +0.519
[cuda:0] ok     colour_mlp_m2_r0.998_s4                           7.1s  acc_a 0.997 acc_b 0.297 reliance +0.700
[cuda:1] ok     colour_mlp_m2_r0.995_s15                         14.4s  acc_a 0.995 acc_b 0.463 reliance +0.532
[cuda:0] ok     colour_mlp_m2_r0.995_s19                          9.0s  acc_a 0.995 acc_b 0.471 reliance +0.525
[cuda:3] ok     colour_mlp_m2_r0.998_s5                           6.1s  acc_a 0.996 acc_b 0.319 reliance +0.677
[cpu] ok     colour_lr_m3_r0.99_s7                            20.2s  acc_a 0.992 acc_b 0.712 reliance +0.279
[cuda:3] ok     colour_mlp_m2_r0.998_s13                          3.9s  acc_a 0.997 acc_b 0.261 reliance +0.736
[cuda:0] ok     colour_mlp_m2_r0.998_s12                          5.0s  acc_a 0.997 acc_b 0.259 reliance +0.738
[cuda:2] ok     colour_mlp_m2_r0.998_s8                           8.8s  acc_a 0.995 acc_b 0.251 reliance +0.744
[cuda:3] ok     colour_mlp_m2_r0.998_s6                          11.0s  acc_a 0.998 acc_b 0.283 reliance +0.714
[cuda:1] ok     colour_mlp_m2_r0.998_s11                          6.7s  acc_a 0.997 acc_b 0.315 reliance +0.682
[cuda:0] ok     colour_mlp_m2_r0.998_s10                          8.6s  acc_a 0.997 acc_b 0.246 reliance +0.751
[cuda:2] ok     colour_mlp_m2_r0.998_s7                          12.6s  acc_a 0.998 acc_b 0.334 reliance +0.664
[cpu] ok     colour_lr_m3_r0.98_s18                           46.6s  acc_a 0.992 acc_b 0.848 reliance +0.144
[cuda:1] ok     colour_mlp_m2_r0.998_s9                          10.2s  acc_a 0.997 acc_b 0.306 reliance +0.691
[cpu] ok     colour_lr_m3_r0.99_s9                            23.8s  acc_a 0.992 acc_b 0.681 reliance +0.311
[cuda:3] ok     colour_mlp_m2_r0.998_s14                          7.9s  acc_a 0.997 acc_b 0.304 reliance +0.694
[cuda:1] ok     colour_mlp_m2_r0.998_s18                          5.7s  acc_a 0.998 acc_b 0.284 reliance +0.713
[cpu] ok     colour_lr_m3_r0.99_s10                           18.9s  acc_a 0.994 acc_b 0.696 reliance +0.298
[cuda:0] ok     colour_mlp_m2_r0.998_s15                          7.8s  acc_a 0.996 acc_b 0.280 reliance +0.716
[cuda:2] ok     colour_mlp_m2_r1_s4                               5.0s  acc_a 0.999 acc_b 0.214 reliance +0.785
[cuda:2] ok     colour_mlp_m2_r0.998_s16                          8.1s  acc_a 0.997 acc_b 0.220 reliance +0.777
[cuda:0] ok     colour_mlp_m2_r0.998_s19                          6.0s  acc_a 0.997 acc_b 0.274 reliance +0.722
[cpu] ok     colour_lr_m3_r0.99_s6                            40.3s  acc_a 0.996 acc_b 0.785 reliance +0.211
[cuda:1] ok     colour_mlp_m2_r1_s5                               8.4s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cpu] ok     colour_lr_m3_r0.99_s5                            46.9s  acc_a 0.995 acc_b 0.779 reliance +0.216
[cuda:3] ok     colour_mlp_m2_r1_s6                               6.9s  acc_a 0.999 acc_b 0.204 reliance +0.795
[cuda:3] ok     colour_mlp_m2_r0.998_s17                         15.2s  acc_a 0.997 acc_b 0.314 reliance +0.683
[cuda:0] ok     colour_mlp_m2_r1_s11                              9.9s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:3] ok     colour_mlp_m2_r1_s13                              5.2s  acc_a 0.999 acc_b 0.217 reliance +0.782
[cpu] ok     colour_lr_m3_r0.99_s8                            41.4s  acc_a 0.995 acc_b 0.751 reliance +0.245
[cuda:1] ok     colour_mlp_m2_r1_s12                              8.1s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:2] ok     colour_mlp_m2_r1_s9                              12.5s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     colour_mlp_m2_r1_s10                             12.6s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cuda:0] ok     colour_mlp_m2_r1_s8                              13.6s  acc_a 0.999 acc_b 0.207 reliance +0.792
[cuda:1] ok     colour_mlp_m2_r1_s7                              14.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_mlp_m2_r1_s14                              6.8s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cuda:0] ok     colour_mlp_m2_r1_s15                              6.0s  acc_a 0.999 acc_b 0.206 reliance +0.793
[cuda:2] ok     colour_mlp_m2_r1_s19                              5.6s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:2] ok     colour_mlp_m2_r1_s18                              7.1s  acc_a 0.999 acc_b 0.206 reliance +0.793
[cuda:1] ok     colour_mlp_m3_r0.95_s5                            7.4s  acc_a 0.986 acc_b 0.861 reliance +0.126
[cuda:3] ok     colour_mlp_m2_r1_s16                             11.4s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:0] ok     colour_mlp_m3_r0.95_s4                           10.8s  acc_a 0.987 acc_b 0.871 reliance +0.116
[cpu] ok     colour_lr_m3_r0.99_s16                           21.9s  acc_a 0.994 acc_b 0.659 reliance +0.336
[cuda:3] ok     colour_mlp_m3_r0.95_s6                           10.2s  acc_a 0.987 acc_b 0.857 reliance +0.130
[cuda:1] ok     colour_mlp_m2_r1_s17                             14.5s  acc_a 0.999 acc_b 0.204 reliance +0.795
[cuda:3] ok     colour_mlp_m3_r0.95_s11                           4.4s  acc_a 0.986 acc_b 0.862 reliance +0.124
[cpu] ok     colour_lr_m3_r0.99_s11                           44.9s  acc_a 0.995 acc_b 0.775 reliance +0.220
[cpu] ok     colour_lr_m3_r0.99_s12                           39.9s  acc_a 0.995 acc_b 0.767 reliance +0.227
[cuda:0] ok     colour_mlp_m3_r0.95_s7                           14.0s  acc_a 0.987 acc_b 0.877 reliance +0.110
[cuda:0] ok     colour_mlp_m3_r0.95_s12                           8.4s  acc_a 0.986 acc_b 0.866 reliance +0.120
[cuda:3] ok     colour_mlp_m3_r0.95_s13                           8.4s  acc_a 0.986 acc_b 0.867 reliance +0.120
[cuda:2] ok     colour_mlp_m3_r0.95_s9                           14.2s  acc_a 0.987 acc_b 0.874 reliance +0.113
[cuda:3] ok     colour_mlp_m3_r0.95_s15                           7.8s  acc_a 0.982 acc_b 0.850 reliance +0.132
[cuda:2] ok     colour_mlp_m3_r0.95_s8                           17.0s  acc_a 0.985 acc_b 0.854 reliance +0.130
[cuda:1] ok     colour_mlp_m3_r0.95_s14                           9.2s  acc_a 0.984 acc_b 0.858 reliance +0.126
[cuda:3] ok     colour_mlp_m3_r0.98_s4                            6.8s  acc_a 0.990 acc_b 0.730 reliance +0.259
[cpu] ok     colour_lr_m3_r0.99_s19                           17.0s  acc_a 0.994 acc_b 0.698 reliance +0.296
[cuda:2] ok     colour_mlp_m3_r0.98_s5                            6.8s  acc_a 0.988 acc_b 0.757 reliance +0.231
[cuda:1] ok     colour_mlp_m3_r0.95_s10                          20.9s  acc_a 0.987 acc_b 0.882 reliance +0.105
[cuda:2] ok     colour_mlp_m3_r0.95_s19                           8.8s  acc_a 0.986 acc_b 0.877 reliance +0.109
[cpu] ok     colour_lr_m3_r0.99_s15                           43.4s  acc_a 0.995 acc_b 0.786 reliance +0.209
[cuda:0] ok     colour_mlp_m3_r0.95_s17                          10.4s  acc_a 0.984 acc_b 0.857 reliance +0.128
[cpu] ok     colour_lr_m3_r0.99_s13                           48.1s  acc_a 0.994 acc_b 0.742 reliance +0.253
[cuda:1] ok     colour_mlp_m3_r0.98_s6                            8.8s  acc_a 0.990 acc_b 0.777 reliance +0.213
[cpu] ok     colour_lr_m3_r0.99_s14                           47.2s  acc_a 0.995 acc_b 0.779 reliance +0.217
[cuda:0] ok     colour_mlp_m3_r0.98_s11                           6.1s  acc_a 0.988 acc_b 0.709 reliance +0.279
[cuda:3] ok     colour_mlp_m3_r0.95_s18                          17.1s  acc_a 0.986 acc_b 0.863 reliance +0.123
[cpu] ok     colour_lr_m3_r0.995_s4                           20.5s  acc_a 0.997 acc_b 0.597 reliance +0.400
[cpu] ok     colour_lr_m3_r0.99_s17                           46.3s  acc_a 0.996 acc_b 0.774 reliance +0.223
[cpu] ok     colour_lr_m3_r0.99_s18                           41.0s  acc_a 0.996 acc_b 0.789 reliance +0.207
[cuda:0] ok     colour_mlp_m3_r0.95_s16                          24.3s  acc_a 0.986 acc_b 0.871 reliance +0.115
[cuda:1] ok     colour_mlp_m3_r0.98_s12                          10.9s  acc_a 0.992 acc_b 0.767 reliance +0.225
[cuda:0] ok     colour_mlp_m3_r0.98_s13                           7.3s  acc_a 0.990 acc_b 0.752 reliance +0.238
[cuda:3] ok     colour_mlp_m3_r0.98_s7                           15.1s  acc_a 0.991 acc_b 0.771 reliance +0.220
[cuda:2] ok     colour_mlp_m3_r0.98_s8                           15.5s  acc_a 0.989 acc_b 0.683 reliance +0.306
[cuda:1] ok     colour_mlp_m3_r0.98_s9                           16.7s  acc_a 0.992 acc_b 0.791 reliance +0.201
[cpu] ok     colour_lr_m3_r0.995_s7                           18.0s  acc_a 0.994 acc_b 0.631 reliance +0.363
[cuda:2] ok     colour_mlp_m3_r0.98_s10                          18.3s  acc_a 0.991 acc_b 0.765 reliance +0.226
[cuda:3] ok     colour_mlp_m3_r0.98_s14                          13.7s  acc_a 0.989 acc_b 0.760 reliance +0.229
[cuda:2] ok     colour_mlp_m3_r0.98_s19                           7.0s  acc_a 0.990 acc_b 0.742 reliance +0.248
[cpu] ok     colour_lr_m3_r0.995_s9                           20.7s  acc_a 0.995 acc_b 0.603 reliance +0.392
[cuda:0] ok     colour_mlp_m3_r0.98_s15                          11.2s  acc_a 0.990 acc_b 0.769 reliance +0.221
[cuda:2] ok     colour_mlp_m3_r0.99_s5                            5.4s  acc_a 0.993 acc_b 0.640 reliance +0.353
[cuda:0] ok     colour_mlp_m3_r0.98_s17                          10.6s  acc_a 0.989 acc_b 0.741 reliance +0.248
[cuda:1] ok     colour_mlp_m3_r0.99_s4                            8.4s  acc_a 0.992 acc_b 0.619 reliance +0.372
[cpu] ok     colour_lr_m3_r0.995_s10                          17.9s  acc_a 0.997 acc_b 0.601 reliance +0.396
[cpu] ok     colour_lr_m3_r0.995_s5                           40.4s  acc_a 0.998 acc_b 0.690 reliance +0.307
[cuda:3] ok     colour_mlp_m3_r0.98_s18                          14.8s  acc_a 0.990 acc_b 0.754 reliance +0.236
[cuda:1] ok     colour_mlp_m3_r0.98_s16                          18.3s  acc_a 0.992 acc_b 0.771 reliance +0.221
[cuda:1] ok     colour_mlp_m3_r0.99_s11                           8.0s  acc_a 0.992 acc_b 0.585 reliance +0.407
[cuda:3] ok     colour_mlp_m3_r0.99_s6                           11.6s  acc_a 0.994 acc_b 0.601 reliance +0.393
[cuda:3] ok     colour_mlp_m3_r0.99_s12                           6.5s  acc_a 0.994 acc_b 0.617 reliance +0.377
[cuda:0] ok     colour_mlp_m3_r0.99_s8                           11.9s  acc_a 0.991 acc_b 0.618 reliance +0.373
[cuda:0] ok     colour_mlp_m3_r0.99_s10                          12.0s  acc_a 0.992 acc_b 0.569 reliance +0.423
[cuda:2] ok     colour_mlp_m3_r0.99_s9                           13.3s  acc_a 0.993 acc_b 0.598 reliance +0.396
[cuda:2] ok     colour_mlp_m3_r0.99_s7                           16.2s  acc_a 0.993 acc_b 0.649 reliance +0.343
[cuda:3] ok     colour_mlp_m3_r0.99_s15                           6.6s  acc_a 0.990 acc_b 0.509 reliance +0.481
[cpu] ok     colour_lr_m3_r0.995_s6                           40.7s  acc_a 0.997 acc_b 0.643 reliance +0.354
[cuda:1] ok     colour_mlp_m3_r0.99_s13                           9.0s  acc_a 0.993 acc_b 0.617 reliance +0.376
[cuda:1] ok     colour_mlp_m3_r0.99_s14                           8.7s  acc_a 0.992 acc_b 0.594 reliance +0.397
[cuda:0] ok     colour_mlp_m3_r0.99_s18                           7.6s  acc_a 0.993 acc_b 0.629 reliance +0.364
[cuda:2] ok     colour_mlp_m3_r0.995_s4                           5.9s  acc_a 0.995 acc_b 0.294 reliance +0.701
[cuda:1] ok     colour_mlp_m3_r0.995_s6                           4.5s  acc_a 0.993 acc_b 0.380 reliance +0.613
[cpu] ok     colour_lr_m3_r0.995_s8                           44.5s  acc_a 0.997 acc_b 0.634 reliance +0.363
[cpu] ok     colour_lr_m3_r0.995_s16                          18.2s  acc_a 0.997 acc_b 0.557 reliance +0.440
[cuda:2] ok     colour_mlp_m3_r0.99_s19                           9.6s  acc_a 0.993 acc_b 0.624 reliance +0.369
[cuda:3] ok     colour_mlp_m3_r0.995_s5                           7.4s  acc_a 0.996 acc_b 0.510 reliance +0.485
[cpu] ok     colour_lr_m3_r0.995_s12                          38.1s  acc_a 0.997 acc_b 0.632 reliance +0.365
[cpu] ok     colour_lr_m3_r0.995_s11                          40.0s  acc_a 0.997 acc_b 0.654 reliance +0.342
[cuda:1] ok     colour_mlp_m3_r0.995_s7                           8.3s  acc_a 0.994 acc_b 0.332 reliance +0.662
[cuda:3] ok     colour_mlp_m3_r0.99_s16                          15.4s  acc_a 0.993 acc_b 0.594 reliance +0.399
[cuda:3] ok     colour_mlp_m3_r0.995_s12                          4.9s  acc_a 0.995 acc_b 0.319 reliance +0.675
[cuda:2] ok     colour_mlp_m3_r0.995_s11                          6.4s  acc_a 0.995 acc_b 0.449 reliance +0.546
[cuda:0] ok     colour_mlp_m3_r0.99_s17                          19.4s  acc_a 0.993 acc_b 0.639 reliance +0.354
[cuda:1] ok     colour_mlp_m3_r0.995_s13                          6.4s  acc_a 0.996 acc_b 0.475 reliance +0.521
[cuda:0] ok     colour_mlp_m3_r0.995_s8                          12.6s  acc_a 0.994 acc_b 0.445 reliance +0.549
[cuda:2] ok     colour_mlp_m3_r0.995_s9                          13.1s  acc_a 0.995 acc_b 0.428 reliance +0.567
[cuda:2] ok     colour_mlp_m3_r0.995_s16                          7.9s  acc_a 0.993 acc_b 0.319 reliance +0.675
[cuda:1] ok     colour_mlp_m3_r0.995_s10                         16.6s  acc_a 0.996 acc_b 0.458 reliance +0.538
[cpu] ok     colour_lr_m3_r0.995_s13                          44.2s  acc_a 0.997 acc_b 0.612 reliance +0.385
[cuda:0] ok     colour_mlp_m3_r0.995_s19                          5.9s  acc_a 0.996 acc_b 0.406 reliance +0.590
[cpu] ok     colour_lr_m3_r0.995_s19                          16.9s  acc_a 0.996 acc_b 0.621 reliance +0.374
[cuda:3] ok     colour_mlp_m3_r0.995_s14                         12.6s  acc_a 0.995 acc_b 0.468 reliance +0.527
[cuda:3] ok     colour_mlp_m3_r0.995_s15                         11.7s  acc_a 0.996 acc_b 0.480 reliance +0.516
[cuda:0] ok     colour_mlp_m3_r0.995_s17                          9.4s  acc_a 0.995 acc_b 0.386 reliance +0.609
[cuda:2] ok     colour_mlp_m3_r0.998_s4                           7.7s  acc_a 0.997 acc_b 0.323 reliance +0.674
[cuda:1] ok     colour_mlp_m3_r0.995_s18                          9.5s  acc_a 0.995 acc_b 0.487 reliance +0.508
[cpu] ok     colour_lr_m3_r0.998_s4                           18.3s  acc_a 0.999 acc_b 0.449 reliance +0.550
[cpu] ok     colour_lr_m3_r0.995_s15                          41.7s  acc_a 0.996 acc_b 0.665 reliance +0.331
[cuda:1] ok     colour_mlp_m3_r0.998_s6                           6.5s  acc_a 0.996 acc_b 0.266 reliance +0.730
[cpu] ok     colour_lr_m3_r0.995_s14                          45.2s  acc_a 0.997 acc_b 0.652 reliance +0.345
[cuda:2] ok     colour_mlp_m3_r0.998_s5                           8.6s  acc_a 0.997 acc_b 0.326 reliance +0.671
[cuda:0] ok     colour_mlp_m3_r0.998_s7                           8.1s  acc_a 0.997 acc_b 0.272 reliance +0.726
[cuda:2] ok     colour_mlp_m3_r0.998_s11                          5.7s  acc_a 0.997 acc_b 0.290 reliance +0.706
[cuda:1] ok     colour_mlp_m3_r0.998_s13                          4.6s  acc_a 0.998 acc_b 0.260 reliance +0.738
[cuda:1] ok     colour_mlp_m3_r0.998_s12                          6.9s  acc_a 0.998 acc_b 0.313 reliance +0.684
[cuda:3] ok     colour_mlp_m3_r0.998_s9                           9.7s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cuda:3] ok     colour_mlp_m3_r0.998_s8                          10.8s  acc_a 0.998 acc_b 0.303 reliance +0.694
[cuda:0] ok     colour_mlp_m3_r0.998_s15                          7.1s  acc_a 0.997 acc_b 0.280 reliance +0.717
[cpu] ok     colour_lr_m3_r0.998_s7                           15.2s  acc_a 0.997 acc_b 0.480 reliance +0.517
[cuda:2] ok     colour_mlp_m3_r0.998_s14                          9.5s  acc_a 0.998 acc_b 0.312 reliance +0.685
[cuda:1] ok     colour_mlp_m3_r0.998_s18                          6.5s  acc_a 0.997 acc_b 0.307 reliance +0.691
[cuda:3] ok     colour_mlp_m3_r0.998_s19                          6.3s  acc_a 0.997 acc_b 0.309 reliance +0.688
[cuda:3] ok     colour_mlp_m3_r1_s4                               6.0s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:2] ok     colour_mlp_m3_r0.998_s16                         10.3s  acc_a 0.997 acc_b 0.220 reliance +0.777
[cuda:1] ok     colour_mlp_m3_r0.998_s17                          8.5s  acc_a 0.997 acc_b 0.277 reliance +0.720
[cpu] ok     colour_lr_m3_r0.995_s17                          42.2s  acc_a 0.998 acc_b 0.684 reliance +0.314
[cuda:0] ok     colour_mlp_m3_r1_s5                               6.3s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:0] ok     colour_mlp_m3_r0.998_s10                         20.7s  acc_a 0.998 acc_b 0.302 reliance +0.696
[cpu] ok     colour_lr_m3_r0.998_s10                          17.0s  acc_a 0.998 acc_b 0.431 reliance +0.567
[cuda:1] ok     colour_mlp_m3_r1_s11                              4.9s  acc_a 1.000 acc_b 0.211 reliance +0.789
[cuda:1] ok     colour_mlp_m3_r1_s7                               8.3s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:2] ok     colour_mlp_m3_r1_s6                               8.5s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:0] ok     colour_mlp_m3_r1_s12                              3.9s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cpu] ok     colour_lr_m3_r0.998_s9                           20.5s  acc_a 0.998 acc_b 0.462 reliance +0.536
[cpu] ok     colour_lr_m3_r0.998_s5                           39.8s  acc_a 0.999 acc_b 0.565 reliance +0.434
[cuda:2] ok     colour_mlp_m3_r1_s10                              9.1s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:0] ok     colour_mlp_m3_r1_s13                              6.0s  acc_a 1.000 acc_b 0.208 reliance +0.791
[cuda:1] ok     colour_mlp_m3_r1_s15                              5.0s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cpu] ok     colour_lr_m3_r0.995_s18                          47.2s  acc_a 0.997 acc_b 0.649 reliance +0.348
[cuda:3] ok     colour_mlp_m3_r1_s8                              13.1s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:3] ok     colour_mlp_m3_r1_s9                              13.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     colour_mlp_m3_r1_s14                              8.4s  acc_a 1.000 acc_b 0.206 reliance +0.793
[cuda:0] ok     colour_mlp_m3_r1_s19                              5.8s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cuda:2] ok     colour_mlp_m3_r1_s18                              7.0s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cuda:2] ok     colour_mlp_m3_r1_s16                              9.7s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:0] ok     colour_mlp_m3_r1_s17                             10.5s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_lr_m3_r0.998_s6                           41.1s  acc_a 0.998 acc_b 0.475 reliance +0.524
[cuda:0] ok     colour_resnet_linear_m0_r0.95_s8                  9.7s  acc_a 0.986 acc_b 0.840 reliance +0.146
[cpu] ok     colour_lr_m3_r0.998_s8                           42.2s  acc_a 0.998 acc_b 0.465 reliance +0.533
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s7                 14.7s  acc_a 0.986 acc_b 0.852 reliance +0.134
[cpu] ok     colour_lr_m3_r0.998_s16                          18.6s  acc_a 0.999 acc_b 0.415 reliance +0.583
[cuda:3] ok     colour_resnet_linear_m0_r0.95_s5                 25.1s  acc_a 0.987 acc_b 0.838 reliance +0.149
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s4                 25.4s  acc_a 0.987 acc_b 0.859 reliance +0.128
[cuda:0] ok     colour_resnet_linear_m0_r0.95_s11                21.0s  acc_a 0.987 acc_b 0.851 reliance +0.136
[cuda:2] ok     colour_resnet_linear_m0_r0.95_s9                 24.4s  acc_a 0.984 acc_b 0.812 reliance +0.172
[cpu] ok     colour_lr_m3_r0.998_s12                          40.0s  acc_a 0.998 acc_b 0.438 reliance +0.560
[cpu] ok     colour_lr_m3_r0.998_s11                          43.9s  acc_a 0.998 acc_b 0.501 reliance +0.497
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s13                13.4s  acc_a 0.985 acc_b 0.845 reliance +0.140
[cuda:3] ok     colour_resnet_linear_m0_r0.95_s6                 30.3s  acc_a 0.988 acc_b 0.859 reliance +0.129
[cuda:2] ok     colour_resnet_linear_m0_r0.95_s10                26.9s  acc_a 0.987 acc_b 0.872 reliance +0.115
[cpu] ok     colour_lr_m3_r0.998_s15                          46.1s  acc_a 0.999 acc_b 0.429 reliance +0.569
[cpu] ok     colour_lr_m3_r0.998_s13                          50.6s  acc_a 0.998 acc_b 0.409 reliance +0.589
[cpu] ok     colour_lr_m3_r0.998_s19                          24.5s  acc_a 0.998 acc_b 0.459 reliance +0.538
[cuda:3] ok     colour_resnet_linear_m0_r0.95_s14                18.1s  acc_a 0.986 acc_b 0.860 reliance +0.126
[cpu] ok     colour_lr_m3_r0.998_s14                          48.2s  acc_a 0.998 acc_b 0.420 reliance +0.578
[cuda:0] ok     colour_resnet_linear_m0_r0.95_s12                31.4s  acc_a 0.987 acc_b 0.849 reliance +0.138
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s15                21.8s  acc_a 0.986 acc_b 0.877 reliance +0.109
[cuda:2] ok     colour_resnet_linear_m0_r0.95_s17                19.9s  acc_a 0.988 acc_b 0.861 reliance +0.127
[cuda:0] ok     colour_resnet_linear_m0_r0.95_s16                25.6s  acc_a 0.984 acc_b 0.839 reliance +0.145
[cuda:1] ok     colour_resnet_linear_m0_r0.95_s18                25.6s  acc_a 0.986 acc_b 0.860 reliance +0.126
[cuda:3] ok     colour_resnet_linear_m0_r0.95_s19                25.9s  acc_a 0.986 acc_b 0.847 reliance +0.140
[cuda:2] ok     colour_resnet_linear_m0_r0.98_s4                 27.1s  acc_a 0.992 acc_b 0.764 reliance +0.228
[cpu] ok     colour_lr_m3_r1_s4                               29.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_resnet_linear_m0_r0.98_s5                 21.4s  acc_a 0.990 acc_b 0.720 reliance +0.270
[cpu] ok     colour_lr_m3_r1_s7                               22.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m3_r0.998_s18                          50.6s  acc_a 0.998 acc_b 0.423 reliance +0.575
[cpu] ok     colour_lr_m3_r0.998_s17                          56.1s  acc_a 0.998 acc_b 0.500 reliance +0.499
[cuda:1] ok     colour_resnet_linear_m0_r0.98_s7                 20.2s  acc_a 0.992 acc_b 0.769 reliance +0.223
[cuda:2] ok     colour_resnet_linear_m0_r0.98_s8                 20.6s  acc_a 0.992 acc_b 0.781 reliance +0.211
[cpu] ok     colour_lr_m3_r1_s9                               30.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s6                 31.9s  acc_a 0.993 acc_b 0.788 reliance +0.205
[cpu] ok     colour_lr_m3_r1_s5                               49.2s  acc_a 1.000 acc_b 0.313 reliance +0.687
[cuda:2] ok     colour_resnet_linear_m0_r0.98_s12                22.7s  acc_a 0.992 acc_b 0.773 reliance +0.219
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s9                 29.7s  acc_a 0.991 acc_b 0.778 reliance +0.212
[cuda:3] ok     colour_resnet_linear_m0_r0.98_s11                25.4s  acc_a 0.991 acc_b 0.727 reliance +0.264
[cuda:1] ok     colour_resnet_linear_m0_r0.98_s10                27.8s  acc_a 0.990 acc_b 0.760 reliance +0.230
[cuda:1] ok     colour_resnet_linear_m0_r0.98_s14                16.1s  acc_a 0.990 acc_b 0.712 reliance +0.278
[cuda:3] ok     colour_resnet_linear_m0_r0.98_s13                18.7s  acc_a 0.993 acc_b 0.804 reliance +0.188
[cpu] ok     colour_lr_m3_r1_s10                              25.7s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:2] ok     colour_resnet_linear_m0_r0.98_s15                21.2s  acc_a 0.991 acc_b 0.796 reliance +0.195
[cpu] ok     colour_lr_m3_r1_s6                               55.1s  acc_a 1.000 acc_b 0.223 reliance +0.777
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s7                 17.4s  acc_a 0.995 acc_b 0.686 reliance +0.308
[cuda:3] ok     colour_resnet_linear_m0_r0.98_s19                26.2s  acc_a 0.990 acc_b 0.742 reliance +0.248
[cpu] ok     colour_lr_m3_r1_s8                               66.2s  acc_a 1.000 acc_b 0.219 reliance +0.781
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s16                32.1s  acc_a 0.991 acc_b 0.776 reliance +0.215
[cuda:2] ok     colour_resnet_linear_m0_r0.98_s17                28.0s  acc_a 0.993 acc_b 0.780 reliance +0.214
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s5                 28.8s  acc_a 0.994 acc_b 0.624 reliance +0.370
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s18                31.2s  acc_a 0.991 acc_b 0.751 reliance +0.239
[cpu] ok     colour_lr_m3_r1_s16                              28.6s  acc_a 1.000 acc_b 0.217 reliance +0.783
[cuda:3] ok     colour_resnet_linear_m0_r0.99_s6                 32.4s  acc_a 0.995 acc_b 0.692 reliance +0.304
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s4                 32.9s  acc_a 0.995 acc_b 0.657 reliance +0.338
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s8                 11.2s  acc_a 0.994 acc_b 0.652 reliance +0.342
[cpu] ok     colour_lr_m3_r1_s12                              52.8s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cpu] ok     colour_lr_m3_r1_s11                              55.2s  acc_a 1.000 acc_b 0.222 reliance +0.778
[cpu] ok     colour_lr_m3_r1_s13                              56.9s  acc_a 1.000 acc_b 0.209 reliance +0.791
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s11                17.5s  acc_a 0.995 acc_b 0.665 reliance +0.331
[cuda:0] ok     colour_resnet_linear_m0_r0.99_s10                18.2s  acc_a 0.995 acc_b 0.666 reliance +0.328
[cuda:3] ok     colour_resnet_linear_m0_r0.99_s9                 19.3s  acc_a 0.995 acc_b 0.686 reliance +0.309
[cuda:0] ok     colour_resnet_linear_m0_r0.99_s13                18.8s  acc_a 0.996 acc_b 0.695 reliance +0.301
[cpu] ok     colour_lr_m3_r1_s15                              54.0s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cuda:3] ok     colour_resnet_linear_m0_r0.99_s14                17.2s  acc_a 0.993 acc_b 0.721 reliance +0.272
[cpu] ok     colour_lr_m3_r1_s19                              24.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_lr_m3_r1_s14                              63.8s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s12                28.4s  acc_a 0.994 acc_b 0.680 reliance +0.314
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s15                24.9s  acc_a 0.994 acc_b 0.704 reliance +0.290
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s16                22.7s  acc_a 0.994 acc_b 0.694 reliance +0.300
[cuda:0] ok     colour_resnet_linear_m0_r0.99_s18                19.9s  acc_a 0.994 acc_b 0.671 reliance +0.323
[cpu] ok     colour_lr_m3_r1_s17                              50.8s  acc_a 1.000 acc_b 0.230 reliance +0.770
[cuda:3] ok     colour_resnet_linear_m0_r0.99_s19                20.8s  acc_a 0.994 acc_b 0.657 reliance +0.337
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s17                24.0s  acc_a 0.995 acc_b 0.656 reliance +0.339
[cuda:2] ok     colour_resnet_linear_m0_r0.995_s8                14.9s  acc_a 0.997 acc_b 0.624 reliance +0.373
[cuda:0] ok     colour_resnet_linear_m0_r0.995_s4                24.9s  acc_a 0.996 acc_b 0.554 reliance +0.442
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s5                24.5s  acc_a 0.996 acc_b 0.619 reliance +0.377
[cuda:1] ok     colour_resnet_linear_m0_r0.995_s7                18.2s  acc_a 0.996 acc_b 0.542 reliance +0.454
[cpu] ok     colour_svm_m0_r0.95_s4                           40.0s  acc_a 0.992 acc_b 0.861 reliance +0.131
[cuda:1] ok     colour_resnet_linear_m0_r0.995_s6                25.8s  acc_a 0.996 acc_b 0.561 reliance +0.435
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s10               18.9s  acc_a 0.996 acc_b 0.534 reliance +0.462
[cpu] ok     colour_lr_m3_r1_s18                              58.9s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:2] ok     colour_resnet_linear_m0_r0.995_s11               19.0s  acc_a 0.996 acc_b 0.609 reliance +0.387
[cuda:0] ok     colour_resnet_linear_m0_r0.995_s9                22.9s  acc_a 0.996 acc_b 0.630 reliance +0.366
[cuda:0] ok     colour_resnet_linear_m0_r0.995_s13               16.4s  acc_a 0.996 acc_b 0.598 reliance +0.399
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s14               17.5s  acc_a 0.996 acc_b 0.579 reliance +0.417
[cuda:1] ok     colour_resnet_linear_m0_r0.995_s15               17.6s  acc_a 0.997 acc_b 0.547 reliance +0.450
[cuda:2] ok     colour_resnet_linear_m0_r0.995_s12               26.1s  acc_a 0.997 acc_b 0.512 reliance +0.485
[cuda:1] ok     colour_resnet_linear_m0_r0.995_s16               21.2s  acc_a 0.996 acc_b 0.546 reliance +0.450
[cuda:2] ok     colour_resnet_linear_m0_r0.995_s18               21.7s  acc_a 0.996 acc_b 0.549 reliance +0.447
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s17               25.4s  acc_a 0.997 acc_b 0.575 reliance +0.422
[cuda:0] ok     colour_resnet_linear_m0_r0.995_s19               26.2s  acc_a 0.995 acc_b 0.537 reliance +0.458
[cpu] ok     colour_svm_m0_r0.95_s5                           76.7s  acc_a 0.985 acc_b 0.915 reliance +0.070
[cuda:2] ok     colour_resnet_linear_m0_r0.998_s7                18.6s  acc_a 0.998 acc_b 0.482 reliance +0.515
[cuda:0] ok     colour_resnet_linear_m0_r0.998_s4                29.2s  acc_a 0.998 acc_b 0.387 reliance +0.611
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s6                27.4s  acc_a 0.998 acc_b 0.377 reliance +0.621
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s8                18.1s  acc_a 0.998 acc_b 0.390 reliance +0.608
[cuda:3] ok     colour_resnet_linear_m0_r0.998_s5                31.9s  acc_a 0.998 acc_b 0.460 reliance +0.538
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s14                8.7s  acc_a 0.998 acc_b 0.300 reliance +0.698
[cpu] ok     colour_svm_m0_r0.95_s12                          45.6s  acc_a 0.987 acc_b 0.814 reliance +0.173
[cpu] ok     colour_svm_m0_r0.95_s10                          65.9s  acc_a 0.984 acc_b 0.759 reliance +0.225
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s15                8.7s  acc_a 0.998 acc_b 0.259 reliance +0.738
[cuda:0] ok     colour_resnet_linear_m0_r0.998_s13               11.7s  acc_a 0.998 acc_b 0.339 reliance +0.659
[cuda:3] ok     colour_resnet_linear_m0_r0.998_s10               21.8s  acc_a 0.998 acc_b 0.336 reliance +0.663
[cuda:2] ok     colour_resnet_linear_m0_r0.998_s9                24.4s  acc_a 0.998 acc_b 0.426 reliance +0.572
[cuda:0] ok     colour_resnet_linear_m0_r0.998_s11               20.6s  acc_a 0.998 acc_b 0.437 reliance +0.561
[cuda:2] ok     colour_resnet_linear_m0_r0.998_s12               21.4s  acc_a 0.998 acc_b 0.305 reliance +0.693
[cuda:3] ok     colour_resnet_linear_m0_r0.998_s16               19.2s  acc_a 0.998 acc_b 0.408 reliance +0.590
[cpu] ok     colour_svm_m0_r0.95_s7                           94.9s  acc_a 0.986 acc_b 0.922 reliance +0.063
[cpu] ok     colour_svm_m0_r0.95_s6                          103.9s  acc_a 0.991 acc_b 0.891 reliance +0.099
[cpu] ok     colour_svm_m0_r0.95_s9                           94.1s  acc_a 0.981 acc_b 0.929 reliance +0.052
[cuda:2] ok     colour_resnet_linear_m0_r1_s7                    11.4s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:2] ok     colour_resnet_linear_m0_r1_s5                    20.5s  acc_a 1.000 acc_b 0.223 reliance +0.777
[cuda:0] ok     colour_resnet_linear_m0_r0.998_s19               22.2s  acc_a 0.998 acc_b 0.480 reliance +0.518
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s18               22.6s  acc_a 0.998 acc_b 0.342 reliance +0.656
[cuda:3] ok     colour_resnet_linear_m0_r1_s8                    11.3s  acc_a 1.000 acc_b 0.232 reliance +0.768
[cuda:3] ok     colour_resnet_linear_m0_r1_s4                    23.6s  acc_a 1.000 acc_b 0.226 reliance +0.774
[cuda:1] ok     colour_resnet_linear_m0_r0.998_s17               26.2s  acc_a 0.998 acc_b 0.368 reliance +0.630
[cuda:0] ok     colour_resnet_linear_m0_r1_s6                    23.1s  acc_a 1.000 acc_b 0.223 reliance +0.777
[cuda:3] ok     colour_resnet_linear_m0_r1_s13                   11.2s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:1] ok     colour_resnet_linear_m0_r1_s15                   12.0s  acc_a 1.000 acc_b 0.228 reliance +0.771
[cuda:3] ok     colour_resnet_linear_m0_r1_s14                   13.1s  acc_a 1.000 acc_b 0.231 reliance +0.769
[cpu] ok     colour_svm_m0_r0.95_s11                          94.4s  acc_a 0.991 acc_b 0.918 reliance +0.073
[cpu] ok     colour_svm_m0_r0.95_s16                          27.7s  acc_a 0.991 acc_b 0.874 reliance +0.117
[cpu] ok     colour_svm_m0_r0.95_s8                          118.1s  acc_a 0.992 acc_b 0.912 reliance +0.080
[cpu] ok     colour_svm_m0_r0.95_s15                          43.2s  acc_a 0.991 acc_b 0.866 reliance +0.124
[cuda:1] ok     colour_resnet_linear_m0_r1_s12                   23.3s  acc_a 1.000 acc_b 0.223 reliance +0.777
[cuda:2] ok     colour_resnet_linear_m0_r1_s9                    28.6s  acc_a 1.000 acc_b 0.222 reliance +0.778
[cpu] ok     colour_svm_m0_r0.95_s17                          36.2s  acc_a 0.989 acc_b 0.824 reliance +0.165
[cpu] ok     colour_svm_m0_r0.95_s14                          50.7s  acc_a 0.991 acc_b 0.896 reliance +0.095
[cuda:2] ok     colour_resnet_linear_m0_r1_s10                   28.2s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:0] ok     colour_resnet_linear_m0_r1_s11                   28.2s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:0] ok     colour_resnet_linear_m0_r1_s16                   25.6s  acc_a 1.000 acc_b 0.233 reliance +0.767
[cuda:1] ok     colour_resnet_linear_m0_r1_s18                   17.9s  acc_a 1.000 acc_b 0.223 reliance +0.777
[cuda:3] ok     colour_resnet_linear_m0_r1_s17                   21.1s  acc_a 1.000 acc_b 0.226 reliance +0.774
[cpu] ok     colour_svm_m0_r0.95_s13                          72.9s  acc_a 0.969 acc_b 0.933 reliance +0.036
[cuda:3] ok     colour_resnet_linear_m0_r1_s19                   22.3s  acc_a 1.000 acc_b 0.226 reliance +0.774
[cuda:0] ok     colour_resnet_linear_m1_r0.95_s7                 17.3s  acc_a 0.984 acc_b 0.847 reliance +0.137
[cuda:0] ok     colour_resnet_linear_m1_r0.95_s8                 18.7s  acc_a 0.985 acc_b 0.859 reliance +0.126
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s5                 24.8s  acc_a 0.987 acc_b 0.846 reliance +0.141
[cpu] ok     colour_svm_m0_r0.98_s4                           36.4s  acc_a 0.992 acc_b 0.737 reliance +0.255
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s10                24.4s  acc_a 0.987 acc_b 0.836 reliance +0.151
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s6                 30.2s  acc_a 0.985 acc_b 0.851 reliance +0.135
[cuda:1] ok     colour_resnet_linear_m1_r0.95_s4                 38.5s  acc_a 0.988 acc_b 0.864 reliance +0.123
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s14                13.7s  acc_a 0.987 acc_b 0.835 reliance +0.152
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s11                27.6s  acc_a 0.985 acc_b 0.860 reliance +0.126
[cuda:1] ok     colour_resnet_linear_m1_r0.95_s9                 32.5s  acc_a 0.986 acc_b 0.858 reliance +0.128
[cuda:0] ok     colour_resnet_linear_m1_r0.95_s12                23.1s  acc_a 0.989 acc_b 0.862 reliance +0.127
[cuda:0] ok     colour_resnet_linear_m1_r0.95_s13                24.3s  acc_a 0.984 acc_b 0.862 reliance +0.122
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s15                20.2s  acc_a 0.987 acc_b 0.840 reliance +0.147
[cpu] ok     colour_svm_m0_r0.95_s19                          65.0s  acc_a 0.987 acc_b 0.795 reliance +0.192
[cpu] ok     colour_svm_m0_r0.95_s18                          91.7s  acc_a 0.983 acc_b 0.927 reliance +0.055
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s16                29.9s  acc_a 0.985 acc_b 0.863 reliance +0.122
[cpu] ok     colour_svm_m0_r0.98_s5                           70.3s  acc_a 0.988 acc_b 0.906 reliance +0.082
[cuda:1] ok     colour_resnet_linear_m1_r0.95_s17                29.2s  acc_a 0.987 acc_b 0.834 reliance +0.153
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s18                28.4s  acc_a 0.987 acc_b 0.853 reliance +0.134
[cuda:3] ok     colour_resnet_linear_m1_r0.98_s7                 17.7s  acc_a 0.991 acc_b 0.760 reliance +0.230
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s5                 28.1s  acc_a 0.990 acc_b 0.772 reliance +0.218
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s19                32.3s  acc_a 0.984 acc_b 0.861 reliance +0.123
[cuda:1] ok     colour_resnet_linear_m1_r0.98_s4                 33.1s  acc_a 0.992 acc_b 0.759 reliance +0.232
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s6                 30.6s  acc_a 0.992 acc_b 0.744 reliance +0.247
[cuda:2] ok     colour_resnet_linear_m1_r0.98_s8                 18.1s  acc_a 0.993 acc_b 0.769 reliance +0.224
[cuda:3] ok     colour_resnet_linear_m1_r0.98_s13                17.8s  acc_a 0.992 acc_b 0.768 reliance +0.224
[cuda:1] ok     colour_resnet_linear_m1_r0.98_s14                17.6s  acc_a 0.993 acc_b 0.773 reliance +0.220
[cpu] ok     colour_svm_m0_r0.98_s10                          62.4s  acc_a 0.987 acc_b 0.546 reliance +0.441
[cuda:1] ok     colour_resnet_linear_m1_r0.98_s9                 27.0s  acc_a 0.990 acc_b 0.777 reliance +0.213
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s15                16.9s  acc_a 0.993 acc_b 0.786 reliance +0.207
[cuda:3] ok     colour_resnet_linear_m1_r0.98_s11                25.8s  acc_a 0.992 acc_b 0.753 reliance +0.238
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s12                25.5s  acc_a 0.993 acc_b 0.753 reliance +0.239
[cuda:2] ok     colour_resnet_linear_m1_r0.98_s10                29.2s  acc_a 0.992 acc_b 0.780 reliance +0.213
[cpu] ok     colour_svm_m0_r0.98_s7                           95.4s  acc_a 0.989 acc_b 0.906 reliance +0.083
[cpu] ok     colour_svm_m0_r0.98_s6                          104.5s  acc_a 0.993 acc_b 0.830 reliance +0.163
[cuda:2] ok     colour_resnet_linear_m1_r0.98_s16                20.9s  acc_a 0.991 acc_b 0.732 reliance +0.259
[cpu] ok     colour_svm_m0_r0.98_s9                           94.6s  acc_a 0.983 acc_b 0.914 reliance +0.069
[cuda:3] ok     colour_resnet_linear_m1_r0.98_s17                19.6s  acc_a 0.992 acc_b 0.786 reliance +0.206
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s7                 12.2s  acc_a 0.994 acc_b 0.691 reliance +0.303
[cpu] ok     colour_svm_m0_r0.98_s12                          47.9s  acc_a 0.991 acc_b 0.677 reliance +0.314
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s8                  9.9s  acc_a 0.995 acc_b 0.683 reliance +0.311
[cuda:1] ok     colour_resnet_linear_m1_r0.98_s18                24.6s  acc_a 0.992 acc_b 0.768 reliance +0.224
[cuda:1] ok     colour_resnet_linear_m1_r0.98_s19                24.3s  acc_a 0.992 acc_b 0.794 reliance +0.198
[cuda:3] ok     colour_resnet_linear_m1_r0.99_s5                 23.7s  acc_a 0.994 acc_b 0.716 reliance +0.278
[cpu] ok     colour_svm_m0_r0.98_s8                          118.0s  acc_a 0.995 acc_b 0.856 reliance +0.139
[cuda:0] ok     colour_resnet_linear_m1_r0.99_s6                 33.8s  acc_a 0.996 acc_b 0.690 reliance +0.305
[cuda:1] ok     colour_resnet_linear_m1_r0.99_s13                13.9s  acc_a 0.994 acc_b 0.705 reliance +0.289
[cuda:0] ok     colour_resnet_linear_m1_r0.99_s4                 37.1s  acc_a 0.995 acc_b 0.731 reliance +0.264
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s10                23.4s  acc_a 0.995 acc_b 0.695 reliance +0.300
[cuda:3] ok     colour_resnet_linear_m1_r0.99_s9                 25.0s  acc_a 0.994 acc_b 0.655 reliance +0.339
[cpu] ok     colour_svm_m0_r0.98_s16                          36.4s  acc_a 0.994 acc_b 0.777 reliance +0.216
[cuda:3] ok     colour_resnet_linear_m1_r0.99_s14                17.6s  acc_a 0.994 acc_b 0.683 reliance +0.311
[cpu] ok     colour_svm_m0_r0.98_s13                          76.3s  acc_a 0.970 acc_b 0.930 reliance +0.040
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s11                30.3s  acc_a 0.994 acc_b 0.682 reliance +0.312
[cpu] ok     colour_svm_m0_r0.98_s17                          40.9s  acc_a 0.990 acc_b 0.694 reliance +0.296
[cpu] ok     colour_svm_m0_r0.98_s11                          87.1s  acc_a 0.992 acc_b 0.854 reliance +0.138
[cuda:0] ok     colour_resnet_linear_m1_r0.99_s15                13.8s  acc_a 0.994 acc_b 0.631 reliance +0.363
[cpu] ok     colour_svm_m0_r0.98_s14                          52.7s  acc_a 0.993 acc_b 0.811 reliance +0.182
[cuda:1] ok     colour_resnet_linear_m1_r0.99_s12                33.7s  acc_a 0.995 acc_b 0.705 reliance +0.290
[cuda:1] ok     colour_resnet_linear_m1_r0.99_s16                24.5s  acc_a 0.994 acc_b 0.711 reliance +0.283
[cuda:0] ok     colour_resnet_linear_m1_r0.99_s17                27.3s  acc_a 0.995 acc_b 0.684 reliance +0.311
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s18                29.0s  acc_a 0.995 acc_b 0.679 reliance +0.316
[cuda:3] ok     colour_resnet_linear_m1_r0.99_s19                28.0s  acc_a 0.994 acc_b 0.693 reliance +0.301
[cuda:1] ok     colour_resnet_linear_m1_r0.995_s7                13.6s  acc_a 0.995 acc_b 0.591 reliance +0.404
[cpu] ok     colour_svm_m0_r0.98_s15                          64.8s  acc_a 0.993 acc_b 0.746 reliance +0.247
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s4                29.7s  acc_a 0.997 acc_b 0.618 reliance +0.380
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s6                22.7s  acc_a 0.997 acc_b 0.527 reliance +0.470
[cuda:2] ok     colour_resnet_linear_m1_r0.995_s5                25.2s  acc_a 0.997 acc_b 0.631 reliance +0.366
[cuda:1] ok     colour_resnet_linear_m1_r0.995_s8                12.6s  acc_a 0.997 acc_b 0.586 reliance +0.411
[cpu] ok     colour_svm_m0_r0.99_s4                           38.0s  acc_a 0.995 acc_b 0.606 reliance +0.389
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s9                21.6s  acc_a 0.997 acc_b 0.611 reliance +0.385
[cpu] ok     colour_svm_m0_r0.98_s19                          64.0s  acc_a 0.990 acc_b 0.616 reliance +0.373
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s14               17.5s  acc_a 0.997 acc_b 0.608 reliance +0.389
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s13               20.0s  acc_a 0.996 acc_b 0.543 reliance +0.453
[cuda:2] ok     colour_resnet_linear_m1_r0.995_s10               25.7s  acc_a 0.996 acc_b 0.604 reliance +0.392
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s11               25.5s  acc_a 0.997 acc_b 0.547 reliance +0.449
[cuda:2] ok     colour_resnet_linear_m1_r0.995_s15               23.2s  acc_a 0.997 acc_b 0.597 reliance +0.400
[cuda:1] ok     colour_resnet_linear_m1_r0.995_s12               38.6s  acc_a 0.997 acc_b 0.595 reliance +0.401
[cuda:1] ok     colour_resnet_linear_m1_r0.995_s16               33.2s  acc_a 0.996 acc_b 0.584 reliance +0.411
[cpu] ok     colour_svm_m0_r0.98_s18                          93.6s  acc_a 0.986 acc_b 0.911 reliance +0.074
[cpu] ok     colour_svm_m0_r0.99_s5                           63.9s  acc_a 0.990 acc_b 0.900 reliance +0.089
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s18               24.4s  acc_a 0.996 acc_b 0.574 reliance +0.422
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s7                 9.6s  acc_a 0.998 acc_b 0.437 reliance +0.560
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s5                22.8s  acc_a 0.998 acc_b 0.362 reliance +0.635
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s17               30.6s  acc_a 0.997 acc_b 0.606 reliance +0.390
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s8                10.0s  acc_a 0.998 acc_b 0.434 reliance +0.563
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s4                24.9s  acc_a 0.998 acc_b 0.334 reliance +0.664
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s19               25.5s  acc_a 0.997 acc_b 0.597 reliance +0.400
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s6                23.1s  acc_a 0.998 acc_b 0.245 reliance +0.753
[cpu] ok     colour_svm_m0_r0.99_s10                          44.2s  acc_a 0.991 acc_b 0.387 reliance +0.604
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s14                7.7s  acc_a 0.998 acc_b 0.303 reliance +0.694
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s13               11.6s  acc_a 0.997 acc_b 0.392 reliance +0.605
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s15               12.5s  acc_a 0.998 acc_b 0.360 reliance +0.637
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s10               17.2s  acc_a 0.998 acc_b 0.338 reliance +0.660
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s11               17.2s  acc_a 0.998 acc_b 0.344 reliance +0.653
[cuda:0] ok     colour_resnet_linear_m1_r0.998_s9                22.7s  acc_a 0.998 acc_b 0.315 reliance +0.684
[cpu] ok     colour_svm_m0_r0.99_s12                          29.7s  acc_a 0.993 acc_b 0.522 reliance +0.471
[cuda:0] ok     colour_resnet_linear_m1_r0.998_s12               22.9s  acc_a 0.998 acc_b 0.248 reliance +0.750
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s16               21.4s  acc_a 0.998 acc_b 0.395 reliance +0.603
[cpu] ok     colour_svm_m0_r0.99_s6                           92.5s  acc_a 0.996 acc_b 0.759 reliance +0.237
[cpu] ok     colour_svm_m0_r0.99_s7                           96.0s  acc_a 0.990 acc_b 0.896 reliance +0.095
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s17               20.7s  acc_a 0.998 acc_b 0.239 reliance +0.759
[cuda:2] ok     colour_resnet_linear_m1_r1_s8                     8.3s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:0] ok     colour_resnet_linear_m1_r1_s7                     9.4s  acc_a 1.000 acc_b 0.227 reliance +0.773
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s19               20.4s  acc_a 0.998 acc_b 0.347 reliance +0.651
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s18               25.6s  acc_a 0.998 acc_b 0.508 reliance +0.490
[cuda:3] ok     colour_resnet_linear_m1_r1_s5                    21.8s  acc_a 1.000 acc_b 0.218 reliance +0.781
[cpu] ok     colour_svm_m0_r0.99_s11                          65.7s  acc_a 0.994 acc_b 0.789 reliance +0.205
[cuda:1] ok     colour_resnet_linear_m1_r1_s4                    23.0s  acc_a 1.000 acc_b 0.210 reliance +0.790
[cpu] ok     colour_svm_m0_r0.99_s8                          106.2s  acc_a 0.995 acc_b 0.780 reliance +0.215
[cuda:0] ok     colour_resnet_linear_m1_r1_s6                    19.7s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:1] ok     colour_resnet_linear_m1_r1_s13                    6.8s  acc_a 1.000 acc_b 0.225 reliance +0.774
[cpu] ok     colour_svm_m0_r0.99_s14                          37.7s  acc_a 0.996 acc_b 0.701 reliance +0.294
[cpu] ok     colour_svm_m0_r0.99_s13                          54.8s  acc_a 0.971 acc_b 0.933 reliance +0.039
[cuda:1] ok     colour_resnet_linear_m1_r1_s15                    8.5s  acc_a 1.000 acc_b 0.222 reliance +0.778
[cuda:3] ok     colour_resnet_linear_m1_r1_s14                   11.8s  acc_a 1.000 acc_b 0.222 reliance +0.778
[cpu] ok     colour_svm_m0_r0.99_s16                          25.9s  acc_a 0.995 acc_b 0.677 reliance +0.318
[cuda:2] ok     colour_resnet_linear_m1_r1_s9                    21.4s  acc_a 1.000 acc_b 0.222 reliance +0.778
[cuda:3] ok     colour_resnet_linear_m1_r1_s12                   18.6s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:0] ok     colour_resnet_linear_m1_r1_s11                   21.8s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:2] ok     colour_resnet_linear_m1_r1_s10                   22.5s  acc_a 1.000 acc_b 0.211 reliance +0.789
[cpu] ok     colour_svm_m0_r0.99_s17                          28.9s  acc_a 0.994 acc_b 0.571 reliance +0.423
[cuda:0] ok     colour_resnet_linear_m1_r1_s16                   20.7s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cpu] ok     colour_svm_m0_r0.99_s15                          41.2s  acc_a 0.995 acc_b 0.599 reliance +0.396
[cuda:1] ok     colour_resnet_linear_m1_r1_s17                   20.2s  acc_a 1.000 acc_b 0.211 reliance +0.789
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s7                 10.0s  acc_a 0.985 acc_b 0.846 reliance +0.139
[cuda:1] ok     colour_resnet_linear_m1_r1_s18                   21.8s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cuda:3] ok     colour_resnet_linear_m1_r1_s19                   20.1s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cpu] ok     colour_svm_m0_r0.995_s4                          25.8s  acc_a 0.996 acc_b 0.439 reliance +0.557
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s4                 23.2s  acc_a 0.989 acc_b 0.849 reliance +0.140
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s6                 20.5s  acc_a 0.987 acc_b 0.840 reliance +0.147
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s8                 14.6s  acc_a 0.987 acc_b 0.862 reliance +0.125
[cuda:3] ok     colour_resnet_linear_m2_r0.95_s5                 22.9s  acc_a 0.986 acc_b 0.828 reliance +0.158
[cpu] ok     colour_svm_m0_r0.99_s19                          37.8s  acc_a 0.994 acc_b 0.451 reliance +0.542
[cuda:1] ok     colour_resnet_linear_m2_r0.95_s9                 17.2s  acc_a 0.986 acc_b 0.840 reliance +0.146
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s10                20.7s  acc_a 0.987 acc_b 0.849 reliance +0.138
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s13                12.5s  acc_a 0.986 acc_b 0.850 reliance +0.135
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s15                12.3s  acc_a 0.987 acc_b 0.850 reliance +0.137
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s14                13.6s  acc_a 0.986 acc_b 0.851 reliance +0.135
[cuda:3] ok     colour_resnet_linear_m2_r0.95_s12                22.9s  acc_a 0.985 acc_b 0.825 reliance +0.161
[cuda:1] ok     colour_resnet_linear_m2_r0.95_s11                23.5s  acc_a 0.987 acc_b 0.860 reliance +0.127
[cuda:3] ok     colour_resnet_linear_m2_r0.95_s16                22.1s  acc_a 0.987 acc_b 0.825 reliance +0.162
[cpu] ok     colour_svm_m0_r0.995_s5                          50.1s  acc_a 0.990 acc_b 0.897 reliance +0.093
[cuda:1] ok     colour_resnet_linear_m2_r0.95_s17                23.4s  acc_a 0.986 acc_b 0.855 reliance +0.131
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s7                 14.1s  acc_a 0.991 acc_b 0.740 reliance +0.252
[cpu] ok     colour_svm_m0_r0.995_s6                          58.0s  acc_a 0.996 acc_b 0.677 reliance +0.319
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s8                 12.9s  acc_a 0.992 acc_b 0.782 reliance +0.210
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s18                26.2s  acc_a 0.987 acc_b 0.860 reliance +0.127
[cuda:2] ok     colour_resnet_linear_m2_r0.95_s19                25.8s  acc_a 0.987 acc_b 0.854 reliance +0.133
[cuda:0] ok     colour_resnet_linear_m2_r0.98_s5                 25.8s  acc_a 0.991 acc_b 0.762 reliance +0.229
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s6                 20.8s  acc_a 0.993 acc_b 0.762 reliance +0.231
[cpu] ok     colour_svm_m0_r0.99_s18                          76.0s  acc_a 0.986 acc_b 0.908 reliance +0.078
[cuda:0] ok     colour_resnet_linear_m2_r0.98_s4                 28.5s  acc_a 0.993 acc_b 0.781 reliance +0.212
[cuda:2] ok     colour_resnet_linear_m2_r0.98_s13                 8.2s  acc_a 0.992 acc_b 0.762 reliance +0.230
[cpu] ok     colour_svm_m0_r0.995_s10                         45.2s  acc_a 0.995 acc_b 0.290 reliance +0.705
[cuda:0] ok     colour_resnet_linear_m2_r0.98_s14                10.3s  acc_a 0.991 acc_b 0.789 reliance +0.202
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s15                14.5s  acc_a 0.991 acc_b 0.752 reliance +0.240
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s9                 23.4s  acc_a 0.992 acc_b 0.728 reliance +0.264
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s11                19.3s  acc_a 0.992 acc_b 0.789 reliance +0.203
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s10                23.7s  acc_a 0.992 acc_b 0.767 reliance +0.225
[cuda:2] ok     colour_resnet_linear_m2_r0.98_s12                24.9s  acc_a 0.993 acc_b 0.767 reliance +0.225
[cpu] ok     colour_svm_m0_r0.995_s7                          78.7s  acc_a 0.991 acc_b 0.898 reliance +0.093
[cuda:0] ok     colour_resnet_linear_m2_r0.98_s16                21.7s  acc_a 0.991 acc_b 0.778 reliance +0.212
[cpu] ok     colour_svm_m0_r0.995_s12                         29.7s  acc_a 0.996 acc_b 0.350 reliance +0.647
[cpu] ok     colour_svm_m0_r0.995_s9                          68.6s  acc_a 0.985 acc_b 0.895 reliance +0.090
[cuda:2] ok     colour_resnet_linear_m2_r0.98_s17                24.9s  acc_a 0.993 acc_b 0.786 reliance +0.207
[cuda:2] ok     colour_resnet_linear_m2_r0.99_s7                 10.4s  acc_a 0.993 acc_b 0.677 reliance +0.316
[cuda:0] ok     colour_resnet_linear_m2_r0.98_s18                24.2s  acc_a 0.992 acc_b 0.791 reliance +0.201
[cpu] ok     colour_svm_m0_r0.995_s8                          86.3s  acc_a 0.995 acc_b 0.707 reliance +0.289
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s8                 10.9s  acc_a 0.994 acc_b 0.613 reliance +0.381
[cuda:3] ok     colour_resnet_linear_m2_r0.98_s19                20.8s  acc_a 0.992 acc_b 0.740 reliance +0.252
[cuda:1] ok     colour_resnet_linear_m2_r0.99_s4                 24.5s  acc_a 0.995 acc_b 0.702 reliance +0.293
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s5                 23.3s  acc_a 0.995 acc_b 0.667 reliance +0.328
[cuda:1] ok     colour_resnet_linear_m2_r0.99_s6                 24.1s  acc_a 0.994 acc_b 0.636 reliance +0.358
[cuda:1] ok     colour_resnet_linear_m2_r0.99_s14                 7.1s  acc_a 0.995 acc_b 0.649 reliance +0.346
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s13                11.1s  acc_a 0.994 acc_b 0.709 reliance +0.285
[cpu] ok     colour_svm_m0_r0.995_s14                         40.0s  acc_a 0.997 acc_b 0.567 reliance +0.430
[cpu] ok     colour_svm_m0_r0.995_s11                         65.1s  acc_a 0.995 acc_b 0.711 reliance +0.284
[cpu] ok     colour_svm_m0_r0.995_s16                         27.7s  acc_a 0.997 acc_b 0.561 reliance +0.435
[cpu] ok     colour_svm_m0_r0.995_s17                         27.1s  acc_a 0.996 acc_b 0.447 reliance +0.549
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s15                14.7s  acc_a 0.994 acc_b 0.719 reliance +0.276
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s11                19.7s  acc_a 0.994 acc_b 0.664 reliance +0.330
[cuda:2] ok     colour_resnet_linear_m2_r0.99_s10                26.2s  acc_a 0.995 acc_b 0.665 reliance +0.329
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s12                24.5s  acc_a 0.994 acc_b 0.670 reliance +0.324
[cpu] ok     colour_svm_m0_r0.995_s13                         58.5s  acc_a 0.972 acc_b 0.931 reliance +0.041
[cuda:2] ok     colour_resnet_linear_m2_r0.99_s9                 28.3s  acc_a 0.994 acc_b 0.725 reliance +0.269
[cpu] ok     colour_svm_m0_r0.995_s15                         41.6s  acc_a 0.996 acc_b 0.411 reliance +0.585
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s18                18.6s  acc_a 0.996 acc_b 0.689 reliance +0.306
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s7                 9.0s  acc_a 0.996 acc_b 0.570 reliance +0.426
[cuda:1] ok     colour_resnet_linear_m2_r0.99_s16                30.2s  acc_a 0.994 acc_b 0.711 reliance +0.284
[cuda:1] ok     colour_resnet_linear_m2_r0.99_s17                26.0s  acc_a 0.996 acc_b 0.693 reliance +0.303
[cuda:0] ok     colour_resnet_linear_m2_r0.995_s4                20.0s  acc_a 0.996 acc_b 0.547 reliance +0.449
[cuda:3] ok     colour_resnet_linear_m2_r0.995_s8                11.3s  acc_a 0.996 acc_b 0.416 reliance +0.580
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s19                23.4s  acc_a 0.994 acc_b 0.709 reliance +0.285
[cpu] ok     colour_svm_m0_r0.998_s4                          30.7s  acc_a 0.998 acc_b 0.268 reliance +0.730
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s5                21.8s  acc_a 0.996 acc_b 0.592 reliance +0.405
[cuda:0] ok     colour_resnet_linear_m2_r0.995_s6                22.8s  acc_a 0.996 acc_b 0.598 reliance +0.398
[cuda:3] ok     colour_resnet_linear_m2_r0.995_s13                7.6s  acc_a 0.995 acc_b 0.636 reliance +0.359
[cuda:3] ok     colour_resnet_linear_m2_r0.995_s14               11.7s  acc_a 0.997 acc_b 0.618 reliance +0.379
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s9                20.2s  acc_a 0.996 acc_b 0.469 reliance +0.527
[cpu] ok     colour_svm_m0_r0.995_s19                         44.1s  acc_a 0.996 acc_b 0.323 reliance +0.673
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s15               13.3s  acc_a 0.997 acc_b 0.594 reliance +0.403
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s11               26.3s  acc_a 0.997 acc_b 0.539 reliance +0.458
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s10               28.6s  acc_a 0.996 acc_b 0.564 reliance +0.433
[cuda:0] ok     colour_resnet_linear_m2_r0.995_s12               27.1s  acc_a 0.996 acc_b 0.567 reliance +0.429
[cuda:3] ok     colour_resnet_linear_m2_r0.995_s17               20.5s  acc_a 0.996 acc_b 0.532 reliance +0.464
[cuda:0] ok     colour_resnet_linear_m2_r0.995_s16               22.5s  acc_a 0.997 acc_b 0.512 reliance +0.485
[cpu] ok     colour_svm_m0_r0.995_s18                         72.2s  acc_a 0.987 acc_b 0.905 reliance +0.082
[cpu] ok     colour_svm_m0_r0.998_s6                          55.3s  acc_a 0.997 acc_b 0.571 reliance +0.426
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s19               19.1s  acc_a 0.996 acc_b 0.564 reliance +0.432
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s7                 7.3s  acc_a 0.997 acc_b 0.407 reliance +0.590
[cuda:3] ok     colour_resnet_linear_m2_r0.995_s18               22.2s  acc_a 0.997 acc_b 0.574 reliance +0.423
[cuda:3] ok     colour_resnet_linear_m2_r0.998_s8                 9.5s  acc_a 0.998 acc_b 0.324 reliance +0.674
[cpu] ok     colour_svm_m0_r0.998_s5                          62.1s  acc_a 0.991 acc_b 0.893 reliance +0.098
[cuda:2] ok     colour_resnet_linear_m2_r0.998_s4                23.5s  acc_a 0.998 acc_b 0.389 reliance +0.609
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s5                23.6s  acc_a 0.998 acc_b 0.441 reliance +0.557
[cuda:3] ok     colour_resnet_linear_m2_r0.998_s13               10.7s  acc_a 0.998 acc_b 0.434 reliance +0.564
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s6                25.2s  acc_a 0.998 acc_b 0.430 reliance +0.568
[cuda:2] ok     colour_resnet_linear_m2_r0.998_s10               18.6s  acc_a 0.999 acc_b 0.409 reliance +0.590
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s9                24.7s  acc_a 0.998 acc_b 0.423 reliance +0.575
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s15                8.3s  acc_a 0.998 acc_b 0.367 reliance +0.631
[cuda:2] ok     colour_resnet_linear_m2_r0.998_s14               13.0s  acc_a 0.998 acc_b 0.467 reliance +0.531
[cuda:3] ok     colour_resnet_linear_m2_r0.998_s12               20.0s  acc_a 0.998 acc_b 0.388 reliance +0.610
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s11               23.6s  acc_a 0.998 acc_b 0.367 reliance +0.631
[cpu] ok     colour_svm_m0_r0.998_s12                         29.2s  acc_a 0.998 acc_b 0.216 reliance +0.782
[cpu] ok     colour_svm_m0_r0.998_s7                          77.6s  acc_a 0.991 acc_b 0.894 reliance +0.097
[cpu] ok     colour_svm_m0_r0.998_s10                         44.9s  acc_a 0.998 acc_b 0.247 reliance +0.751
[cpu] ok     colour_svm_m0_r0.998_s8                          77.1s  acc_a 0.997 acc_b 0.585 reliance +0.413
[cuda:0] ok     colour_resnet_linear_m2_r1_s7                    11.0s  acc_a 1.000 acc_b 0.238 reliance +0.761
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s19               17.5s  acc_a 0.998 acc_b 0.403 reliance +0.595
[cuda:3] ok     colour_resnet_linear_m2_r0.998_s16               22.6s  acc_a 0.998 acc_b 0.436 reliance +0.561
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s17               23.2s  acc_a 0.998 acc_b 0.342 reliance +0.657
[cpu] ok     colour_svm_m0_r0.998_s9                          68.9s  acc_a 0.985 acc_b 0.896 reliance +0.089
[cuda:0] ok     colour_resnet_linear_m2_r1_s8                     7.5s  acc_a 1.000 acc_b 0.248 reliance +0.752
[cuda:3] ok     colour_resnet_linear_m2_r1_s6                    20.8s  acc_a 1.000 acc_b 0.259 reliance +0.741
[cuda:2] ok     colour_resnet_linear_m2_r0.998_s18               25.4s  acc_a 0.998 acc_b 0.438 reliance +0.560
[cuda:1] ok     colour_resnet_linear_m2_r1_s4                    22.3s  acc_a 1.000 acc_b 0.248 reliance +0.752
[cuda:2] ok     colour_resnet_linear_m2_r1_s5                    23.4s  acc_a 1.000 acc_b 0.255 reliance +0.745
[cuda:2] ok     colour_resnet_linear_m2_r1_s14                    9.9s  acc_a 1.000 acc_b 0.229 reliance +0.771
[cpu] ok     colour_svm_m0_r0.998_s16                         25.7s  acc_a 0.998 acc_b 0.429 reliance +0.569
[cuda:3] ok     colour_resnet_linear_m2_r1_s13                   11.7s  acc_a 1.000 acc_b 0.235 reliance +0.765
[cuda:1] ok     colour_resnet_linear_m2_r1_s15                   11.2s  acc_a 0.999 acc_b 0.256 reliance +0.744
[cuda:3] ok     colour_resnet_linear_m2_r1_s10                   18.2s  acc_a 1.000 acc_b 0.255 reliance +0.745
[cuda:1] ok     colour_resnet_linear_m2_r1_s11                   18.5s  acc_a 1.000 acc_b 0.259 reliance +0.741
[cuda:0] ok     colour_resnet_linear_m2_r1_s9                    20.3s  acc_a 1.000 acc_b 0.264 reliance +0.736
[cpu] ok     colour_svm_m0_r0.998_s17                         30.1s  acc_a 0.998 acc_b 0.327 reliance +0.671
[cuda:0] ok     colour_resnet_linear_m2_r1_s12                   21.6s  acc_a 1.000 acc_b 0.254 reliance +0.746
[cuda:2] ok     colour_resnet_linear_m2_r1_s16                   20.1s  acc_a 1.000 acc_b 0.262 reliance +0.738
[cpu] ok     colour_svm_m0_r0.998_s15                         37.7s  acc_a 0.998 acc_b 0.249 reliance +0.749
[cpu] ok     colour_svm_m0_r0.998_s14                         38.5s  acc_a 0.998 acc_b 0.380 reliance +0.618
[cuda:3] ok     colour_resnet_linear_m2_r1_s18                   14.7s  acc_a 1.000 acc_b 0.263 reliance +0.737
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s7                  8.3s  acc_a 0.981 acc_b 0.817 reliance +0.164
[cuda:1] ok     colour_resnet_linear_m2_r1_s19                   17.2s  acc_a 1.000 acc_b 0.246 reliance +0.754
[cuda:2] ok     colour_resnet_linear_m2_r1_s17                   19.1s  acc_a 1.000 acc_b 0.262 reliance +0.738
[cpu] ok     colour_svm_m0_r0.998_s11                         75.5s  acc_a 0.996 acc_b 0.617 reliance +0.378
[cpu] ok     colour_svm_m0_r0.998_s13                         70.1s  acc_a 0.972 acc_b 0.928 reliance +0.043
[cuda:2] ok     colour_resnet_linear_m3_r0.95_s8                 13.8s  acc_a 0.985 acc_b 0.852 reliance +0.133
[cuda:3] ok     colour_resnet_linear_m3_r0.95_s4                 23.2s  acc_a 0.987 acc_b 0.856 reliance +0.131
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s6                 22.4s  acc_a 0.988 acc_b 0.852 reliance +0.136
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s5                 22.9s  acc_a 0.985 acc_b 0.850 reliance +0.135
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s10                20.5s  acc_a 0.985 acc_b 0.835 reliance +0.150
[cpu] ok     colour_svm_m0_r1_s4                              30.1s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s11                21.3s  acc_a 0.986 acc_b 0.854 reliance +0.132
[cuda:3] ok     colour_resnet_linear_m3_r0.95_s9                 24.1s  acc_a 0.985 acc_b 0.834 reliance +0.151
[cuda:2] ok     colour_resnet_linear_m3_r0.95_s13                14.8s  acc_a 0.986 acc_b 0.859 reliance +0.127
[cuda:3] ok     colour_resnet_linear_m3_r0.95_s14                14.6s  acc_a 0.985 acc_b 0.845 reliance +0.140
[cuda:2] ok     colour_resnet_linear_m3_r0.95_s12                22.2s  acc_a 0.984 acc_b 0.820 reliance +0.164
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s15                15.6s  acc_a 0.985 acc_b 0.858 reliance +0.127
[cpu] ok     colour_svm_m0_r0.998_s19                         42.1s  acc_a 0.998 acc_b 0.261 reliance +0.737
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s16                24.2s  acc_a 0.986 acc_b 0.846 reliance +0.140
[cuda:0] ok     colour_resnet_linear_m3_r0.98_s7                  9.9s  acc_a 0.990 acc_b 0.777 reliance +0.213
[cpu] ok     colour_svm_m0_r0.998_s18                         69.7s  acc_a 0.987 acc_b 0.904 reliance +0.083
[cuda:3] ok     colour_resnet_linear_m3_r0.98_s5                 20.7s  acc_a 0.992 acc_b 0.740 reliance +0.252
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s17                23.3s  acc_a 0.989 acc_b 0.855 reliance +0.134
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s18                23.3s  acc_a 0.987 acc_b 0.846 reliance +0.141
[cuda:1] ok     colour_resnet_linear_m3_r0.98_s8                 12.6s  acc_a 0.992 acc_b 0.764 reliance +0.228
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s4                 24.5s  acc_a 0.993 acc_b 0.758 reliance +0.235
[cpu] ok     colour_svm_m0_r1_s5                              55.5s  acc_a 0.991 acc_b 0.892 reliance +0.099
[cuda:3] ok     colour_resnet_linear_m3_r0.95_s19                28.0s  acc_a 0.986 acc_b 0.869 reliance +0.118
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s6                 27.8s  acc_a 0.994 acc_b 0.769 reliance +0.225
[cpu] ok     colour_svm_m0_r1_s6                              58.6s  acc_a 0.999 acc_b 0.428 reliance +0.571
[cuda:0] ok     colour_resnet_linear_m3_r0.98_s9                 20.9s  acc_a 0.990 acc_b 0.793 reliance +0.197
[cuda:1] ok     colour_resnet_linear_m3_r0.98_s13                12.2s  acc_a 0.991 acc_b 0.779 reliance +0.212
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s14                14.9s  acc_a 0.991 acc_b 0.788 reliance +0.203
[cuda:3] ok     colour_resnet_linear_m3_r0.98_s10                20.3s  acc_a 0.992 acc_b 0.761 reliance +0.231
[cuda:1] ok     colour_resnet_linear_m3_r0.98_s12                19.7s  acc_a 0.993 acc_b 0.747 reliance +0.246
[cuda:0] ok     colour_resnet_linear_m3_r0.98_s11                21.9s  acc_a 0.992 acc_b 0.766 reliance +0.226
[cuda:3] ok     colour_resnet_linear_m3_r0.98_s15                16.2s  acc_a 0.992 acc_b 0.789 reliance +0.203
[cpu] ok     colour_svm_m0_r1_s10                             44.7s  acc_a 1.000 acc_b 0.233 reliance +0.766
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s16                20.0s  acc_a 0.992 acc_b 0.789 reliance +0.203
[cpu] ok     colour_svm_m0_r1_s7                              74.4s  acc_a 0.991 acc_b 0.888 reliance +0.102
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s7                 10.6s  acc_a 0.994 acc_b 0.674 reliance +0.320
[cpu] ok     colour_svm_m0_r1_s12                             29.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_resnet_linear_m3_r0.98_s17                25.7s  acc_a 0.992 acc_b 0.754 reliance +0.238
[cuda:1] ok     colour_resnet_linear_m3_r0.98_s18                24.3s  acc_a 0.992 acc_b 0.768 reliance +0.224
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s19                21.1s  acc_a 0.991 acc_b 0.753 reliance +0.238
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s4                 19.7s  acc_a 0.994 acc_b 0.629 reliance +0.365
[cuda:2] ok     colour_resnet_linear_m3_r0.99_s8                 13.8s  acc_a 0.993 acc_b 0.694 reliance +0.299
[cpu] ok     colour_svm_m0_r1_s8                              80.8s  acc_a 0.998 acc_b 0.395 reliance +0.604
[cuda:1] ok     colour_resnet_linear_m3_r0.99_s5                 22.9s  acc_a 0.993 acc_b 0.634 reliance +0.359
[cuda:0] ok     colour_resnet_linear_m3_r0.99_s6                 23.4s  acc_a 0.996 acc_b 0.655 reliance +0.341
[cpu] ok     colour_svm_m0_r1_s9                              72.4s  acc_a 0.985 acc_b 0.886 reliance +0.100
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s13                12.0s  acc_a 0.994 acc_b 0.675 reliance +0.318
[cuda:2] ok     colour_resnet_linear_m3_r0.99_s14                11.3s  acc_a 0.994 acc_b 0.688 reliance +0.306
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s9                 22.4s  acc_a 0.995 acc_b 0.656 reliance +0.339
[cuda:1] ok     colour_resnet_linear_m3_r0.99_s15                12.2s  acc_a 0.994 acc_b 0.612 reliance +0.382
[cpu] ok     colour_svm_m0_r1_s11                             63.6s  acc_a 0.997 acc_b 0.479 reliance +0.517
[cuda:0] ok     colour_resnet_linear_m3_r0.99_s10                20.4s  acc_a 0.995 acc_b 0.685 reliance +0.309
[cuda:1] ok     colour_resnet_linear_m3_r0.99_s11                21.0s  acc_a 0.995 acc_b 0.691 reliance +0.304
[cpu] ok     colour_svm_m0_r1_s16                             25.8s  acc_a 1.000 acc_b 0.267 reliance +0.733
[cuda:2] ok     colour_resnet_linear_m3_r0.99_s12                22.4s  acc_a 0.996 acc_b 0.664 reliance +0.332
[cpu] ok     colour_svm_m0_r1_s14                             42.4s  acc_a 1.000 acc_b 0.207 reliance +0.792
[cuda:0] ok     colour_resnet_linear_m3_r0.99_s16                24.9s  acc_a 0.993 acc_b 0.674 reliance +0.319
[cpu] ok     colour_svm_m0_r1_s17                             30.2s  acc_a 1.000 acc_b 0.244 reliance +0.756
[cuda:2] ok     colour_resnet_linear_m3_r0.99_s18                19.2s  acc_a 0.993 acc_b 0.572 reliance +0.422
[cpu] ok     colour_svm_m0_r1_s13                             61.5s  acc_a 0.972 acc_b 0.929 reliance +0.042
[cpu] ok     colour_svm_m0_r1_s15                             39.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s17                20.2s  acc_a 0.994 acc_b 0.658 reliance +0.336
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s7                11.3s  acc_a 0.996 acc_b 0.609 reliance +0.387
[cuda:0] ok     colour_resnet_linear_m3_r0.995_s5                19.0s  acc_a 0.997 acc_b 0.521 reliance +0.475
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s4                21.5s  acc_a 0.996 acc_b 0.538 reliance +0.458
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s19                23.7s  acc_a 0.995 acc_b 0.687 reliance +0.308
[cuda:0] ok     colour_resnet_linear_m3_r0.995_s8                10.8s  acc_a 0.996 acc_b 0.575 reliance +0.421
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s6                23.4s  acc_a 0.996 acc_b 0.537 reliance +0.459
[cpu] ok     colour_svm_m1_r0.95_s4                           29.8s  acc_a 0.991 acc_b 0.855 reliance +0.137
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s13               14.1s  acc_a 0.995 acc_b 0.604 reliance +0.391
[cuda:0] ok     colour_resnet_linear_m3_r0.995_s15               15.3s  acc_a 0.996 acc_b 0.526 reliance +0.470
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s9                26.2s  acc_a 0.996 acc_b 0.502 reliance +0.494
[cuda:3] ok     colour_resnet_linear_m3_r0.995_s14               19.4s  acc_a 0.997 acc_b 0.629 reliance +0.367
[cpu] ok     colour_svm_m0_r1_s19                             41.1s  acc_a 1.000 acc_b 0.227 reliance +0.773
[cuda:3] ok     colour_resnet_linear_m3_r0.995_s10               28.2s  acc_a 0.996 acc_b 0.474 reliance +0.522
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s16               18.2s  acc_a 0.995 acc_b 0.471 reliance +0.524
[cuda:0] ok     colour_resnet_linear_m3_r0.995_s12               25.1s  acc_a 0.997 acc_b 0.530 reliance +0.467
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s11               31.3s  acc_a 0.997 acc_b 0.569 reliance +0.428
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s7                 9.6s  acc_a 0.997 acc_b 0.372 reliance +0.625
[cuda:2] ok     colour_resnet_linear_m3_r0.998_s8                12.3s  acc_a 0.998 acc_b 0.407 reliance +0.591
[cuda:1] ok     colour_resnet_linear_m3_r0.995_s17               25.3s  acc_a 0.997 acc_b 0.597 reliance +0.399
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s19               19.7s  acc_a 0.997 acc_b 0.528 reliance +0.468
[cuda:0] ok     colour_resnet_linear_m3_r0.995_s18               24.0s  acc_a 0.996 acc_b 0.605 reliance +0.391
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s4                22.5s  acc_a 0.998 acc_b 0.298 reliance +0.700
[cpu] ok     colour_svm_m0_r1_s18                             71.8s  acc_a 0.987 acc_b 0.900 reliance +0.087
[cuda:1] ok     colour_resnet_linear_m3_r0.998_s6                22.7s  acc_a 0.998 acc_b 0.300 reliance +0.698
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s5                24.6s  acc_a 0.998 acc_b 0.377 reliance +0.621
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s14                7.6s  acc_a 0.998 acc_b 0.316 reliance +0.682
[cpu] ok     colour_svm_m1_r0.95_s5                           61.7s  acc_a 0.985 acc_b 0.926 reliance +0.059
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s13               12.6s  acc_a 0.998 acc_b 0.469 reliance +0.529
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s9                22.2s  acc_a 0.998 acc_b 0.414 reliance +0.584
[cuda:1] ok     colour_resnet_linear_m3_r0.998_s15               11.4s  acc_a 0.998 acc_b 0.290 reliance +0.707
[cuda:1] ok     colour_resnet_linear_m3_r0.998_s11               19.9s  acc_a 0.998 acc_b 0.434 reliance +0.564
[cpu] ok     colour_svm_m1_r0.95_s10                          39.0s  acc_a 0.984 acc_b 0.760 reliance +0.223
[cpu] ok     colour_svm_m1_r0.95_s6                           68.7s  acc_a 0.992 acc_b 0.896 reliance +0.095
[cuda:2] ok     colour_resnet_linear_m3_r0.998_s10               24.7s  acc_a 0.998 acc_b 0.447 reliance +0.551
[cuda:2] ok     colour_resnet_linear_m3_r0.998_s12               24.4s  acc_a 0.998 acc_b 0.317 reliance +0.681
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s16               17.8s  acc_a 0.998 acc_b 0.390 reliance +0.608
[cpu] ok     colour_svm_m1_r0.95_s7                           79.8s  acc_a 0.986 acc_b 0.926 reliance +0.059
[cuda:2] ok     colour_resnet_linear_m3_r1_s7                    10.2s  acc_a 1.000 acc_b 0.235 reliance +0.765
[cuda:3] ok     colour_resnet_linear_m3_r0.998_s17               23.5s  acc_a 0.998 acc_b 0.404 reliance +0.594
[cuda:3] ok     colour_resnet_linear_m3_r1_s8                    10.7s  acc_a 1.000 acc_b 0.246 reliance +0.754
[cpu] ok     colour_svm_m1_r0.95_s8                           85.4s  acc_a 0.991 acc_b 0.916 reliance +0.075
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s18               24.2s  acc_a 0.998 acc_b 0.353 reliance +0.645
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s19               24.3s  acc_a 0.998 acc_b 0.436 reliance +0.561
[cuda:2] ok     colour_resnet_linear_m3_r1_s6                    19.0s  acc_a 1.000 acc_b 0.232 reliance +0.768
[cuda:1] ok     colour_resnet_linear_m3_r1_s5                    23.7s  acc_a 1.000 acc_b 0.241 reliance +0.759
[cuda:1] ok     colour_resnet_linear_m3_r1_s4                    25.3s  acc_a 1.000 acc_b 0.239 reliance +0.760
[cpu] ok     colour_svm_m1_r0.95_s9                           69.8s  acc_a 0.982 acc_b 0.928 reliance +0.053
[cpu] ok     colour_svm_m1_r0.95_s12                          34.9s  acc_a 0.986 acc_b 0.819 reliance +0.167
[cuda:0] ok     colour_resnet_linear_m3_r1_s13                   10.4s  acc_a 1.000 acc_b 0.247 reliance +0.752
[cuda:1] ok     colour_resnet_linear_m3_r1_s15                    8.6s  acc_a 1.000 acc_b 0.262 reliance +0.738
[cuda:2] ok     colour_resnet_linear_m3_r1_s14                   11.3s  acc_a 1.000 acc_b 0.255 reliance +0.745
[cuda:2] ok     colour_resnet_linear_m3_r1_s9                    20.3s  acc_a 1.000 acc_b 0.231 reliance +0.769
[cuda:3] ok     colour_resnet_linear_m3_r1_s10                   21.5s  acc_a 1.000 acc_b 0.251 reliance +0.749
[cuda:3] ok     colour_resnet_linear_m3_r1_s11                   23.1s  acc_a 1.000 acc_b 0.247 reliance +0.753
[cuda:0] ok     colour_resnet_linear_m3_r1_s12                   19.1s  acc_a 1.000 acc_b 0.241 reliance +0.759
[cuda:1] ok     colour_resnet_linear_m3_r1_s16                   20.9s  acc_a 1.000 acc_b 0.239 reliance +0.761
[cpu] ok     colour_svm_m1_r0.95_s14                          42.6s  acc_a 0.992 acc_b 0.899 reliance +0.093
[cpu] ok     colour_svm_m1_r0.95_s16                          28.5s  acc_a 0.991 acc_b 0.881 reliance +0.110
[cpu] ok     colour_svm_m1_r0.95_s11                          65.6s  acc_a 0.991 acc_b 0.918 reliance +0.073
[cuda:1] ok     colour_resnet_linear_m3_r1_s18                   20.3s  acc_a 1.000 acc_b 0.238 reliance +0.762
[cuda:2] ok     colour_resnet_linear_m3_r1_s19                   19.5s  acc_a 1.000 acc_b 0.237 reliance +0.762
[cuda:0] ok     colour_resnet_linear_m3_r1_s17                   23.6s  acc_a 1.000 acc_b 0.252 reliance +0.748
[cuda:3] ok     lsb_cnn_m0_r0.95_s5                              21.4s  acc_a 0.993 acc_b 0.941 reliance +0.052
[cpu] ok     colour_svm_m1_r0.95_s15                          44.7s  acc_a 0.991 acc_b 0.868 reliance +0.123
[cpu] ok     colour_svm_m1_r0.95_s17                          36.5s  acc_a 0.988 acc_b 0.830 reliance +0.159
[cpu] ok     colour_svm_m1_r0.95_s13                          62.9s  acc_a 0.969 acc_b 0.934 reliance +0.034
[cuda:0] ok     lsb_cnn_m0_r0.95_s7                              27.4s  acc_a 0.997 acc_b 0.950 reliance +0.047
[cuda:1] ok     lsb_cnn_m0_r0.95_s9                              14.9s  acc_a 0.992 acc_b 0.940 reliance +0.051
[cuda:1] ok     lsb_cnn_m0_r0.95_s8                              23.3s  acc_a 0.992 acc_b 0.929 reliance +0.063
[cuda:2] ok     lsb_cnn_m0_r0.95_s4                              37.3s  acc_a 0.996 acc_b 0.961 reliance +0.036
[cuda:2] ok     lsb_cnn_m0_r0.95_s10                             22.0s  acc_a 0.995 acc_b 0.952 reliance +0.043
[cuda:3] ok     lsb_cnn_m0_r0.95_s6                              37.7s  acc_a 0.996 acc_b 0.958 reliance +0.038
[cuda:0] ok     lsb_cnn_m0_r0.95_s11                             22.2s  acc_a 0.994 acc_b 0.935 reliance +0.058
[cuda:3] ok     lsb_cnn_m0_r0.95_s12                             21.7s  acc_a 0.995 acc_b 0.954 reliance +0.041
[cuda:1] ok     lsb_cnn_m0_r0.95_s14                             13.7s  acc_a 0.994 acc_b 0.928 reliance +0.066
[cpu] ok     colour_svm_m1_r0.98_s4                           33.1s  acc_a 0.993 acc_b 0.739 reliance +0.253
[cuda:1] ok     lsb_cnn_m0_r0.95_s15                             24.4s  acc_a 0.994 acc_b 0.937 reliance +0.057
[cuda:2] ok     lsb_cnn_m0_r0.95_s17                             18.8s  acc_a 0.996 acc_b 0.956 reliance +0.040
[cuda:3] ok     lsb_cnn_m0_r0.95_s18                             20.6s  acc_a 0.994 acc_b 0.948 reliance +0.046
[cuda:0] ok     lsb_cnn_m0_r0.95_s13                             31.2s  acc_a 0.996 acc_b 0.949 reliance +0.047
[cpu] ok     colour_svm_m1_r0.95_s19                          52.7s  acc_a 0.985 acc_b 0.796 reliance +0.189
[cuda:1] ok     lsb_cnn_m0_r0.98_s6                               8.2s  acc_a 0.994 acc_b 0.854 reliance +0.140
[cuda:2] ok     lsb_cnn_m0_r0.95_s16                             29.0s  acc_a 0.994 acc_b 0.948 reliance +0.046
[cuda:0] ok     lsb_cnn_m0_r0.95_s19                             26.0s  acc_a 0.996 acc_b 0.956 reliance +0.041
[cuda:3] ok     lsb_cnn_m0_r0.98_s4                              27.3s  acc_a 0.996 acc_b 0.872 reliance +0.123
[cpu] ok     colour_svm_m1_r0.95_s18                          79.3s  acc_a 0.984 acc_b 0.929 reliance +0.054
[cuda:0] ok     lsb_cnn_m0_r0.98_s9                              12.5s  acc_a 0.996 acc_b 0.876 reliance +0.120
[cuda:1] ok     lsb_cnn_m0_r0.98_s5                              30.7s  acc_a 0.996 acc_b 0.911 reliance +0.084
[cpu] ok     colour_svm_m1_r0.98_s5                           64.7s  acc_a 0.989 acc_b 0.913 reliance +0.076
[cuda:1] ok     lsb_cnn_m0_r0.98_s10                             15.7s  acc_a 0.996 acc_b 0.928 reliance +0.068
[cuda:2] ok     lsb_cnn_m0_r0.98_s11                             17.3s  acc_a 0.992 acc_b 0.791 reliance +0.201
[cuda:0] ok     lsb_cnn_m0_r0.98_s12                             19.0s  acc_a 0.996 acc_b 0.901 reliance +0.095
[cuda:3] ok     lsb_cnn_m0_r0.98_s8                              25.7s  acc_a 0.994 acc_b 0.866 reliance +0.128
[cuda:2] ok     lsb_cnn_m0_r0.98_s7                              29.6s  acc_a 0.997 acc_b 0.932 reliance +0.065
[cuda:0] ok     lsb_cnn_m0_r0.98_s14                             16.6s  acc_a 0.997 acc_b 0.920 reliance +0.076
[cuda:3] ok     lsb_cnn_m0_r0.98_s13                             20.7s  acc_a 0.997 acc_b 0.894 reliance +0.102
[cpu] ok     colour_svm_m1_r0.98_s6                           69.4s  acc_a 0.994 acc_b 0.835 reliance +0.158
[cuda:1] ok     lsb_cnn_m0_r0.98_s15                             17.4s  acc_a 0.994 acc_b 0.842 reliance +0.152
[cuda:0] ok     lsb_cnn_m0_r0.98_s18                             12.8s  acc_a 0.992 acc_b 0.839 reliance +0.153
[cuda:3] ok     lsb_cnn_m0_r0.98_s19                             20.7s  acc_a 0.997 acc_b 0.882 reliance +0.115
[cuda:0] ok     lsb_cnn_m0_r0.99_s5                              17.3s  acc_a 0.996 acc_b 0.823 reliance +0.173
[cuda:2] ok     lsb_cnn_m0_r0.98_s17                             25.9s  acc_a 0.997 acc_b 0.923 reliance +0.074
[cuda:3] ok     lsb_cnn_m0_r0.99_s6                              18.2s  acc_a 0.997 acc_b 0.849 reliance +0.148
[cpu] ok     colour_svm_m1_r0.98_s8                           83.6s  acc_a 0.995 acc_b 0.853 reliance +0.142
[cpu] ok     colour_svm_m1_r0.98_s7                           87.4s  acc_a 0.989 acc_b 0.913 reliance +0.076
[cpu] ok     colour_svm_m1_r0.98_s10                          50.5s  acc_a 0.989 acc_b 0.540 reliance +0.448
[cuda:0] ok     lsb_cnn_m0_r0.99_s8                              17.4s  acc_a 0.996 acc_b 0.800 reliance +0.196
[cuda:3] ok     lsb_cnn_m0_r0.99_s9                               8.9s  acc_a 0.996 acc_b 0.778 reliance +0.218
[cpu] ok     colour_svm_m1_r0.98_s12                          38.3s  acc_a 0.991 acc_b 0.676 reliance +0.315
[cuda:2] ok     lsb_cnn_m0_r0.99_s4                              30.6s  acc_a 0.998 acc_b 0.884 reliance +0.114
[cuda:1] ok     lsb_cnn_m0_r0.99_s7                              26.1s  acc_a 0.997 acc_b 0.837 reliance +0.160
[cuda:3] ok     lsb_cnn_m0_r0.99_s12                             10.4s  acc_a 0.996 acc_b 0.824 reliance +0.172
[cuda:1] ok     lsb_cnn_m0_r0.98_s16                             44.4s  acc_a 0.996 acc_b 0.925 reliance +0.071
[cpu] ok     colour_svm_m1_r0.98_s9                           80.5s  acc_a 0.983 acc_b 0.920 reliance +0.063
[cuda:0] ok     lsb_cnn_m0_r0.99_s10                             19.6s  acc_a 0.997 acc_b 0.862 reliance +0.135
[cuda:3] ok     lsb_cnn_m0_r0.99_s14                             11.7s  acc_a 0.996 acc_b 0.859 reliance +0.137
[cuda:3] ok     lsb_cnn_m0_r0.99_s17                             13.8s  acc_a 0.997 acc_b 0.867 reliance +0.130
[cuda:1] ok     lsb_cnn_m0_r0.99_s16                             18.6s  acc_a 0.995 acc_b 0.794 reliance +0.201
[cuda:2] ok     lsb_cnn_m0_r0.99_s15                             22.2s  acc_a 0.995 acc_b 0.799 reliance +0.196
[cpu] ok     colour_svm_m1_r0.98_s16                          29.8s  acc_a 0.994 acc_b 0.777 reliance +0.218
[cuda:1] ok     lsb_cnn_m0_r0.99_s18                             20.9s  acc_a 0.997 acc_b 0.756 reliance +0.240
[cpu] ok     colour_svm_m1_r0.98_s17                          29.0s  acc_a 0.991 acc_b 0.695 reliance +0.295
[cuda:3] ok     lsb_cnn_m0_r0.995_s5                             14.1s  acc_a 0.998 acc_b 0.771 reliance +0.227
[cuda:0] ok     lsb_cnn_m0_r0.99_s13                             32.7s  acc_a 0.998 acc_b 0.872 reliance +0.126
[cpu] ok     colour_svm_m1_r0.98_s15                          40.1s  acc_a 0.993 acc_b 0.739 reliance +0.254
[cpu] ok     colour_svm_m1_r0.98_s14                          40.9s  acc_a 0.995 acc_b 0.818 reliance +0.178
[cuda:1] ok     lsb_cnn_m0_r0.995_s6                             16.8s  acc_a 0.997 acc_b 0.619 reliance +0.378
[cpu] ok     colour_svm_m1_r0.98_s13                          66.5s  acc_a 0.970 acc_b 0.933 reliance +0.037
[cuda:3] ok     lsb_cnn_m0_r0.995_s9                             10.6s  acc_a 0.996 acc_b 0.665 reliance +0.331
[cpu] ok     colour_svm_m1_r0.98_s11                          90.5s  acc_a 0.992 acc_b 0.854 reliance +0.138
[cuda:2] ok     lsb_cnn_m0_r0.99_s11                             54.1s  acc_a 0.997 acc_b 0.806 reliance +0.192
[cuda:0] ok     lsb_cnn_m0_r0.995_s10                            19.2s  acc_a 0.997 acc_b 0.705 reliance +0.292
[cuda:2] ok     lsb_cnn_m0_r0.995_s7                             28.3s  acc_a 0.999 acc_b 0.747 reliance +0.252
[cuda:3] ok     lsb_cnn_m0_r0.995_s12                            13.8s  acc_a 0.997 acc_b 0.688 reliance +0.309
[cpu] ok     colour_svm_m1_r0.99_s4                           28.4s  acc_a 0.995 acc_b 0.611 reliance +0.384
[cuda:0] ok     lsb_cnn_m0_r0.99_s19                             48.7s  acc_a 0.997 acc_b 0.865 reliance +0.133
[cuda:1] ok     lsb_cnn_m0_r0.995_s8                             32.2s  acc_a 0.998 acc_b 0.754 reliance +0.244
[cuda:3] ok     lsb_cnn_m0_r0.995_s4                             50.8s  acc_a 0.998 acc_b 0.789 reliance +0.209
[cuda:1] ok     lsb_cnn_m0_r0.995_s11                            25.2s  acc_a 0.997 acc_b 0.661 reliance +0.336
[cpu] ok     colour_svm_m1_r0.98_s19                          42.4s  acc_a 0.990 acc_b 0.617 reliance +0.374
[cuda:0] ok     lsb_cnn_m0_r0.995_s17                            11.6s  acc_a 0.997 acc_b 0.698 reliance +0.299
[cuda:0] ok     lsb_cnn_m0_r0.995_s14                            21.4s  acc_a 0.998 acc_b 0.779 reliance +0.219
[cuda:2] ok     lsb_cnn_m0_r0.995_s15                            23.4s  acc_a 0.997 acc_b 0.704 reliance +0.294
[cuda:1] ok     lsb_cnn_m0_r0.998_s4                             19.2s  acc_a 0.998 acc_b 0.404 reliance +0.594
[cuda:2] ok     lsb_cnn_m0_r0.995_s13                            36.9s  acc_a 0.998 acc_b 0.766 reliance +0.232
[cuda:3] ok     lsb_cnn_m0_r0.995_s16                            27.8s  acc_a 0.997 acc_b 0.693 reliance +0.303
[cuda:1] ok     lsb_cnn_m0_r0.995_s18                            28.1s  acc_a 0.998 acc_b 0.759 reliance +0.239
[cuda:1] ok     lsb_cnn_m0_r0.998_s8                             11.0s  acc_a 0.997 acc_b 0.217 reliance +0.780
[cuda:0] ok     lsb_cnn_m0_r0.998_s5                             23.5s  acc_a 0.998 acc_b 0.503 reliance +0.495
[cpu] ok     colour_svm_m1_r0.98_s18                          85.5s  acc_a 0.986 acc_b 0.922 reliance +0.063
[cuda:0] ok     lsb_cnn_m0_r0.998_s6                             23.8s  acc_a 0.998 acc_b 0.548 reliance +0.451
[cuda:3] ok     lsb_cnn_m0_r0.995_s19                            35.0s  acc_a 0.998 acc_b 0.747 reliance +0.251
[cuda:1] ok     lsb_cnn_m0_r0.998_s12                             5.2s  acc_a 0.998 acc_b 0.208 reliance +0.790
[cuda:2] ok     lsb_cnn_m0_r0.998_s9                             16.4s  acc_a 0.998 acc_b 0.435 reliance +0.562
[cuda:3] ok     lsb_cnn_m0_r0.998_s10                            16.0s  acc_a 0.999 acc_b 0.481 reliance +0.517
[cpu] ok     colour_svm_m1_r0.99_s5                           66.1s  acc_a 0.990 acc_b 0.907 reliance +0.083
[cpu] ok     colour_svm_m1_r0.99_s6                           66.7s  acc_a 0.995 acc_b 0.768 reliance +0.227
[cuda:2] ok     lsb_cnn_m0_r0.998_s7                             29.1s  acc_a 0.999 acc_b 0.632 reliance +0.366
[cuda:1] ok     lsb_cnn_m0_r0.998_s11                            19.8s  acc_a 0.998 acc_b 0.427 reliance +0.571
[cuda:0] ok     lsb_cnn_m0_r0.998_s14                            12.8s  acc_a 0.998 acc_b 0.471 reliance +0.528
[cuda:2] ok     lsb_cnn_m0_r0.998_s17                            11.3s  acc_a 0.999 acc_b 0.471 reliance +0.527
[cpu] ok     colour_svm_m1_r0.99_s10                          43.1s  acc_a 0.992 acc_b 0.377 reliance +0.615
[cuda:3] ok     lsb_cnn_m0_r0.998_s18                            16.0s  acc_a 0.998 acc_b 0.331 reliance +0.667
[cuda:3] ok     lsb_cnn_m0_r0.998_s15                            18.7s  acc_a 0.998 acc_b 0.497 reliance +0.501
[cuda:1] ok     lsb_cnn_m0_r0.998_s16                            19.5s  acc_a 0.998 acc_b 0.393 reliance +0.605
[cuda:1] ok     lsb_cnn_m0_r1_s9                                  5.3s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:0] ok     lsb_cnn_m0_r0.998_s13                            28.8s  acc_a 0.999 acc_b 0.547 reliance +0.452
[cuda:1] ok     lsb_cnn_m0_r1_s4                                 16.0s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     lsb_cnn_m0_r1_s6                                 15.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m0_r1_s5                                 17.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.99_s7                           87.2s  acc_a 0.989 acc_b 0.911 reliance +0.078
[cuda:3] ok     lsb_cnn_m0_r1_s7                                 13.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m0_r1_s10                                 8.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_cnn_m0_r1_s8                                 15.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.99_s12                          31.4s  acc_a 0.994 acc_b 0.519 reliance +0.475
[cuda:2] ok     lsb_cnn_m0_r0.998_s19                            27.7s  acc_a 0.999 acc_b 0.347 reliance +0.652
[cuda:0] ok     lsb_cnn_m0_r1_s14                                 7.6s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m1_r0.99_s9                           78.0s  acc_a 0.985 acc_b 0.912 reliance +0.073
[cuda:1] ok     lsb_cnn_m0_r1_s12                                10.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m0_r1_s11                                14.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_cnn_m0_r1_s17                                 8.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.99_s8                           97.1s  acc_a 0.996 acc_b 0.787 reliance +0.209
[cuda:2] ok     lsb_cnn_m0_r1_s13                                16.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     lsb_cnn_m0_r1_s18                                10.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m0_r1_s16                                12.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:0] ok     lsb_cnn_m0_r1_s19                                11.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_cnn_m0_r1_s15                                20.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.99_s14                          44.1s  acc_a 0.996 acc_b 0.694 reliance +0.302
[cuda:0] ok     lsb_cnn_m1_r0.95_s5                              18.2s  acc_a 0.993 acc_b 0.928 reliance +0.065
[cuda:1] ok     lsb_cnn_m1_r0.95_s9                              13.1s  acc_a 0.995 acc_b 0.953 reliance +0.042
[cpu] ok     colour_svm_m1_r0.99_s16                          26.9s  acc_a 0.995 acc_b 0.683 reliance +0.312
[cuda:0] ok     lsb_cnn_m1_r0.95_s10                             13.9s  acc_a 0.993 acc_b 0.936 reliance +0.057
[cpu] ok     colour_svm_m1_r0.99_s13                          57.9s  acc_a 0.972 acc_b 0.932 reliance +0.039
[cuda:3] ok     lsb_cnn_m1_r0.95_s6                              21.7s  acc_a 0.994 acc_b 0.943 reliance +0.051
[cuda:3] ok     lsb_cnn_m1_r0.95_s11                             13.3s  acc_a 0.991 acc_b 0.914 reliance +0.077
[cpu] ok     colour_svm_m1_r0.99_s17                          28.9s  acc_a 0.993 acc_b 0.569 reliance +0.424
[cpu] ok     colour_svm_m1_r0.99_s11                          75.2s  acc_a 0.995 acc_b 0.792 reliance +0.202
[cuda:1] ok     lsb_cnn_m1_r0.95_s4                              35.3s  acc_a 0.996 acc_b 0.964 reliance +0.032
[cpu] ok     colour_svm_m1_r0.99_s15                          41.7s  acc_a 0.995 acc_b 0.600 reliance +0.395
[cuda:2] ok     lsb_cnn_m1_r0.95_s8                              28.4s  acc_a 0.995 acc_b 0.954 reliance +0.041
[cuda:2] ok     lsb_cnn_m1_r0.95_s7                              29.9s  acc_a 0.995 acc_b 0.963 reliance +0.032
[cuda:0] ok     lsb_cnn_m1_r0.95_s14                             15.7s  acc_a 0.996 acc_b 0.958 reliance +0.038
[cuda:1] ok     lsb_cnn_m1_r0.95_s13                             20.8s  acc_a 0.995 acc_b 0.949 reliance +0.045
[cuda:0] ok     lsb_cnn_m1_r0.95_s12                             23.8s  acc_a 0.994 acc_b 0.937 reliance +0.057
[cuda:3] ok     lsb_cnn_m1_r0.95_s15                             22.0s  acc_a 0.994 acc_b 0.937 reliance +0.057
[cuda:1] ok     lsb_cnn_m1_r0.95_s17                             15.7s  acc_a 0.992 acc_b 0.929 reliance +0.063
[cpu] ok     colour_svm_m1_r0.995_s4                          29.9s  acc_a 0.996 acc_b 0.440 reliance +0.556
[cpu] ok     colour_svm_m1_r0.99_s19                          43.3s  acc_a 0.993 acc_b 0.445 reliance +0.548
[cuda:0] ok     lsb_cnn_m1_r0.98_s4                              25.2s  acc_a 0.996 acc_b 0.917 reliance +0.078
[cuda:3] ok     lsb_cnn_m1_r0.95_s16                             41.5s  acc_a 0.996 acc_b 0.956 reliance +0.040
[cuda:1] ok     lsb_cnn_m1_r0.98_s5                              31.0s  acc_a 0.995 acc_b 0.912 reliance +0.083
[cuda:0] ok     lsb_cnn_m1_r0.98_s9                              12.8s  acc_a 0.994 acc_b 0.898 reliance +0.096
[cuda:1] ok     lsb_cnn_m1_r0.98_s8                              27.5s  acc_a 0.997 acc_b 0.890 reliance +0.106
[cuda:2] ok     lsb_cnn_m1_r0.95_s19                             43.5s  acc_a 0.995 acc_b 0.960 reliance +0.035
[cuda:2] ok     lsb_cnn_m1_r0.95_s18                             44.4s  acc_a 0.996 acc_b 0.960 reliance +0.036
[cuda:0] ok     lsb_cnn_m1_r0.98_s6                              38.4s  acc_a 0.996 acc_b 0.884 reliance +0.112
[cuda:3] ok     lsb_cnn_m1_r0.98_s7                              34.2s  acc_a 0.997 acc_b 0.920 reliance +0.077
[cpu] ok     colour_svm_m1_r0.995_s5                          61.7s  acc_a 0.990 acc_b 0.908 reliance +0.082
[cuda:3] ok     lsb_cnn_m1_r0.98_s10                             20.3s  acc_a 0.996 acc_b 0.923 reliance +0.073
[cuda:1] ok     lsb_cnn_m1_r0.98_s13                             11.4s  acc_a 0.996 acc_b 0.894 reliance +0.102
[cpu] ok     colour_svm_m1_r0.99_s18                          84.8s  acc_a 0.986 acc_b 0.920 reliance +0.066
[cuda:2] ok     lsb_cnn_m1_r0.98_s14                             12.7s  acc_a 0.997 acc_b 0.901 reliance +0.096
[cuda:3] ok     lsb_cnn_m1_r0.98_s17                             14.8s  acc_a 0.996 acc_b 0.884 reliance +0.112
[cuda:0] ok     lsb_cnn_m1_r0.98_s12                             20.2s  acc_a 0.996 acc_b 0.867 reliance +0.128
[cpu] ok     colour_svm_m1_r0.995_s6                          71.4s  acc_a 0.996 acc_b 0.693 reliance +0.303
[cuda:2] ok     lsb_cnn_m1_r0.98_s15                             20.1s  acc_a 0.995 acc_b 0.877 reliance +0.118
[cpu] ok     colour_svm_m1_r0.995_s10                         42.2s  acc_a 0.995 acc_b 0.291 reliance +0.704
[cuda:3] ok     lsb_cnn_m1_r0.98_s18                             17.4s  acc_a 0.997 acc_b 0.888 reliance +0.109
[cuda:1] ok     lsb_cnn_m1_r0.98_s11                             35.3s  acc_a 0.996 acc_b 0.906 reliance +0.090
[cuda:0] ok     lsb_cnn_m1_r0.98_s16                             28.1s  acc_a 0.997 acc_b 0.903 reliance +0.094
[cuda:1] ok     lsb_cnn_m1_r0.98_s19                             28.3s  acc_a 0.998 acc_b 0.921 reliance +0.077
[cpu] ok     colour_svm_m1_r0.995_s8                          83.8s  acc_a 0.997 acc_b 0.697 reliance +0.300
[cuda:0] ok     lsb_cnn_m1_r0.99_s6                              22.2s  acc_a 0.998 acc_b 0.854 reliance +0.144
[cpu] ok     colour_svm_m1_r0.995_s7                          86.6s  acc_a 0.990 acc_b 0.908 reliance +0.082
[cuda:1] ok     lsb_cnn_m1_r0.99_s9                              14.2s  acc_a 0.996 acc_b 0.822 reliance +0.173
[cuda:0] ok     lsb_cnn_m1_r0.99_s10                             12.2s  acc_a 0.996 acc_b 0.816 reliance +0.180
[cuda:2] ok     lsb_cnn_m1_r0.99_s7                              22.5s  acc_a 0.998 acc_b 0.857 reliance +0.141
[cpu] ok     colour_svm_m1_r0.995_s12                         32.5s  acc_a 0.996 acc_b 0.351 reliance +0.645
[cuda:2] ok     lsb_cnn_m1_r0.99_s4                              31.0s  acc_a 0.999 acc_b 0.879 reliance +0.120
[cuda:0] ok     lsb_cnn_m1_r0.99_s12                             10.6s  acc_a 0.996 acc_b 0.768 reliance +0.228
[cpu] ok     colour_svm_m1_r0.995_s9                          78.7s  acc_a 0.986 acc_b 0.911 reliance +0.075
[cuda:3] ok     lsb_cnn_m1_r0.99_s8                              28.3s  acc_a 0.996 acc_b 0.823 reliance +0.173
[cuda:3] ok     lsb_cnn_m1_r0.99_s5                              37.2s  acc_a 0.998 acc_b 0.876 reliance +0.122
[cuda:0] ok     lsb_cnn_m1_r0.99_s14                             17.1s  acc_a 0.997 acc_b 0.830 reliance +0.167
[cuda:2] ok     lsb_cnn_m1_r0.99_s15                             20.1s  acc_a 0.996 acc_b 0.821 reliance +0.175
[cuda:2] ok     lsb_cnn_m1_r0.99_s16                             20.8s  acc_a 0.997 acc_b 0.784 reliance +0.213
[cpu] ok     colour_svm_m1_r0.995_s14                         41.6s  acc_a 0.998 acc_b 0.570 reliance +0.428
[cuda:1] ok     lsb_cnn_m1_r0.99_s13                             24.4s  acc_a 0.997 acc_b 0.872 reliance +0.125
[cpu] ok     colour_svm_m1_r0.995_s16                         26.7s  acc_a 0.997 acc_b 0.549 reliance +0.448
[cuda:0] ok     lsb_cnn_m1_r0.99_s17                             19.3s  acc_a 0.998 acc_b 0.855 reliance +0.143
[cpu] ok     colour_svm_m1_r0.995_s11                         68.4s  acc_a 0.995 acc_b 0.709 reliance +0.286
[cpu] ok     colour_svm_m1_r0.995_s17                         31.8s  acc_a 0.996 acc_b 0.438 reliance +0.557
[cuda:3] ok     lsb_cnn_m1_r0.99_s18                             21.5s  acc_a 0.997 acc_b 0.808 reliance +0.189
[cpu] ok     colour_svm_m1_r0.995_s15                         37.4s  acc_a 0.996 acc_b 0.417 reliance +0.579
[cuda:1] ok     lsb_cnn_m1_r0.99_s11                             45.2s  acc_a 0.997 acc_b 0.852 reliance +0.145
[cpu] ok     colour_svm_m1_r0.995_s13                         66.6s  acc_a 0.971 acc_b 0.932 reliance +0.039
[cuda:3] ok     lsb_cnn_m1_r0.99_s19                             32.4s  acc_a 0.996 acc_b 0.796 reliance +0.200
[cuda:2] ok     lsb_cnn_m1_r0.995_s6                             22.8s  acc_a 0.998 acc_b 0.768 reliance +0.230
[cuda:0] ok     lsb_cnn_m1_r0.995_s4                             30.3s  acc_a 0.998 acc_b 0.765 reliance +0.233
[cuda:0] ok     lsb_cnn_m1_r0.995_s8                             20.9s  acc_a 0.996 acc_b 0.577 reliance +0.420
[cuda:3] ok     lsb_cnn_m1_r0.995_s9                             17.3s  acc_a 0.998 acc_b 0.677 reliance +0.321
[cuda:1] ok     lsb_cnn_m1_r0.995_s7                             29.2s  acc_a 0.998 acc_b 0.802 reliance +0.196
[cpu] ok     colour_svm_m1_r0.998_s4                          28.9s  acc_a 0.998 acc_b 0.279 reliance +0.719
[cuda:2] ok     lsb_cnn_m1_r0.995_s5                             36.3s  acc_a 0.999 acc_b 0.786 reliance +0.213
[cuda:2] ok     lsb_cnn_m1_r0.995_s12                            13.8s  acc_a 0.998 acc_b 0.730 reliance +0.268
[cuda:0] ok     lsb_cnn_m1_r0.995_s13                            14.9s  acc_a 0.996 acc_b 0.516 reliance +0.480
[cuda:0] ok     lsb_cnn_m1_r0.995_s14                            15.0s  acc_a 0.997 acc_b 0.716 reliance +0.281
[cuda:1] ok     lsb_cnn_m1_r0.995_s10                            24.0s  acc_a 0.997 acc_b 0.709 reliance +0.288
[cpu] ok     colour_svm_m1_r0.995_s19                         40.7s  acc_a 0.996 acc_b 0.320 reliance +0.675
[cuda:2] ok     lsb_cnn_m1_r0.995_s18                            18.7s  acc_a 0.997 acc_b 0.745 reliance +0.252
[cuda:2] ok     lsb_cnn_m1_r0.995_s17                            21.4s  acc_a 0.997 acc_b 0.715 reliance +0.282
[cuda:3] ok     lsb_cnn_m1_r0.995_s11                            36.8s  acc_a 0.997 acc_b 0.743 reliance +0.254
[cuda:1] ok     lsb_cnn_m1_r0.995_s16                            28.6s  acc_a 0.998 acc_b 0.788 reliance +0.210
[cuda:0] ok     lsb_cnn_m1_r0.995_s19                            20.1s  acc_a 0.996 acc_b 0.564 reliance +0.432
[cuda:3] ok     lsb_cnn_m1_r0.995_s15                            35.4s  acc_a 0.997 acc_b 0.765 reliance +0.232
[cuda:1] ok     lsb_cnn_m1_r0.998_s5                             22.5s  acc_a 0.998 acc_b 0.403 reliance +0.595
[cuda:0] ok     lsb_cnn_m1_r0.998_s4                             24.1s  acc_a 0.998 acc_b 0.470 reliance +0.528
[cpu] ok     colour_svm_m1_r0.998_s5                          56.8s  acc_a 0.991 acc_b 0.906 reliance +0.085
[cuda:3] ok     lsb_cnn_m1_r0.998_s8                              7.5s  acc_a 0.997 acc_b 0.211 reliance +0.786
[cuda:1] ok     lsb_cnn_m1_r0.998_s9                              7.7s  acc_a 0.997 acc_b 0.256 reliance +0.742
[cuda:2] ok     lsb_cnn_m1_r0.998_s7                             12.1s  acc_a 0.997 acc_b 0.308 reliance +0.690
[cpu] ok     colour_svm_m1_r0.995_s18                         83.5s  acc_a 0.987 acc_b 0.915 reliance +0.072
[cuda:0] ok     lsb_cnn_m1_r0.998_s10                            10.9s  acc_a 0.999 acc_b 0.560 reliance +0.439
[cuda:1] ok     lsb_cnn_m1_r0.998_s12                            12.0s  acc_a 0.998 acc_b 0.368 reliance +0.630
[cpu] ok     colour_svm_m1_r0.998_s6                          66.6s  acc_a 0.997 acc_b 0.569 reliance +0.428
[cuda:2] ok     lsb_cnn_m1_r0.998_s6                             22.9s  acc_a 0.998 acc_b 0.431 reliance +0.567
[cuda:1] ok     lsb_cnn_m1_r0.998_s15                            12.5s  acc_a 0.998 acc_b 0.210 reliance +0.788
[cuda:2] ok     lsb_cnn_m1_r0.998_s16                            13.7s  acc_a 0.998 acc_b 0.345 reliance +0.653
[cuda:0] ok     lsb_cnn_m1_r0.998_s13                            18.3s  acc_a 0.998 acc_b 0.376 reliance +0.622
[cuda:0] ok     lsb_cnn_m1_r0.998_s17                            12.4s  acc_a 0.998 acc_b 0.546 reliance +0.452
[cuda:3] ok     lsb_cnn_m1_r0.998_s14                            17.6s  acc_a 0.999 acc_b 0.555 reliance +0.444
[cpu] ok     colour_svm_m1_r0.998_s10                         46.1s  acc_a 0.998 acc_b 0.250 reliance +0.748
[cuda:1] ok     lsb_cnn_m1_r0.998_s18                            12.2s  acc_a 0.997 acc_b 0.332 reliance +0.665
[cuda:3] ok     lsb_cnn_m1_r0.998_s11                            25.2s  acc_a 0.998 acc_b 0.451 reliance +0.547
[cpu] ok     colour_svm_m1_r0.998_s7                          80.8s  acc_a 0.991 acc_b 0.904 reliance +0.086
[cpu] ok     colour_svm_m1_r0.998_s8                          70.4s  acc_a 0.997 acc_b 0.567 reliance +0.430
[cuda:1] ok     lsb_cnn_m1_r1_s4                                 14.3s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:1] ok     lsb_cnn_m1_r1_s9                                  6.4s  acc_a 0.999 acc_b 0.201 reliance +0.798
[cuda:2] ok     lsb_cnn_m1_r0.998_s19                            19.0s  acc_a 0.998 acc_b 0.253 reliance +0.745
[cuda:3] ok     lsb_cnn_m1_r1_s10                                 7.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m1_r1_s7                                 14.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:3] ok     lsb_cnn_m1_r1_s8                                 13.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m1_r1_s5                                 16.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     lsb_cnn_m1_r1_s6                                 19.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.998_s12                         32.3s  acc_a 0.998 acc_b 0.224 reliance +0.774
[cpu] ok     colour_svm_m1_r0.998_s9                          73.2s  acc_a 0.986 acc_b 0.909 reliance +0.077
[cuda:1] ok     lsb_cnn_m1_r1_s12                                 9.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m1_r1_s17                                 8.7s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     lsb_cnn_m1_r1_s15                                10.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_cnn_m1_r1_s16                                11.6s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_cnn_m1_r1_s14                                12.8s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:2] ok     lsb_cnn_m1_r1_s13                                14.8s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:1] ok     lsb_cnn_m1_r1_s11                                19.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     lsb_cnn_m1_r1_s18                                12.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m1_r1_s19                                14.5s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m1_r0.998_s16                         27.4s  acc_a 0.998 acc_b 0.413 reliance +0.585
[cuda:1] ok     lsb_cnn_m2_r0.95_s9                              11.6s  acc_a 0.994 acc_b 0.950 reliance +0.044
[cuda:0] ok     lsb_cnn_m2_r0.95_s10                             13.1s  acc_a 0.993 acc_b 0.951 reliance +0.042
[cpu] ok     colour_svm_m1_r0.998_s15                         36.9s  acc_a 0.998 acc_b 0.251 reliance +0.747
[cpu] ok     colour_svm_m1_r0.998_s14                         41.8s  acc_a 0.999 acc_b 0.370 reliance +0.628
[cuda:3] ok     lsb_cnn_m2_r0.95_s7                              21.1s  acc_a 0.994 acc_b 0.954 reliance +0.040
[cpu] ok     colour_svm_m1_r0.998_s11                         65.0s  acc_a 0.996 acc_b 0.627 reliance +0.368
[cpu] ok     colour_svm_m1_r0.998_s17                         29.3s  acc_a 0.998 acc_b 0.321 reliance +0.677
[cuda:1] ok     lsb_cnn_m2_r0.95_s12                             10.2s  acc_a 0.994 acc_b 0.933 reliance +0.060
[cuda:3] ok     lsb_cnn_m2_r0.95_s6                              26.9s  acc_a 0.995 acc_b 0.938 reliance +0.057
[cuda:1] ok     lsb_cnn_m2_r0.95_s11                             17.1s  acc_a 0.991 acc_b 0.907 reliance +0.084
[cuda:0] ok     lsb_cnn_m2_r0.95_s5                              33.0s  acc_a 0.995 acc_b 0.942 reliance +0.053
[cpu] ok     colour_svm_m1_r0.998_s13                         67.4s  acc_a 0.971 acc_b 0.931 reliance +0.041
[cuda:2] ok     lsb_cnn_m2_r0.95_s8                              32.9s  acc_a 0.992 acc_b 0.938 reliance +0.054
[cuda:2] ok     lsb_cnn_m2_r0.95_s4                              38.0s  acc_a 0.997 acc_b 0.958 reliance +0.038
[cuda:3] ok     lsb_cnn_m2_r0.95_s14                             15.2s  acc_a 0.994 acc_b 0.947 reliance +0.047
[cuda:1] ok     lsb_cnn_m2_r0.95_s17                             13.8s  acc_a 0.993 acc_b 0.942 reliance +0.050
[cuda:0] ok     lsb_cnn_m2_r0.95_s13                             22.4s  acc_a 0.994 acc_b 0.933 reliance +0.061
[cpu] ok     colour_svm_m1_r1_s4                              26.4s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:2] ok     lsb_cnn_m2_r0.98_s4                              14.2s  acc_a 0.996 acc_b 0.890 reliance +0.106
[cpu] ok     colour_svm_m1_r0.998_s19                         40.2s  acc_a 0.998 acc_b 0.253 reliance +0.745
[cuda:1] ok     lsb_cnn_m2_r0.95_s15                             27.0s  acc_a 0.994 acc_b 0.952 reliance +0.042
[cuda:3] ok     lsb_cnn_m2_r0.95_s16                             26.2s  acc_a 0.996 acc_b 0.964 reliance +0.032
[cuda:3] ok     lsb_cnn_m2_r0.98_s5                              19.5s  acc_a 0.995 acc_b 0.879 reliance +0.116
[cuda:2] ok     lsb_cnn_m2_r0.95_s19                             21.7s  acc_a 0.994 acc_b 0.933 reliance +0.060
[cuda:3] ok     lsb_cnn_m2_r0.98_s10                             11.3s  acc_a 0.997 acc_b 0.905 reliance +0.092
[cuda:1] ok     lsb_cnn_m2_r0.98_s6                              25.9s  acc_a 0.997 acc_b 0.903 reliance +0.094
[cuda:1] ok     lsb_cnn_m2_r0.98_s9                              15.4s  acc_a 0.995 acc_b 0.887 reliance +0.108
[cuda:2] ok     lsb_cnn_m2_r0.98_s12                             13.4s  acc_a 0.995 acc_b 0.893 reliance +0.102
[cuda:0] ok     lsb_cnn_m2_r0.98_s7                              29.5s  acc_a 0.996 acc_b 0.923 reliance +0.073
[cuda:0] ok     lsb_cnn_m2_r0.95_s18                             39.7s  acc_a 0.996 acc_b 0.962 reliance +0.034
[cuda:2] ok     lsb_cnn_m2_r0.98_s8                              22.7s  acc_a 0.996 acc_b 0.875 reliance +0.121
[cpu] ok     colour_svm_m1_r0.998_s18                         82.7s  acc_a 0.988 acc_b 0.917 reliance +0.071
[cuda:1] ok     lsb_cnn_m2_r0.98_s14                             12.2s  acc_a 0.994 acc_b 0.816 reliance +0.178
[cuda:3] ok     lsb_cnn_m2_r0.98_s13                             16.6s  acc_a 0.995 acc_b 0.869 reliance +0.126
[cuda:3] ok     lsb_cnn_m2_r0.98_s11                             25.5s  acc_a 0.995 acc_b 0.876 reliance +0.118
[cpu] ok     colour_svm_m1_r1_s5                              60.6s  acc_a 0.991 acc_b 0.900 reliance +0.090
[cuda:0] ok     lsb_cnn_m2_r0.98_s17                             12.0s  acc_a 0.995 acc_b 0.891 reliance +0.104
[cpu] ok     colour_svm_m1_r1_s6                              62.1s  acc_a 0.999 acc_b 0.406 reliance +0.593
[cpu] ok     colour_svm_m1_r1_s10                             38.0s  acc_a 1.000 acc_b 0.231 reliance +0.769
[cuda:1] ok     lsb_cnn_m2_r0.98_s15                             21.8s  acc_a 0.995 acc_b 0.885 reliance +0.110
[cuda:1] ok     lsb_cnn_m2_r0.99_s4                              15.9s  acc_a 0.995 acc_b 0.685 reliance +0.309
[cuda:2] ok     lsb_cnn_m2_r0.98_s16                             27.5s  acc_a 0.995 acc_b 0.899 reliance +0.096
[cuda:1] ok     lsb_cnn_m2_r0.99_s9                               9.1s  acc_a 0.996 acc_b 0.779 reliance +0.217
[cpu] ok     colour_svm_m1_r1_s7                              82.6s  acc_a 0.991 acc_b 0.904 reliance +0.087
[cuda:1] ok     lsb_cnn_m2_r0.99_s8                              16.0s  acc_a 0.997 acc_b 0.765 reliance +0.231
[cuda:3] ok     lsb_cnn_m2_r0.99_s6                              27.7s  acc_a 0.997 acc_b 0.827 reliance +0.170
[cpu] ok     colour_svm_m1_r1_s8                              77.0s  acc_a 0.998 acc_b 0.389 reliance +0.610
[cuda:3] ok     lsb_cnn_m2_r0.99_s5                              32.1s  acc_a 0.997 acc_b 0.830 reliance +0.167
[cuda:2] ok     lsb_cnn_m2_r0.98_s19                             41.7s  acc_a 0.997 acc_b 0.902 reliance +0.095
[cpu] ok     colour_svm_m1_r1_s9                              68.2s  acc_a 0.986 acc_b 0.901 reliance +0.086
[cpu] ok     colour_svm_m1_r1_s12                             32.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m2_r0.98_s18                             45.1s  acc_a 0.997 acc_b 0.936 reliance +0.061
[cuda:1] ok     lsb_cnn_m2_r0.99_s12                             10.9s  acc_a 0.995 acc_b 0.815 reliance +0.179
[cuda:2] ok     lsb_cnn_m2_r0.99_s10                             22.5s  acc_a 0.998 acc_b 0.894 reliance +0.104
[cuda:0] ok     lsb_cnn_m2_r0.99_s7                              42.5s  acc_a 0.998 acc_b 0.895 reliance +0.103
[cuda:3] ok     lsb_cnn_m2_r0.99_s13                             17.7s  acc_a 0.998 acc_b 0.855 reliance +0.143
[cuda:3] ok     lsb_cnn_m2_r0.99_s14                             13.7s  acc_a 0.998 acc_b 0.821 reliance +0.178
[cuda:1] ok     lsb_cnn_m2_r0.99_s17                             10.5s  acc_a 0.998 acc_b 0.850 reliance +0.148
[cpu] ok     colour_svm_m1_r1_s14                             41.7s  acc_a 1.000 acc_b 0.207 reliance +0.792
[cuda:1] ok     lsb_cnn_m2_r0.99_s11                             34.0s  acc_a 0.998 acc_b 0.843 reliance +0.154
[cpu] ok     colour_svm_m1_r1_s16                             26.7s  acc_a 1.000 acc_b 0.258 reliance +0.741
[cuda:1] ok     lsb_cnn_m2_r0.995_s6                             11.5s  acc_a 0.997 acc_b 0.648 reliance +0.349
[cpu] ok     colour_svm_m1_r1_s17                             27.6s  acc_a 1.000 acc_b 0.241 reliance +0.758
[cuda:2] ok     lsb_cnn_m2_r0.99_s15                             28.0s  acc_a 0.996 acc_b 0.824 reliance +0.172
[cpu] ok     colour_svm_m1_r1_s15                             37.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m1_r1_s13                             58.9s  acc_a 0.972 acc_b 0.933 reliance +0.038
[cuda:2] ok     lsb_cnn_m2_r0.99_s18                             25.0s  acc_a 0.997 acc_b 0.859 reliance +0.138
[cuda:3] ok     lsb_cnn_m2_r0.995_s5                             21.5s  acc_a 0.997 acc_b 0.691 reliance +0.306
[cpu] ok     colour_svm_m1_r1_s11                             74.4s  acc_a 0.997 acc_b 0.471 reliance +0.526
[cuda:0] ok     lsb_cnn_m2_r0.99_s16                             37.5s  acc_a 0.997 acc_b 0.843 reliance +0.155
[cuda:2] ok     lsb_cnn_m2_r0.995_s9                             12.1s  acc_a 0.997 acc_b 0.675 reliance +0.322
[cuda:0] ok     lsb_cnn_m2_r0.99_s19                             30.8s  acc_a 0.996 acc_b 0.801 reliance +0.196
[cuda:1] ok     lsb_cnn_m2_r0.995_s8                             21.8s  acc_a 0.996 acc_b 0.601 reliance +0.395
[cuda:1] ok     lsb_cnn_m2_r0.995_s7                             23.4s  acc_a 0.998 acc_b 0.718 reliance +0.279
[cuda:2] ok     lsb_cnn_m2_r0.995_s10                            17.2s  acc_a 0.998 acc_b 0.783 reliance +0.215
[cuda:0] ok     lsb_cnn_m2_r0.995_s12                            10.1s  acc_a 0.997 acc_b 0.686 reliance +0.311
[cuda:3] ok     lsb_cnn_m2_r0.995_s4                             40.6s  acc_a 0.998 acc_b 0.799 reliance +0.199
[cuda:0] ok     lsb_cnn_m2_r0.995_s14                            11.9s  acc_a 0.997 acc_b 0.676 reliance +0.320
[cuda:3] ok     lsb_cnn_m2_r0.995_s11                            20.3s  acc_a 0.997 acc_b 0.774 reliance +0.223
[cpu] ok     colour_svm_m2_r0.95_s4                           31.4s  acc_a 0.990 acc_b 0.853 reliance +0.137
[cuda:2] ok     lsb_cnn_m2_r0.995_s17                             7.6s  acc_a 0.996 acc_b 0.500 reliance +0.496
[cuda:2] ok     lsb_cnn_m2_r0.995_s13                            16.0s  acc_a 0.997 acc_b 0.717 reliance +0.280
[cpu] ok     colour_svm_m1_r1_s19                             47.6s  acc_a 1.000 acc_b 0.226 reliance +0.774
[cuda:1] ok     lsb_cnn_m2_r0.995_s15                            19.4s  acc_a 0.997 acc_b 0.653 reliance +0.344
[cuda:3] ok     lsb_cnn_m2_r0.998_s5                             17.4s  acc_a 0.997 acc_b 0.461 reliance +0.536
[cuda:0] ok     lsb_cnn_m2_r0.995_s18                            27.4s  acc_a 0.998 acc_b 0.724 reliance +0.274
[cuda:1] ok     lsb_cnn_m2_r0.998_s8                             12.3s  acc_a 0.998 acc_b 0.299 reliance +0.699
[cuda:2] ok     lsb_cnn_m2_r0.998_s6                             22.5s  acc_a 0.999 acc_b 0.432 reliance +0.566
[cuda:1] ok     lsb_cnn_m2_r0.995_s16                            31.7s  acc_a 0.997 acc_b 0.766 reliance +0.231
[cpu] ok     colour_svm_m1_r1_s18                             79.2s  acc_a 0.988 acc_b 0.915 reliance +0.072
[cuda:0] ok     lsb_cnn_m2_r0.998_s4                             25.6s  acc_a 0.998 acc_b 0.531 reliance +0.467
[cuda:0] ok     lsb_cnn_m2_r0.998_s10                             7.5s  acc_a 0.998 acc_b 0.342 reliance +0.655
[cpu] ok     colour_svm_m2_r0.95_s5                           60.7s  acc_a 0.985 acc_b 0.919 reliance +0.067
[cuda:3] ok     lsb_cnn_m2_r0.995_s19                            35.4s  acc_a 0.998 acc_b 0.764 reliance +0.234
[cuda:2] ok     lsb_cnn_m2_r0.998_s7                             33.2s  acc_a 0.999 acc_b 0.580 reliance +0.418
[cuda:0] ok     lsb_cnn_m2_r0.998_s14                             9.6s  acc_a 0.998 acc_b 0.343 reliance +0.655
[cuda:3] ok     lsb_cnn_m2_r0.998_s9                             21.1s  acc_a 0.998 acc_b 0.599 reliance +0.399
[cuda:2] ok     lsb_cnn_m2_r0.998_s12                            15.6s  acc_a 0.998 acc_b 0.506 reliance +0.492
[cuda:2] ok     lsb_cnn_m2_r0.998_s17                             9.0s  acc_a 0.998 acc_b 0.418 reliance +0.581
[cpu] ok     colour_svm_m2_r0.95_s6                           72.5s  acc_a 0.990 acc_b 0.890 reliance +0.100
[cuda:1] ok     lsb_cnn_m2_r0.998_s11                            24.9s  acc_a 0.998 acc_b 0.579 reliance +0.419
[cuda:1] ok     lsb_cnn_m2_r0.998_s13                            26.0s  acc_a 0.999 acc_b 0.538 reliance +0.461
[cuda:3] ok     lsb_cnn_m2_r0.998_s16                            17.0s  acc_a 0.998 acc_b 0.353 reliance +0.645
[cuda:0] ok     lsb_cnn_m2_r0.998_s15                            23.5s  acc_a 0.999 acc_b 0.490 reliance +0.508
[cuda:2] ok     lsb_cnn_m2_r1_s4                                 14.5s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     lsb_cnn_m2_r1_s5                                 12.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m2_r0.95_s7                           81.6s  acc_a 0.985 acc_b 0.919 reliance +0.066
[cuda:1] ok     lsb_cnn_m2_r1_s6                                  9.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m2_r0.95_s10                          49.1s  acc_a 0.983 acc_b 0.759 reliance +0.224
[cuda:3] ok     lsb_cnn_m2_r1_s8                                 10.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     lsb_cnn_m2_r1_s9                                  8.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m2_r0.998_s18                            28.4s  acc_a 0.999 acc_b 0.487 reliance +0.512
[cuda:2] ok     lsb_cnn_m2_r1_s10                                 9.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m2_r0.95_s12                          30.6s  acc_a 0.988 acc_b 0.818 reliance +0.169
[cpu] ok     colour_svm_m2_r0.95_s8                           81.8s  acc_a 0.990 acc_b 0.914 reliance +0.076
[cuda:3] ok     lsb_cnn_m2_r0.998_s19                            27.4s  acc_a 0.999 acc_b 0.336 reliance +0.663
[cuda:1] ok     lsb_cnn_m2_r1_s12                                 9.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m2_r1_s11                                11.7s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:1] ok     lsb_cnn_m2_r1_s7                                 18.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m2_r1_s14                                 7.7s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m2_r0.95_s9                           73.0s  acc_a 0.981 acc_b 0.927 reliance +0.053
[cuda:3] ok     lsb_cnn_m2_r1_s17                                 8.1s  acc_a 0.999 acc_b 0.207 reliance +0.792
[cuda:3] ok     lsb_cnn_m2_r1_s13                                13.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m2_r1_s18                                12.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m2_r1_s16                                17.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m2_r1_s19                                14.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m2_r1_s15                                20.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m2_r0.95_s16                          27.3s  acc_a 0.990 acc_b 0.868 reliance +0.122
[cuda:2] ok     lsb_cnn_m3_r0.95_s9                              14.8s  acc_a 0.994 acc_b 0.953 reliance +0.040
[cpu] ok     colour_svm_m2_r0.95_s17                          31.8s  acc_a 0.987 acc_b 0.834 reliance +0.153
[cpu] ok     colour_svm_m2_r0.95_s11                          72.7s  acc_a 0.990 acc_b 0.914 reliance +0.076
[cuda:2] ok     lsb_cnn_m3_r0.95_s10                             15.9s  acc_a 0.995 acc_b 0.961 reliance +0.034
[cpu] ok     colour_svm_m2_r0.95_s14                          41.6s  acc_a 0.991 acc_b 0.901 reliance +0.090
[cuda:3] ok     lsb_cnn_m3_r0.95_s7                              23.6s  acc_a 0.995 acc_b 0.961 reliance +0.034
[cuda:3] ok     lsb_cnn_m3_r0.95_s6                              24.5s  acc_a 0.996 acc_b 0.947 reliance +0.049
[cuda:1] ok     lsb_cnn_m3_r0.95_s8                              19.6s  acc_a 0.992 acc_b 0.926 reliance +0.066
[cuda:1] ok     lsb_cnn_m3_r0.95_s4                              31.6s  acc_a 0.996 acc_b 0.958 reliance +0.037
[cpu] ok     colour_svm_m2_r0.95_s15                          44.5s  acc_a 0.990 acc_b 0.865 reliance +0.125
[cpu] ok     colour_svm_m2_r0.95_s13                          63.0s  acc_a 0.970 acc_b 0.936 reliance +0.034
[cuda:2] ok     lsb_cnn_m3_r0.95_s12                             16.5s  acc_a 0.996 acc_b 0.960 reliance +0.036
[cuda:3] ok     lsb_cnn_m3_r0.95_s14                             15.1s  acc_a 0.994 acc_b 0.955 reliance +0.039
[cuda:0] ok     lsb_cnn_m3_r0.95_s11                             33.5s  acc_a 0.994 acc_b 0.945 reliance +0.049
[cuda:1] ok     lsb_cnn_m3_r0.95_s17                             17.3s  acc_a 0.993 acc_b 0.944 reliance +0.049
[cuda:0] ok     lsb_cnn_m3_r0.95_s5                              53.4s  acc_a 0.996 acc_b 0.957 reliance +0.039
[cuda:1] ok     lsb_cnn_m3_r0.95_s16                             27.5s  acc_a 0.995 acc_b 0.959 reliance +0.036
[cuda:2] ok     lsb_cnn_m3_r0.95_s13                             30.4s  acc_a 0.996 acc_b 0.961 reliance +0.035
[cuda:3] ok     lsb_cnn_m3_r0.95_s15                             29.7s  acc_a 0.993 acc_b 0.942 reliance +0.050
[cuda:3] ok     lsb_cnn_m3_r0.95_s19                             15.3s  acc_a 0.994 acc_b 0.928 reliance +0.066
[cpu] ok     colour_svm_m2_r0.98_s4                           32.4s  acc_a 0.992 acc_b 0.732 reliance +0.260
[cuda:2] ok     lsb_cnn_m3_r0.95_s18                             20.0s  acc_a 0.993 acc_b 0.951 reliance +0.042
[cpu] ok     colour_svm_m2_r0.95_s19                          40.8s  acc_a 0.986 acc_b 0.801 reliance +0.186
[cuda:0] ok     lsb_cnn_m3_r0.98_s4                              16.5s  acc_a 0.995 acc_b 0.898 reliance +0.097
[cuda:0] ok     lsb_cnn_m3_r0.98_s6                              17.5s  acc_a 0.995 acc_b 0.882 reliance +0.113
[cuda:0] ok     lsb_cnn_m3_r0.98_s12                              9.2s  acc_a 0.994 acc_b 0.858 reliance +0.136
[cuda:3] ok     lsb_cnn_m3_r0.98_s9                              15.1s  acc_a 0.996 acc_b 0.917 reliance +0.079
[cuda:1] ok     lsb_cnn_m3_r0.98_s7                              21.0s  acc_a 0.998 acc_b 0.916 reliance +0.082
[cpu] ok     colour_svm_m2_r0.95_s18                          74.6s  acc_a 0.982 acc_b 0.926 reliance +0.056
[cuda:1] ok     lsb_cnn_m3_r0.98_s5                              32.3s  acc_a 0.996 acc_b 0.907 reliance +0.089
[cuda:2] ok     lsb_cnn_m3_r0.98_s8                              23.8s  acc_a 0.995 acc_b 0.850 reliance +0.144
[cuda:3] ok     lsb_cnn_m3_r0.98_s10                             25.5s  acc_a 0.998 acc_b 0.947 reliance +0.051
[cpu] ok     colour_svm_m2_r0.98_s5                           61.6s  acc_a 0.988 acc_b 0.907 reliance +0.082
[cpu] ok     colour_svm_m2_r0.98_s6                           62.7s  acc_a 0.994 acc_b 0.828 reliance +0.166
[cuda:0] ok     lsb_cnn_m3_r0.98_s14                             17.8s  acc_a 0.996 acc_b 0.896 reliance +0.100
[cuda:3] ok     lsb_cnn_m3_r0.98_s15                             19.1s  acc_a 0.994 acc_b 0.885 reliance +0.110
[cuda:2] ok     lsb_cnn_m3_r0.98_s11                             31.4s  acc_a 0.997 acc_b 0.934 reliance +0.063
[cuda:0] ok     lsb_cnn_m3_r0.98_s13                             25.2s  acc_a 0.996 acc_b 0.884 reliance +0.112
[cuda:1] ok     lsb_cnn_m3_r0.98_s17                             15.4s  acc_a 0.995 acc_b 0.887 reliance +0.108
[cuda:1] ok     lsb_cnn_m3_r0.98_s16                             24.0s  acc_a 0.996 acc_b 0.915 reliance +0.081
[cpu] ok     colour_svm_m2_r0.98_s10                          41.7s  acc_a 0.989 acc_b 0.538 reliance +0.451
[cuda:2] ok     lsb_cnn_m3_r0.98_s18                             23.5s  acc_a 0.996 acc_b 0.901 reliance +0.095
[cuda:1] ok     lsb_cnn_m3_r0.99_s9                               7.2s  acc_a 0.996 acc_b 0.812 reliance +0.184
[cuda:1] ok     lsb_cnn_m3_r0.99_s8                              16.8s  acc_a 0.996 acc_b 0.787 reliance +0.209
[cuda:0] ok     lsb_cnn_m3_r0.99_s4                              23.6s  acc_a 0.995 acc_b 0.834 reliance +0.161
[cpu] ok     colour_svm_m2_r0.98_s7                           82.5s  acc_a 0.988 acc_b 0.905 reliance +0.083
[cuda:2] ok     lsb_cnn_m3_r0.99_s10                             10.7s  acc_a 0.998 acc_b 0.854 reliance +0.144
[cpu] ok     colour_svm_m2_r0.98_s8                           77.0s  acc_a 0.994 acc_b 0.849 reliance +0.145
[cuda:3] ok     lsb_cnn_m3_r0.99_s5                              24.8s  acc_a 0.997 acc_b 0.817 reliance +0.180
[cuda:3] ok     lsb_cnn_m3_r0.98_s19                             34.2s  acc_a 0.998 acc_b 0.935 reliance +0.063
[cpu] ok     colour_svm_m2_r0.98_s12                          32.9s  acc_a 0.991 acc_b 0.678 reliance +0.312
[cuda:0] ok     lsb_cnn_m3_r0.99_s7                              27.8s  acc_a 0.997 acc_b 0.830 reliance +0.167
[cuda:2] ok     lsb_cnn_m3_r0.99_s6                              29.8s  acc_a 0.997 acc_b 0.879 reliance +0.118
[cuda:1] ok     lsb_cnn_m3_r0.99_s12                             11.3s  acc_a 0.996 acc_b 0.876 reliance +0.120
[cuda:0] ok     lsb_cnn_m3_r0.99_s13                             13.2s  acc_a 0.997 acc_b 0.855 reliance +0.141
[cuda:3] ok     lsb_cnn_m3_r0.99_s16                             14.6s  acc_a 0.995 acc_b 0.779 reliance +0.216
[cuda:2] ok     lsb_cnn_m3_r0.99_s14                             17.2s  acc_a 0.997 acc_b 0.850 reliance +0.147
[cuda:0] ok     lsb_cnn_m3_r0.99_s17                             10.5s  acc_a 0.996 acc_b 0.809 reliance +0.188
[cpu] ok     colour_svm_m2_r0.98_s9                           77.0s  acc_a 0.984 acc_b 0.916 reliance +0.068
[cuda:3] ok     lsb_cnn_m3_r0.99_s15                             23.9s  acc_a 0.997 acc_b 0.848 reliance +0.149
[cuda:2] ok     lsb_cnn_m3_r0.99_s18                             18.2s  acc_a 0.997 acc_b 0.791 reliance +0.206
[cpu] ok     colour_svm_m2_r0.98_s14                          39.6s  acc_a 0.994 acc_b 0.811 reliance +0.183
[cpu] ok     colour_svm_m2_r0.98_s16                          27.9s  acc_a 0.994 acc_b 0.778 reliance +0.216
[cuda:1] ok     lsb_cnn_m3_r0.99_s19                             22.6s  acc_a 0.997 acc_b 0.797 reliance +0.200
[cuda:1] ok     lsb_cnn_m3_r0.99_s11                             39.5s  acc_a 0.996 acc_b 0.807 reliance +0.189
[cpu] ok     colour_svm_m2_r0.98_s11                          69.8s  acc_a 0.992 acc_b 0.855 reliance +0.137
[cpu] ok     colour_svm_m2_r0.98_s13                          59.0s  acc_a 0.972 acc_b 0.930 reliance +0.042
[cpu] ok     colour_svm_m2_r0.98_s17                          29.4s  acc_a 0.991 acc_b 0.693 reliance +0.298
[cuda:2] ok     lsb_cnn_m3_r0.995_s6                             20.4s  acc_a 0.998 acc_b 0.685 reliance +0.313
[cuda:0] ok     lsb_cnn_m3_r0.995_s4                             28.9s  acc_a 0.998 acc_b 0.793 reliance +0.204
[cpu] ok     colour_svm_m2_r0.98_s15                          43.4s  acc_a 0.993 acc_b 0.743 reliance +0.250
[cuda:3] ok     lsb_cnn_m3_r0.995_s5                             25.8s  acc_a 0.998 acc_b 0.693 reliance +0.305
[cuda:2] ok     lsb_cnn_m3_r0.995_s12                            10.0s  acc_a 0.998 acc_b 0.636 reliance +0.362
[cuda:3] ok     lsb_cnn_m3_r0.995_s8                             22.5s  acc_a 0.997 acc_b 0.676 reliance +0.321
[cuda:2] ok     lsb_cnn_m3_r0.995_s9                             23.5s  acc_a 0.998 acc_b 0.791 reliance +0.206
[cuda:0] ok     lsb_cnn_m3_r0.995_s7                             32.0s  acc_a 0.998 acc_b 0.686 reliance +0.312
[cuda:1] ok     lsb_cnn_m3_r0.995_s10                            22.6s  acc_a 0.997 acc_b 0.768 reliance +0.230
[cuda:3] ok     lsb_cnn_m3_r0.995_s14                            13.8s  acc_a 0.997 acc_b 0.721 reliance +0.276
[cpu] ok     colour_svm_m2_r0.99_s4                           31.2s  acc_a 0.994 acc_b 0.603 reliance +0.391
[cuda:0] ok     lsb_cnn_m3_r0.995_s13                            21.6s  acc_a 0.997 acc_b 0.686 reliance +0.311
[cuda:2] ok     lsb_cnn_m3_r0.995_s15                            17.0s  acc_a 0.997 acc_b 0.578 reliance +0.418
[cuda:1] ok     lsb_cnn_m3_r0.995_s11                            33.8s  acc_a 0.998 acc_b 0.780 reliance +0.218
[cuda:0] ok     lsb_cnn_m3_r0.995_s18                            19.3s  acc_a 0.997 acc_b 0.703 reliance +0.294
[cpu] ok     colour_svm_m2_r0.98_s19                          41.4s  acc_a 0.990 acc_b 0.625 reliance +0.364
[cuda:2] ok     lsb_cnn_m3_r0.995_s17                            20.4s  acc_a 0.998 acc_b 0.738 reliance +0.260
[cuda:1] ok     lsb_cnn_m3_r0.995_s19                            21.5s  acc_a 0.997 acc_b 0.546 reliance +0.450
[cuda:3] ok     lsb_cnn_m3_r0.995_s16                            26.8s  acc_a 0.998 acc_b 0.701 reliance +0.297
[cuda:2] ok     lsb_cnn_m3_r0.998_s9                              7.4s  acc_a 0.998 acc_b 0.316 reliance +0.682
[cuda:2] ok     lsb_cnn_m3_r0.998_s6                             14.2s  acc_a 0.997 acc_b 0.237 reliance +0.761
[cuda:1] ok     lsb_cnn_m3_r0.998_s7                             14.6s  acc_a 0.998 acc_b 0.307 reliance +0.691
[cuda:1] ok     lsb_cnn_m3_r0.998_s10                            10.4s  acc_a 0.997 acc_b 0.325 reliance +0.672
[cpu] ok     colour_svm_m2_r0.99_s5                           55.6s  acc_a 0.989 acc_b 0.900 reliance +0.089
[cuda:0] ok     lsb_cnn_m3_r0.998_s8                             20.8s  acc_a 0.998 acc_b 0.400 reliance +0.598
[cuda:0] ok     lsb_cnn_m3_r0.998_s5                             29.3s  acc_a 0.999 acc_b 0.568 reliance +0.430
[cuda:2] ok     lsb_cnn_m3_r0.998_s13                            13.3s  acc_a 0.998 acc_b 0.276 reliance +0.723
[cuda:2] ok     lsb_cnn_m3_r0.998_s12                            16.7s  acc_a 0.998 acc_b 0.489 reliance +0.509
[cuda:1] ok     lsb_cnn_m3_r0.998_s14                            13.8s  acc_a 0.999 acc_b 0.521 reliance +0.478
[cpu] ok     colour_svm_m2_r0.99_s6                           63.3s  acc_a 0.996 acc_b 0.753 reliance +0.242
[cuda:3] ok     lsb_cnn_m3_r0.998_s4                             41.7s  acc_a 0.999 acc_b 0.655 reliance +0.344
[cuda:0] ok     lsb_cnn_m3_r0.998_s16                             9.9s  acc_a 0.998 acc_b 0.220 reliance +0.778
[cuda:1] ok     lsb_cnn_m3_r0.998_s15                            16.3s  acc_a 0.998 acc_b 0.366 reliance +0.632
[cpu] ok     colour_svm_m2_r0.98_s18                          83.1s  acc_a 0.986 acc_b 0.912 reliance +0.074
[cuda:0] ok     lsb_cnn_m3_r0.998_s17                            15.2s  acc_a 0.998 acc_b 0.502 reliance +0.496
[cuda:3] ok     lsb_cnn_m3_r0.998_s11                            33.8s  acc_a 0.998 acc_b 0.567 reliance +0.430
[cpu] ok     colour_svm_m2_r0.99_s10                          41.3s  acc_a 0.992 acc_b 0.382 reliance +0.610
[cuda:3] ok     lsb_cnn_m3_r1_s5                                 12.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m3_r1_s4                                 18.0s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     lsb_cnn_m3_r0.998_s18                            21.5s  acc_a 0.998 acc_b 0.381 reliance +0.617
[cuda:3] ok     lsb_cnn_m3_r1_s9                                  6.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m3_r1_s7                                 14.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     lsb_cnn_m3_r1_s6                                 18.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m3_r1_s8                                 13.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_cnn_m3_r1_s10                                 9.7s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     lsb_cnn_m3_r0.998_s19                            26.9s  acc_a 0.998 acc_b 0.380 reliance +0.619
[cuda:2] ok     lsb_cnn_m3_r1_s12                                 7.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m3_r1_s14                                 5.1s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m2_r0.99_s8                           80.4s  acc_a 0.996 acc_b 0.781 reliance +0.215
[cpu] ok     colour_svm_m2_r0.99_s7                           88.6s  acc_a 0.989 acc_b 0.904 reliance +0.085
[cpu] ok     colour_svm_m2_r0.99_s12                          28.8s  acc_a 0.994 acc_b 0.527 reliance +0.467
[cuda:3] ok     lsb_cnn_m3_r1_s13                                10.6s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     lsb_cnn_m3_r1_s11                                14.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     lsb_mlp_m0_r0.95_s4                               7.5s  acc_a 0.985 acc_b 0.858 reliance +0.128
[cpu] ok     colour_svm_m2_r0.99_s9                           69.1s  acc_a 0.985 acc_b 0.903 reliance +0.081
[cuda:0] ok     lsb_cnn_m3_r1_s15                                11.7s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:3] ok     lsb_cnn_m3_r1_s17                                 9.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_mlp_m0_r0.95_s5                               5.2s  acc_a 0.986 acc_b 0.875 reliance +0.111
[cuda:0] ok     lsb_cnn_m3_r1_s16                                13.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_mlp_m0_r0.95_s9                               7.8s  acc_a 0.983 acc_b 0.871 reliance +0.112
[cuda:0] ok     lsb_mlp_m0_r0.95_s8                               8.8s  acc_a 0.987 acc_b 0.877 reliance +0.110
[cuda:2] ok     lsb_cnn_m3_r1_s19                                18.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m3_r1_s18                                18.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_mlp_m0_r0.95_s11                              9.2s  acc_a 0.984 acc_b 0.840 reliance +0.143
[cuda:1] ok     lsb_mlp_m0_r0.95_s7                              15.1s  acc_a 0.988 acc_b 0.871 reliance +0.117
[cuda:1] ok     lsb_mlp_m0_r0.95_s6                              16.4s  acc_a 0.988 acc_b 0.860 reliance +0.127
[cuda:2] ok     lsb_mlp_m0_r0.95_s15                              5.0s  acc_a 0.988 acc_b 0.894 reliance +0.094
[cuda:3] ok     lsb_mlp_m0_r0.95_s10                             15.9s  acc_a 0.989 acc_b 0.892 reliance +0.096
[cuda:0] ok     lsb_mlp_m0_r0.95_s13                             11.3s  acc_a 0.986 acc_b 0.881 reliance +0.105
[cpu] ok     colour_svm_m2_r0.99_s16                          27.6s  acc_a 0.995 acc_b 0.674 reliance +0.321
[cpu] ok     colour_svm_m2_r0.99_s14                          41.5s  acc_a 0.996 acc_b 0.710 reliance +0.287
[cuda:3] ok     lsb_mlp_m0_r0.95_s12                             14.0s  acc_a 0.988 acc_b 0.880 reliance +0.107
[cpu] ok     colour_svm_m2_r0.99_s11                          64.1s  acc_a 0.994 acc_b 0.785 reliance +0.209
[cpu] ok     colour_svm_m2_r0.99_s17                          27.9s  acc_a 0.995 acc_b 0.570 reliance +0.425
[cuda:0] ok     lsb_mlp_m0_r0.98_s5                               5.1s  acc_a 0.991 acc_b 0.758 reliance +0.233
[cuda:1] ok     lsb_mlp_m0_r0.95_s18                             11.6s  acc_a 0.986 acc_b 0.863 reliance +0.123
[cuda:2] ok     lsb_mlp_m0_r0.95_s19                             10.8s  acc_a 0.981 acc_b 0.861 reliance +0.120
[cuda:3] ok     lsb_mlp_m0_r0.98_s4                              11.0s  acc_a 0.991 acc_b 0.776 reliance +0.214
[cuda:0] ok     lsb_mlp_m0_r0.95_s16                             16.5s  acc_a 0.988 acc_b 0.889 reliance +0.099
[cuda:2] ok     lsb_mlp_m0_r0.95_s14                             22.2s  acc_a 0.989 acc_b 0.879 reliance +0.110
[cuda:3] ok     lsb_mlp_m0_r0.98_s6                              10.9s  acc_a 0.989 acc_b 0.755 reliance +0.234
[cuda:1] ok     lsb_mlp_m0_r0.95_s17                             20.3s  acc_a 0.986 acc_b 0.861 reliance +0.125
[cuda:2] ok     lsb_mlp_m0_r0.98_s9                               8.6s  acc_a 0.990 acc_b 0.734 reliance +0.256
[cuda:1] ok     lsb_mlp_m0_r0.98_s8                              10.0s  acc_a 0.989 acc_b 0.719 reliance +0.270
[cpu] ok     colour_svm_m2_r0.99_s15                          44.3s  acc_a 0.995 acc_b 0.591 reliance +0.404
[cuda:2] ok     lsb_mlp_m0_r0.98_s15                              3.5s  acc_a 0.992 acc_b 0.775 reliance +0.217
[cpu] ok     colour_svm_m2_r0.99_s13                          67.2s  acc_a 0.972 acc_b 0.933 reliance +0.039
[cuda:0] ok     lsb_mlp_m0_r0.98_s7                              20.4s  acc_a 0.992 acc_b 0.806 reliance +0.186
[cuda:2] ok     lsb_mlp_m0_r0.98_s12                             14.4s  acc_a 0.992 acc_b 0.784 reliance +0.208
[cuda:3] ok     lsb_mlp_m0_r0.98_s10                             18.0s  acc_a 0.991 acc_b 0.793 reliance +0.199
[cuda:2] ok     lsb_mlp_m0_r0.98_s17                              9.6s  acc_a 0.991 acc_b 0.745 reliance +0.245
[cuda:3] ok     lsb_mlp_m0_r0.98_s13                             14.4s  acc_a 0.990 acc_b 0.750 reliance +0.239
[cuda:1] ok     lsb_mlp_m0_r0.98_s16                             14.7s  acc_a 0.993 acc_b 0.800 reliance +0.193
[cpu] ok     colour_svm_m2_r0.995_s4                          28.2s  acc_a 0.996 acc_b 0.444 reliance +0.552
[cuda:0] ok     lsb_mlp_m0_r0.98_s11                             21.8s  acc_a 0.990 acc_b 0.769 reliance +0.221
[cuda:2] ok     lsb_mlp_m0_r0.99_s5                               4.9s  acc_a 0.993 acc_b 0.608 reliance +0.385
[cuda:0] ok     lsb_mlp_m0_r0.98_s18                              8.6s  acc_a 0.989 acc_b 0.763 reliance +0.225
[cuda:1] ok     lsb_mlp_m0_r0.98_s14                             20.0s  acc_a 0.991 acc_b 0.803 reliance +0.188
[cuda:0] ok     lsb_mlp_m0_r0.99_s8                               4.2s  acc_a 0.991 acc_b 0.566 reliance +0.425
[cuda:3] ok     lsb_mlp_m0_r0.99_s4                               9.8s  acc_a 0.994 acc_b 0.676 reliance +0.317
[cuda:2] ok     lsb_mlp_m0_r0.98_s19                             13.2s  acc_a 0.989 acc_b 0.760 reliance +0.229
[cuda:2] ok     lsb_mlp_m0_r0.99_s9                               6.8s  acc_a 0.991 acc_b 0.620 reliance +0.371
[cuda:3] ok     lsb_mlp_m0_r0.99_s6                              14.0s  acc_a 0.995 acc_b 0.665 reliance +0.330
[cuda:0] ok     lsb_mlp_m0_r0.99_s10                             10.6s  acc_a 0.994 acc_b 0.673 reliance +0.321
[cuda:2] ok     lsb_mlp_m0_r0.99_s15                              5.8s  acc_a 0.995 acc_b 0.687 reliance +0.308
[cuda:0] ok     lsb_mlp_m0_r0.99_s12                              9.7s  acc_a 0.993 acc_b 0.650 reliance +0.343
[cpu] ok     colour_svm_m2_r0.99_s19                          45.2s  acc_a 0.993 acc_b 0.447 reliance +0.545
[cuda:3] ok     lsb_mlp_m0_r0.99_s13                             14.4s  acc_a 0.993 acc_b 0.682 reliance +0.311
[cuda:2] ok     lsb_mlp_m0_r0.99_s18                              7.2s  acc_a 0.992 acc_b 0.598 reliance +0.394
[cuda:1] ok     lsb_mlp_m0_r0.99_s11                             19.8s  acc_a 0.993 acc_b 0.684 reliance +0.309
[cuda:3] ok     lsb_mlp_m0_r0.99_s16                             12.6s  acc_a 0.994 acc_b 0.665 reliance +0.329
[cuda:0] ok     lsb_mlp_m0_r0.99_s19                             11.6s  acc_a 0.993 acc_b 0.664 reliance +0.329
[cuda:0] ok     lsb_mlp_m0_r0.99_s17                             13.7s  acc_a 0.992 acc_b 0.637 reliance +0.355
[cuda:2] ok     lsb_mlp_m0_r0.99_s14                             19.5s  acc_a 0.993 acc_b 0.662 reliance +0.331
[cuda:1] ok     lsb_mlp_m0_r0.99_s7                              28.4s  acc_a 0.994 acc_b 0.646 reliance +0.348
[cuda:2] ok     lsb_mlp_m0_r0.995_s5                              6.6s  acc_a 0.995 acc_b 0.493 reliance +0.502
[cpu] ok     colour_svm_m2_r0.995_s5                          56.4s  acc_a 0.990 acc_b 0.895 reliance +0.095
[cuda:3] ok     lsb_mlp_m0_r0.995_s4                             11.2s  acc_a 0.995 acc_b 0.507 reliance +0.488
[cuda:0] ok     lsb_mlp_m0_r0.995_s8                              4.8s  acc_a 0.994 acc_b 0.451 reliance +0.543
[cuda:0] ok     lsb_mlp_m0_r0.995_s9                              4.4s  acc_a 0.995 acc_b 0.359 reliance +0.636
[cuda:2] ok     lsb_mlp_m0_r0.995_s12                             4.9s  acc_a 0.995 acc_b 0.372 reliance +0.623
[cpu] ok     colour_svm_m2_r0.995_s6                          60.5s  acc_a 0.996 acc_b 0.686 reliance +0.310
[cuda:1] ok     lsb_mlp_m0_r0.995_s6                             11.0s  acc_a 0.995 acc_b 0.511 reliance +0.484
[cuda:2] ok     lsb_mlp_m0_r0.995_s10                             7.6s  acc_a 0.995 acc_b 0.543 reliance +0.452
[cpu] ok     colour_svm_m2_r0.99_s18                          89.0s  acc_a 0.987 acc_b 0.909 reliance +0.078
[cuda:1] ok     lsb_mlp_m0_r0.995_s11                            10.0s  acc_a 0.995 acc_b 0.453 reliance +0.542
[cuda:0] ok     lsb_mlp_m0_r0.995_s15                             6.9s  acc_a 0.996 acc_b 0.607 reliance +0.389
[cuda:2] ok     lsb_mlp_m0_r0.995_s16                             8.1s  acc_a 0.996 acc_b 0.584 reliance +0.412
[cuda:3] ok     lsb_mlp_m0_r0.995_s13                            10.5s  acc_a 0.994 acc_b 0.411 reliance +0.582
[cuda:3] ok     lsb_mlp_m0_r0.995_s7                             18.8s  acc_a 0.996 acc_b 0.540 reliance +0.456
[cuda:0] ok     lsb_mlp_m0_r0.995_s14                            13.7s  acc_a 0.995 acc_b 0.514 reliance +0.481
[cuda:2] ok     lsb_mlp_m0_r0.998_s5                              4.4s  acc_a 0.996 acc_b 0.357 reliance +0.639
[cuda:2] ok     lsb_mlp_m0_r0.995_s18                            10.0s  acc_a 0.995 acc_b 0.467 reliance +0.528
[cuda:3] ok     lsb_mlp_m0_r0.998_s6                              5.3s  acc_a 0.997 acc_b 0.321 reliance +0.676
[cuda:0] ok     lsb_mlp_m0_r0.998_s4                              8.2s  acc_a 0.997 acc_b 0.326 reliance +0.671
[cuda:1] ok     lsb_mlp_m0_r0.995_s19                             9.8s  acc_a 0.995 acc_b 0.489 reliance +0.506
[cuda:0] ok     lsb_mlp_m0_r0.998_s8                              3.6s  acc_a 0.997 acc_b 0.333 reliance +0.664
[cuda:2] ok     lsb_mlp_m0_r0.998_s9                              4.5s  acc_a 0.997 acc_b 0.251 reliance +0.746
[cuda:3] ok     lsb_mlp_m0_r0.998_s7                             10.7s  acc_a 0.997 acc_b 0.353 reliance +0.644
[cuda:2] ok     lsb_mlp_m0_r0.998_s15                             3.3s  acc_a 0.997 acc_b 0.389 reliance +0.608
[cuda:2] ok     lsb_mlp_m0_r0.998_s10                             8.0s  acc_a 0.997 acc_b 0.359 reliance +0.639
[cuda:1] ok     lsb_mlp_m0_r0.995_s17                            20.3s  acc_a 0.996 acc_b 0.453 reliance +0.543
[cuda:3] ok     lsb_mlp_m0_r0.998_s11                            10.0s  acc_a 0.997 acc_b 0.284 reliance +0.713
[cpu] ok     colour_svm_m2_r0.995_s10                         41.4s  acc_a 0.995 acc_b 0.293 reliance +0.702
[cuda:1] ok     lsb_mlp_m0_r0.998_s13                            10.5s  acc_a 0.997 acc_b 0.299 reliance +0.698
[cuda:0] ok     lsb_mlp_m0_r0.998_s14                            10.9s  acc_a 0.998 acc_b 0.344 reliance +0.654
[cuda:3] ok     lsb_mlp_m0_r0.998_s16                             6.9s  acc_a 0.998 acc_b 0.348 reliance +0.650
[cuda:0] ok     lsb_mlp_m0_r0.998_s12                            13.4s  acc_a 0.998 acc_b 0.315 reliance +0.683
[cuda:2] ok     lsb_mlp_m0_r0.998_s18                             8.1s  acc_a 0.998 acc_b 0.276 reliance +0.722
[cuda:1] ok     lsb_mlp_m0_r1_s5                                  4.8s  acc_a 1.000 acc_b 0.214 reliance +0.785
[cpu] ok     colour_svm_m2_r0.995_s7                          76.8s  acc_a 0.990 acc_b 0.899 reliance +0.090
[cpu] ok     colour_svm_m2_r0.995_s12                         30.7s  acc_a 0.996 acc_b 0.345 reliance +0.651
[cuda:0] ok     lsb_mlp_m0_r1_s8                                  4.9s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cuda:2] ok     lsb_mlp_m0_r1_s9                                  4.2s  acc_a 1.000 acc_b 0.208 reliance +0.791
[cuda:3] ok     lsb_mlp_m0_r1_s4                                  9.4s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:2] ok     lsb_mlp_m0_r0.998_s17                            14.1s  acc_a 0.998 acc_b 0.307 reliance +0.691
[cuda:3] ok     lsb_mlp_m0_r1_s7                                  7.9s  acc_a 1.000 acc_b 0.209 reliance +0.790
[cuda:0] ok     lsb_mlp_m0_r1_s6                                  8.6s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cuda:1] ok     lsb_mlp_m0_r1_s10                                 6.8s  acc_a 0.999 acc_b 0.235 reliance +0.764
[cuda:3] ok     lsb_mlp_m0_r1_s15                                 3.5s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:1] ok     lsb_mlp_m0_r0.998_s19                            17.1s  acc_a 0.998 acc_b 0.362 reliance +0.636
[cuda:2] ok     lsb_mlp_m0_r1_s12                                 6.8s  acc_a 0.999 acc_b 0.219 reliance +0.780
[cpu] ok     colour_svm_m2_r0.995_s9                          73.4s  acc_a 0.985 acc_b 0.899 reliance +0.086
[cuda:0] ok     lsb_mlp_m0_r1_s11                                 8.4s  acc_a 0.999 acc_b 0.208 reliance +0.791
[cpu] ok     colour_svm_m2_r0.995_s8                          83.0s  acc_a 0.996 acc_b 0.703 reliance +0.294
[cuda:0] ok     lsb_mlp_m0_r1_s16                                 6.8s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cuda:3] ok     lsb_mlp_m0_r1_s13                                 9.8s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cuda:3] ok     lsb_mlp_m0_r1_s18                                 6.2s  acc_a 0.999 acc_b 0.214 reliance +0.786
[cuda:1] ok     lsb_mlp_m0_r1_s17                                10.5s  acc_a 1.000 acc_b 0.213 reliance +0.786
[cuda:2] ok     lsb_mlp_m0_r1_s14                                13.5s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:3] ok     lsb_mlp_m1_r0.95_s8                               4.7s  acc_a 0.984 acc_b 0.866 reliance +0.119
[cuda:2] ok     lsb_mlp_m1_r0.95_s4                              10.0s  acc_a 0.991 acc_b 0.884 reliance +0.107
[cuda:0] ok     lsb_mlp_m1_r0.95_s5                               9.6s  acc_a 0.988 acc_b 0.893 reliance +0.095
[cuda:1] ok     lsb_mlp_m0_r1_s19                                12.7s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:0] ok     lsb_mlp_m1_r0.95_s6                              13.8s  acc_a 0.986 acc_b 0.875 reliance +0.111
[cuda:1] ok     lsb_mlp_m1_r0.95_s9                               9.0s  acc_a 0.986 acc_b 0.855 reliance +0.131
[cpu] ok     colour_svm_m2_r0.995_s16                         27.3s  acc_a 0.997 acc_b 0.555 reliance +0.441
[cuda:2] ok     lsb_mlp_m1_r0.95_s12                             10.5s  acc_a 0.989 acc_b 0.897 reliance +0.091
[cpu] ok     colour_svm_m2_r0.995_s11                         65.8s  acc_a 0.995 acc_b 0.709 reliance +0.286
[cuda:3] ok     lsb_mlp_m1_r0.95_s11                             12.5s  acc_a 0.988 acc_b 0.882 reliance +0.106
[cuda:0] ok     lsb_mlp_m1_r0.95_s15                              6.4s  acc_a 0.990 acc_b 0.892 reliance +0.098
[cuda:3] ok     lsb_mlp_m1_r0.95_s7                              19.4s  acc_a 0.987 acc_b 0.889 reliance +0.099
[cuda:1] ok     lsb_mlp_m1_r0.95_s14                             13.9s  acc_a 0.988 acc_b 0.870 reliance +0.118
[cuda:0] ok     lsb_mlp_m1_r0.95_s13                             16.4s  acc_a 0.984 acc_b 0.878 reliance +0.106
[cpu] ok     colour_svm_m2_r0.995_s14                         43.4s  acc_a 0.997 acc_b 0.567 reliance +0.430
[cpu] ok     colour_svm_m2_r0.995_s13                         64.3s  acc_a 0.972 acc_b 0.930 reliance +0.042
[cpu] ok     colour_svm_m2_r0.995_s15                         38.3s  acc_a 0.996 acc_b 0.419 reliance +0.577
[cpu] ok     colour_svm_m2_r0.995_s17                         30.0s  acc_a 0.996 acc_b 0.437 reliance +0.559
[cuda:3] ok     lsb_mlp_m1_r0.95_s18                              9.1s  acc_a 0.986 acc_b 0.877 reliance +0.109
[cuda:2] ok     lsb_mlp_m1_r0.95_s17                             11.2s  acc_a 0.983 acc_b 0.854 reliance +0.129
[cuda:2] ok     lsb_mlp_m1_r0.95_s10                             23.6s  acc_a 0.991 acc_b 0.896 reliance +0.094
[cuda:3] ok     lsb_mlp_m1_r0.98_s4                              11.5s  acc_a 0.991 acc_b 0.783 reliance +0.208
[cuda:1] ok     lsb_mlp_m1_r0.98_s5                              10.2s  acc_a 0.992 acc_b 0.797 reliance +0.195
[cuda:1] ok     lsb_mlp_m1_r0.95_s16                             22.0s  acc_a 0.990 acc_b 0.891 reliance +0.099
[cuda:0] ok     lsb_mlp_m1_r0.95_s19                             16.9s  acc_a 0.985 acc_b 0.857 reliance +0.129
[cuda:0] ok     lsb_mlp_m1_r0.98_s6                              14.5s  acc_a 0.991 acc_b 0.756 reliance +0.235
[cuda:2] ok     lsb_mlp_m1_r0.98_s8                              12.2s  acc_a 0.992 acc_b 0.795 reliance +0.197
[cuda:3] ok     lsb_mlp_m1_r0.98_s10                             12.6s  acc_a 0.993 acc_b 0.791 reliance +0.202
[cuda:3] ok     lsb_mlp_m1_r0.98_s7                              16.8s  acc_a 0.992 acc_b 0.727 reliance +0.265
[cuda:2] ok     lsb_mlp_m1_r0.98_s9                              16.6s  acc_a 0.990 acc_b 0.766 reliance +0.224
[cpu] ok     colour_svm_m2_r0.998_s4                          27.2s  acc_a 0.998 acc_b 0.278 reliance +0.720
[cuda:2] ok     lsb_mlp_m1_r0.98_s15                              7.8s  acc_a 0.993 acc_b 0.806 reliance +0.187
[cuda:1] ok     lsb_mlp_m1_r0.98_s11                             18.1s  acc_a 0.992 acc_b 0.756 reliance +0.235
[cuda:3] ok     lsb_mlp_m1_r0.98_s16                              8.6s  acc_a 0.992 acc_b 0.766 reliance +0.226
[cuda:3] ok     lsb_mlp_m1_r0.98_s17                              9.0s  acc_a 0.989 acc_b 0.717 reliance +0.272
[cuda:0] ok     lsb_mlp_m1_r0.98_s14                             17.1s  acc_a 0.992 acc_b 0.802 reliance +0.190
[cuda:1] ok     lsb_mlp_m1_r0.99_s4                               5.8s  acc_a 0.993 acc_b 0.640 reliance +0.353
[cpu] ok     colour_svm_m2_r0.995_s19                         41.3s  acc_a 0.995 acc_b 0.319 reliance +0.676
[cuda:0] ok     lsb_mlp_m1_r0.98_s13                             21.2s  acc_a 0.989 acc_b 0.726 reliance +0.264
[cuda:3] ok     lsb_mlp_m1_r0.99_s5                               6.8s  acc_a 0.993 acc_b 0.661 reliance +0.332
[cuda:1] ok     lsb_mlp_m1_r0.98_s12                             24.3s  acc_a 0.992 acc_b 0.813 reliance +0.179
[cuda:3] ok     lsb_mlp_m1_r0.99_s6                              10.6s  acc_a 0.995 acc_b 0.653 reliance +0.342
[cuda:2] ok     lsb_mlp_m1_r0.98_s18                             19.9s  acc_a 0.992 acc_b 0.793 reliance +0.199
[cuda:1] ok     lsb_mlp_m1_r0.99_s8                               8.8s  acc_a 0.992 acc_b 0.604 reliance +0.388
[cuda:0] ok     lsb_mlp_m1_r0.99_s9                               8.6s  acc_a 0.992 acc_b 0.661 reliance +0.331
[cuda:2] ok     lsb_mlp_m1_r0.98_s19                             19.3s  acc_a 0.992 acc_b 0.773 reliance +0.219
[cuda:0] ok     lsb_mlp_m1_r0.99_s7                              13.7s  acc_a 0.993 acc_b 0.569 reliance +0.424
[cuda:3] ok     lsb_mlp_m1_r0.99_s10                             10.9s  acc_a 0.994 acc_b 0.668 reliance +0.326
[cuda:1] ok     lsb_mlp_m1_r0.99_s11                             12.3s  acc_a 0.992 acc_b 0.586 reliance +0.406
[cuda:3] ok     lsb_mlp_m1_r0.99_s12                              9.0s  acc_a 0.992 acc_b 0.466 reliance +0.526
[cuda:0] ok     lsb_mlp_m1_r0.99_s15                              8.4s  acc_a 0.994 acc_b 0.679 reliance +0.315
[cuda:0] ok     lsb_mlp_m1_r0.99_s17                              7.8s  acc_a 0.991 acc_b 0.567 reliance +0.424
[cuda:2] ok     lsb_mlp_m1_r0.99_s16                             11.7s  acc_a 0.994 acc_b 0.699 reliance +0.296
[cuda:1] ok     lsb_mlp_m1_r0.99_s14                             14.5s  acc_a 0.993 acc_b 0.624 reliance +0.369
[cuda:3] ok     lsb_mlp_m1_r0.99_s18                             13.2s  acc_a 0.992 acc_b 0.574 reliance +0.418
[cuda:0] ok     lsb_mlp_m1_r0.995_s5                              9.1s  acc_a 0.996 acc_b 0.552 reliance +0.444
[cuda:1] ok     lsb_mlp_m1_r0.995_s8                              3.9s  acc_a 0.993 acc_b 0.436 reliance +0.557
[cpu] ok     colour_svm_m2_r0.995_s18                         86.2s  acc_a 0.988 acc_b 0.902 reliance +0.085
[cuda:2] ok     lsb_mlp_m1_r0.99_s13                             19.8s  acc_a 0.993 acc_b 0.646 reliance +0.347
[cpu] ok     colour_svm_m2_r0.998_s5                          60.2s  acc_a 0.990 acc_b 0.893 reliance +0.098
[cuda:3] ok     lsb_mlp_m1_r0.995_s4                             12.5s  acc_a 0.996 acc_b 0.461 reliance +0.535
[cuda:1] ok     lsb_mlp_m1_r0.99_s19                             13.7s  acc_a 0.992 acc_b 0.626 reliance +0.365
[cuda:3] ok     lsb_mlp_m1_r0.995_s9                              5.1s  acc_a 0.994 acc_b 0.442 reliance +0.551
[cuda:0] ok     lsb_mlp_m1_r0.995_s10                             6.4s  acc_a 0.995 acc_b 0.462 reliance +0.533
[cuda:0] ok     lsb_mlp_m1_r0.995_s6                             12.5s  acc_a 0.994 acc_b 0.509 reliance +0.486
[cuda:2] ok     lsb_mlp_m1_r0.995_s12                             6.8s  acc_a 0.996 acc_b 0.499 reliance +0.497
[cpu] ok     colour_svm_m2_r0.998_s6                          67.2s  acc_a 0.998 acc_b 0.581 reliance +0.417
[cuda:3] ok     lsb_mlp_m1_r0.995_s13                             7.7s  acc_a 0.994 acc_b 0.391 reliance +0.603
[cuda:3] ok     lsb_mlp_m1_r0.995_s15                             5.7s  acc_a 0.996 acc_b 0.507 reliance +0.489
[cuda:2] ok     lsb_mlp_m1_r0.995_s7                             16.2s  acc_a 0.996 acc_b 0.535 reliance +0.460
[cuda:1] ok     lsb_mlp_m1_r0.995_s11                            12.7s  acc_a 0.996 acc_b 0.488 reliance +0.508
[cuda:0] ok     lsb_mlp_m1_r0.995_s16                             7.4s  acc_a 0.996 acc_b 0.543 reliance +0.453
[cpu] ok     colour_svm_m2_r0.998_s10                         40.4s  acc_a 0.998 acc_b 0.250 reliance +0.748
[cuda:0] ok     lsb_mlp_m1_r0.995_s17                             7.7s  acc_a 0.994 acc_b 0.493 reliance +0.501
[cuda:3] ok     lsb_mlp_m1_r0.998_s4                              5.3s  acc_a 0.998 acc_b 0.281 reliance +0.717
[cuda:1] ok     lsb_mlp_m1_r0.995_s14                            14.2s  acc_a 0.995 acc_b 0.508 reliance +0.488
[cuda:3] ok     lsb_mlp_m1_r0.995_s19                             6.7s  acc_a 0.992 acc_b 0.380 reliance +0.611
[cuda:2] ok     lsb_mlp_m1_r0.998_s5                              4.6s  acc_a 0.998 acc_b 0.333 reliance +0.665
[cuda:1] ok     lsb_mlp_m1_r0.998_s6                              4.7s  acc_a 0.997 acc_b 0.294 reliance +0.703
[cuda:0] ok     lsb_mlp_m1_r0.998_s8                              7.2s  acc_a 0.997 acc_b 0.396 reliance +0.601
[cuda:2] ok     lsb_mlp_m1_r0.995_s18                            13.2s  acc_a 0.996 acc_b 0.525 reliance +0.470
[cpu] ok     colour_svm_m2_r0.998_s7                          81.2s  acc_a 0.990 acc_b 0.894 reliance +0.096
[cuda:2] ok     lsb_mlp_m1_r0.998_s15                             3.5s  acc_a 0.997 acc_b 0.333 reliance +0.664
[cuda:2] ok     lsb_mlp_m1_r0.998_s12                             8.3s  acc_a 0.998 acc_b 0.370 reliance +0.628
[cpu] ok     colour_svm_m2_r0.998_s8                          81.9s  acc_a 0.998 acc_b 0.575 reliance +0.423
[cuda:3] ok     lsb_mlp_m1_r0.998_s9                             11.1s  acc_a 0.998 acc_b 0.299 reliance +0.699
[cuda:1] ok     lsb_mlp_m1_r0.998_s10                            10.3s  acc_a 0.997 acc_b 0.341 reliance +0.656
[cuda:0] ok     lsb_mlp_m1_r0.998_s7                             14.9s  acc_a 0.998 acc_b 0.285 reliance +0.713
[cuda:3] ok     lsb_mlp_m1_r0.998_s11                            12.3s  acc_a 0.997 acc_b 0.347 reliance +0.650
[cuda:1] ok     lsb_mlp_m1_r0.998_s13                            12.1s  acc_a 0.997 acc_b 0.289 reliance +0.708
[cuda:2] ok     lsb_mlp_m1_r0.998_s16                             7.9s  acc_a 0.998 acc_b 0.351 reliance +0.647
[cpu] ok     colour_svm_m2_r0.998_s12                         32.7s  acc_a 0.998 acc_b 0.215 reliance +0.783
[cuda:1] ok     lsb_mlp_m1_r0.998_s19                             7.7s  acc_a 0.995 acc_b 0.254 reliance +0.741
[cuda:0] ok     lsb_mlp_m1_r0.998_s14                            14.1s  acc_a 0.997 acc_b 0.288 reliance +0.709
[cpu] ok     colour_svm_m2_r0.998_s9                          73.5s  acc_a 0.986 acc_b 0.895 reliance +0.090
[cuda:3] ok     lsb_mlp_m1_r1_s5                                  6.7s  acc_a 1.000 acc_b 0.210 reliance +0.790
[cuda:0] ok     lsb_mlp_m1_r1_s4                                  7.9s  acc_a 0.999 acc_b 0.206 reliance +0.793
[cuda:3] ok     lsb_mlp_m1_r0.998_s18                             9.9s  acc_a 0.997 acc_b 0.326 reliance +0.672
[cuda:1] ok     lsb_mlp_m1_r1_s6                                  9.6s  acc_a 0.999 acc_b 0.204 reliance +0.795
[cuda:2] ok     lsb_mlp_m1_r0.998_s17                            14.7s  acc_a 0.997 acc_b 0.347 reliance +0.650
[cuda:1] ok     lsb_mlp_m1_r1_s8                                  5.3s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cuda:3] ok     lsb_mlp_m1_r1_s10                                 4.6s  acc_a 0.999 acc_b 0.218 reliance +0.781
[cuda:3] ok     lsb_mlp_m1_r1_s12                                 6.2s  acc_a 1.000 acc_b 0.205 reliance +0.794
[cuda:1] ok     lsb_mlp_m1_r1_s15                                 3.4s  acc_a 1.000 acc_b 0.230 reliance +0.769
[cuda:0] ok     lsb_mlp_m1_r1_s9                                  8.8s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:3] ok     lsb_mlp_m1_r1_s16                                 4.0s  acc_a 0.999 acc_b 0.211 reliance +0.789
[cuda:0] ok     lsb_mlp_m1_r1_s11                                 8.5s  acc_a 1.000 acc_b 0.202 reliance +0.797
[cuda:2] ok     lsb_mlp_m1_r1_s7                                 13.8s  acc_a 1.000 acc_b 0.204 reliance +0.795
[cuda:2] ok     lsb_mlp_m1_r1_s14                                 8.3s  acc_a 0.999 acc_b 0.203 reliance +0.796
[cuda:1] ok     lsb_mlp_m1_r1_s13                                 9.3s  acc_a 0.999 acc_b 0.202 reliance +0.797
[cuda:3] ok     lsb_mlp_m2_r0.95_s4                               5.2s  acc_a 0.986 acc_b 0.862 reliance +0.124
[cuda:1] ok     lsb_mlp_m1_r1_s18                                 6.2s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:0] ok     lsb_mlp_m2_r0.95_s5                               5.0s  acc_a 0.988 acc_b 0.882 reliance +0.106
[cuda:1] ok     lsb_mlp_m2_r0.95_s8                               3.2s  acc_a 0.981 acc_b 0.823 reliance +0.157
[cuda:0] ok     lsb_mlp_m1_r1_s19                                 8.8s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:3] ok     lsb_mlp_m1_r1_s17                                 9.9s  acc_a 0.999 acc_b 0.208 reliance +0.791
[cpu] ok     colour_svm_m2_r0.998_s14                         39.7s  acc_a 0.999 acc_b 0.377 reliance +0.621
[cpu] ok     colour_svm_m2_r0.998_s16                         28.5s  acc_a 0.998 acc_b 0.411 reliance +0.587
[cuda:1] ok     lsb_mlp_m2_r0.95_s10                              6.1s  acc_a 0.988 acc_b 0.883 reliance +0.105
[cuda:3] ok     lsb_mlp_m2_r0.95_s9                              12.2s  acc_a 0.987 acc_b 0.884 reliance +0.103
[cuda:1] ok     lsb_mlp_m2_r0.95_s15                              6.1s  acc_a 0.989 acc_b 0.888 reliance +0.101
[cuda:0] ok     lsb_mlp_m2_r0.95_s13                              9.7s  acc_a 0.982 acc_b 0.829 reliance +0.153
[cpu] ok     colour_svm_m2_r0.998_s15                         39.5s  acc_a 0.998 acc_b 0.251 reliance +0.747
[cuda:2] ok     lsb_mlp_m2_r0.95_s6                              19.2s  acc_a 0.987 acc_b 0.884 reliance +0.102
[cpu] ok     colour_svm_m2_r0.998_s17                         31.2s  acc_a 0.997 acc_b 0.327 reliance +0.671
[cuda:3] ok     lsb_mlp_m2_r0.95_s14                             13.1s  acc_a 0.986 acc_b 0.859 reliance +0.127
[cuda:1] ok     lsb_mlp_m2_r0.95_s12                             14.6s  acc_a 0.990 acc_b 0.903 reliance +0.086
[cuda:0] ok     lsb_mlp_m2_r0.95_s11                             17.5s  acc_a 0.987 acc_b 0.885 reliance +0.102
[cuda:1] ok     lsb_mlp_m2_r0.95_s17                              6.0s  acc_a 0.982 acc_b 0.838 reliance +0.144
[cuda:0] ok     lsb_mlp_m2_r0.95_s18                              5.8s  acc_a 0.983 acc_b 0.838 reliance +0.146
[cuda:1] ok     lsb_mlp_m2_r0.98_s5                               5.0s  acc_a 0.992 acc_b 0.768 reliance +0.224
[cuda:2] ok     lsb_mlp_m2_r0.95_s7                              24.9s  acc_a 0.986 acc_b 0.894 reliance +0.093
[cpu] ok     colour_svm_m2_r0.998_s13                         64.1s  acc_a 0.973 acc_b 0.927 reliance +0.046
[cuda:3] ok     lsb_mlp_m2_r0.95_s16                             12.3s  acc_a 0.988 acc_b 0.886 reliance +0.102
[cuda:0] ok     lsb_mlp_m2_r0.98_s8                               7.6s  acc_a 0.991 acc_b 0.780 reliance +0.212
[cuda:3] ok     lsb_mlp_m2_r0.98_s4                              11.4s  acc_a 0.990 acc_b 0.781 reliance +0.209
[cuda:2] ok     lsb_mlp_m2_r0.95_s19                             12.4s  acc_a 0.983 acc_b 0.835 reliance +0.148
[cuda:1] ok     lsb_mlp_m2_r0.98_s9                               7.2s  acc_a 0.990 acc_b 0.766 reliance +0.224
[cpu] ok     colour_svm_m2_r0.998_s11                         78.0s  acc_a 0.996 acc_b 0.620 reliance +0.376
[cuda:0] ok     lsb_mlp_m2_r0.98_s6                              12.4s  acc_a 0.992 acc_b 0.751 reliance +0.241
[cpu] ok     colour_svm_m2_r1_s4                              30.1s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cuda:2] ok     lsb_mlp_m2_r0.98_s10                             12.9s  acc_a 0.993 acc_b 0.810 reliance +0.183
[cuda:1] ok     lsb_mlp_m2_r0.98_s15                              9.7s  acc_a 0.992 acc_b 0.810 reliance +0.182
[cuda:0] ok     lsb_mlp_m2_r0.98_s16                             10.0s  acc_a 0.991 acc_b 0.775 reliance +0.216
[cuda:1] ok     lsb_mlp_m2_r0.98_s7                              23.4s  acc_a 0.992 acc_b 0.821 reliance +0.170
[cuda:3] ok     lsb_mlp_m2_r0.98_s13                             14.5s  acc_a 0.992 acc_b 0.782 reliance +0.210
[cuda:3] ok     lsb_mlp_m2_r0.98_s11                             18.5s  acc_a 0.989 acc_b 0.765 reliance +0.224
[cpu] ok     colour_svm_m2_r0.998_s19                         42.0s  acc_a 0.998 acc_b 0.258 reliance +0.740
[cuda:2] ok     lsb_mlp_m2_r0.98_s14                             19.1s  acc_a 0.990 acc_b 0.772 reliance +0.218
[cuda:3] ok     lsb_mlp_m2_r0.99_s5                               5.3s  acc_a 0.993 acc_b 0.691 reliance +0.303
[cuda:2] ok     lsb_mlp_m2_r0.98_s17                             12.5s  acc_a 0.990 acc_b 0.745 reliance +0.245
[cuda:0] ok     lsb_mlp_m2_r0.98_s19                              9.6s  acc_a 0.990 acc_b 0.742 reliance +0.248
[cuda:0] ok     lsb_mlp_m2_r0.98_s12                             24.0s  acc_a 0.993 acc_b 0.801 reliance +0.191
[cuda:1] ok     lsb_mlp_m2_r0.98_s18                             11.8s  acc_a 0.992 acc_b 0.764 reliance +0.228
[cuda:1] ok     lsb_mlp_m2_r0.99_s4                              10.1s  acc_a 0.994 acc_b 0.620 reliance +0.374
[cuda:3] ok     lsb_mlp_m2_r0.99_s8                               6.2s  acc_a 0.993 acc_b 0.614 reliance +0.379
[cuda:3] ok     lsb_mlp_m2_r0.99_s6                              12.1s  acc_a 0.994 acc_b 0.683 reliance +0.310
[cuda:2] ok     lsb_mlp_m2_r0.99_s9                               6.4s  acc_a 0.992 acc_b 0.590 reliance +0.401
[cuda:0] ok     lsb_mlp_m2_r0.99_s10                              9.5s  acc_a 0.992 acc_b 0.649 reliance +0.343
[cpu] ok     colour_svm_m2_r0.998_s18                         75.1s  acc_a 0.988 acc_b 0.904 reliance +0.083
[cuda:3] ok     lsb_mlp_m2_r0.99_s15                              7.2s  acc_a 0.994 acc_b 0.666 reliance +0.329
[cuda:0] ok     lsb_mlp_m2_r0.99_s11                             12.7s  acc_a 0.992 acc_b 0.612 reliance +0.379
[cuda:3] ok     lsb_mlp_m2_r0.99_s14                             13.9s  acc_a 0.994 acc_b 0.638 reliance +0.356
[cuda:2] ok     lsb_mlp_m2_r0.99_s16                             12.5s  acc_a 0.994 acc_b 0.705 reliance +0.290
[cuda:2] ok     lsb_mlp_m2_r0.99_s7                              22.0s  acc_a 0.994 acc_b 0.683 reliance +0.311
[cpu] ok     colour_svm_m2_r1_s5                              56.4s  acc_a 0.991 acc_b 0.886 reliance +0.105
[cuda:1] ok     lsb_mlp_m2_r0.99_s12                             20.9s  acc_a 0.994 acc_b 0.685 reliance +0.310
[cuda:1] ok     lsb_mlp_m2_r0.99_s13                             20.1s  acc_a 0.993 acc_b 0.608 reliance +0.385
[cuda:0] ok     lsb_mlp_m2_r0.99_s17                             13.3s  acc_a 0.993 acc_b 0.590 reliance +0.404
[cuda:0] ok     lsb_mlp_m2_r0.99_s19                             10.7s  acc_a 0.993 acc_b 0.580 reliance +0.413
[cuda:2] ok     lsb_mlp_m2_r0.995_s5                              5.7s  acc_a 0.995 acc_b 0.490 reliance +0.505
[cuda:3] ok     lsb_mlp_m2_r0.99_s18                             12.4s  acc_a 0.993 acc_b 0.638 reliance +0.355
[cuda:3] ok     lsb_mlp_m2_r0.995_s4                              7.7s  acc_a 0.995 acc_b 0.461 reliance +0.534
[cuda:1] ok     lsb_mlp_m2_r0.995_s8                              4.6s  acc_a 0.995 acc_b 0.468 reliance +0.527
[cuda:2] ok     lsb_mlp_m2_r0.995_s6                             10.1s  acc_a 0.995 acc_b 0.486 reliance +0.509
[cuda:0] ok     lsb_mlp_m2_r0.995_s9                              8.7s  acc_a 0.994 acc_b 0.493 reliance +0.502
[cuda:3] ok     lsb_mlp_m2_r0.995_s13                             8.7s  acc_a 0.994 acc_b 0.474 reliance +0.520
[cpu] ok     colour_svm_m2_r1_s6                              68.4s  acc_a 0.999 acc_b 0.413 reliance +0.586
[cuda:0] ok     lsb_mlp_m2_r0.995_s10                            11.4s  acc_a 0.996 acc_b 0.535 reliance +0.461
[cuda:2] ok     lsb_mlp_m2_r0.995_s15                             5.5s  acc_a 0.996 acc_b 0.563 reliance +0.432
[cuda:1] ok     lsb_mlp_m2_r0.995_s14                             9.2s  acc_a 0.995 acc_b 0.477 reliance +0.518
[cpu] ok     colour_svm_m2_r1_s10                             41.2s  acc_a 1.000 acc_b 0.233 reliance +0.767
[cuda:1] ok     lsb_mlp_m2_r0.995_s7                             16.1s  acc_a 0.996 acc_b 0.487 reliance +0.509
[cuda:2] ok     lsb_mlp_m2_r0.995_s11                            14.1s  acc_a 0.995 acc_b 0.465 reliance +0.530
[cuda:3] ok     lsb_mlp_m2_r0.995_s12                            14.9s  acc_a 0.995 acc_b 0.577 reliance +0.418
[cuda:1] ok     lsb_mlp_m2_r0.998_s4                              5.7s  acc_a 0.997 acc_b 0.281 reliance +0.716
[cuda:0] ok     lsb_mlp_m2_r0.995_s18                             6.6s  acc_a 0.994 acc_b 0.432 reliance +0.561
[cuda:3] ok     lsb_mlp_m2_r0.995_s17                             8.4s  acc_a 0.996 acc_b 0.418 reliance +0.578
[cuda:1] ok     lsb_mlp_m2_r0.998_s5                              5.5s  acc_a 0.997 acc_b 0.343 reliance +0.654
[cuda:0] ok     lsb_mlp_m2_r0.995_s16                            15.0s  acc_a 0.997 acc_b 0.566 reliance +0.431
[cuda:2] ok     lsb_mlp_m2_r0.995_s19                            11.4s  acc_a 0.995 acc_b 0.496 reliance +0.499
[cuda:1] ok     lsb_mlp_m2_r0.998_s8                              6.4s  acc_a 0.998 acc_b 0.371 reliance +0.626
[cuda:0] ok     lsb_mlp_m2_r0.998_s9                              6.6s  acc_a 0.998 acc_b 0.297 reliance +0.701
[cuda:3] ok     lsb_mlp_m2_r0.998_s10                             7.4s  acc_a 0.997 acc_b 0.301 reliance +0.696
[cuda:2] ok     lsb_mlp_m2_r0.998_s6                             12.6s  acc_a 0.998 acc_b 0.327 reliance +0.671
[cpu] ok     colour_svm_m2_r1_s12                             31.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_mlp_m2_r0.998_s15                             3.9s  acc_a 0.998 acc_b 0.380 reliance +0.617
[cuda:0] ok     lsb_mlp_m2_r0.998_s12                             5.9s  acc_a 0.998 acc_b 0.296 reliance +0.702
[cpu] ok     colour_svm_m2_r1_s7                              79.8s  acc_a 0.990 acc_b 0.889 reliance +0.102
[cuda:3] ok     lsb_mlp_m2_r0.998_s7                             14.2s  acc_a 0.998 acc_b 0.330 reliance +0.668
[cuda:2] ok     lsb_mlp_m2_r0.998_s13                             8.7s  acc_a 0.997 acc_b 0.269 reliance +0.728
[cuda:3] ok     lsb_mlp_m2_r0.998_s16                             5.4s  acc_a 0.997 acc_b 0.275 reliance +0.722
[cuda:1] ok     lsb_mlp_m2_r0.998_s14                             8.4s  acc_a 0.998 acc_b 0.268 reliance +0.730
[cuda:1] ok     lsb_mlp_m2_r0.998_s11                            14.6s  acc_a 0.998 acc_b 0.332 reliance +0.665
[cuda:2] ok     lsb_mlp_m2_r1_s5                                  3.2s  acc_a 0.999 acc_b 0.228 reliance +0.771
[cuda:3] ok     lsb_mlp_m2_r1_s4                                  5.0s  acc_a 0.999 acc_b 0.206 reliance +0.793
[cuda:0] ok     lsb_mlp_m2_r0.998_s18                             6.8s  acc_a 0.998 acc_b 0.310 reliance +0.688
[cuda:3] ok     lsb_mlp_m2_r1_s6                                  4.7s  acc_a 1.000 acc_b 0.218 reliance +0.781
[cuda:1] ok     lsb_mlp_m2_r1_s8                                  3.8s  acc_a 0.999 acc_b 0.231 reliance +0.768
[cpu] ok     colour_svm_m2_r1_s9                              77.5s  acc_a 0.986 acc_b 0.892 reliance +0.093
[cuda:0] ok     lsb_mlp_m2_r0.998_s19                            10.5s  acc_a 0.998 acc_b 0.321 reliance +0.676
[cuda:2] ok     lsb_mlp_m2_r0.998_s17                            12.4s  acc_a 0.998 acc_b 0.341 reliance +0.657
[cpu] ok     colour_svm_m2_r1_s8                              86.1s  acc_a 0.999 acc_b 0.398 reliance +0.601
[cuda:3] ok     lsb_mlp_m2_r1_s12                                 5.2s  acc_a 0.999 acc_b 0.209 reliance +0.790
[cuda:2] ok     lsb_mlp_m2_r1_s15                                 3.1s  acc_a 0.999 acc_b 0.226 reliance +0.773
[cuda:1] ok     lsb_mlp_m2_r1_s7                                 10.2s  acc_a 1.000 acc_b 0.205 reliance +0.794
[cuda:3] ok     lsb_mlp_m2_r1_s10                                 8.2s  acc_a 1.000 acc_b 0.214 reliance +0.785
[cuda:2] ok     lsb_mlp_m2_r1_s9                                 10.1s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:0] ok     lsb_mlp_m2_r1_s11                                10.7s  acc_a 1.000 acc_b 0.207 reliance +0.793
[cuda:2] ok     lsb_mlp_m2_r1_s17                                 5.2s  acc_a 0.999 acc_b 0.207 reliance +0.792
[cuda:3] ok     lsb_mlp_m2_r1_s19                                 6.3s  acc_a 0.999 acc_b 0.236 reliance +0.763
[cuda:3] ok     lsb_mlp_m2_r1_s16                                 9.2s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:0] ok     lsb_mlp_m2_r1_s14                                11.9s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:1] ok     lsb_mlp_m2_r1_s13                                14.7s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:0] ok     lsb_mlp_m3_r0.95_s5                               6.9s  acc_a 0.986 acc_b 0.865 reliance +0.121
[cpu] ok     colour_svm_m2_r1_s14                             39.4s  acc_a 1.000 acc_b 0.207 reliance +0.792
[cuda:1] ok     lsb_mlp_m2_r1_s18                                10.9s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:3] ok     lsb_mlp_m3_r0.95_s8                               4.7s  acc_a 0.984 acc_b 0.850 reliance +0.134
[cuda:0] ok     lsb_mlp_m3_r0.95_s9                               4.9s  acc_a 0.986 acc_b 0.857 reliance +0.130
[cuda:2] ok     lsb_mlp_m3_r0.95_s4                              11.1s  acc_a 0.986 acc_b 0.881 reliance +0.105
[cuda:2] ok     lsb_mlp_m3_r0.95_s6                              10.3s  acc_a 0.986 acc_b 0.869 reliance +0.117
[cpu] ok     colour_svm_m2_r1_s16                             27.6s  acc_a 1.000 acc_b 0.265 reliance +0.735
[cpu] ok     colour_svm_m2_r1_s11                             70.6s  acc_a 0.997 acc_b 0.484 reliance +0.512
[cuda:2] ok     lsb_mlp_m3_r0.95_s15                              8.6s  acc_a 0.990 acc_b 0.895 reliance +0.095
[cuda:0] ok     lsb_mlp_m3_r0.95_s11                             12.7s  acc_a 0.989 acc_b 0.872 reliance +0.117
[cuda:1] ok     lsb_mlp_m3_r0.95_s12                             11.8s  acc_a 0.988 acc_b 0.896 reliance +0.092
[cpu] ok     colour_svm_m2_r1_s15                             37.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_mlp_m3_r0.95_s13                             10.2s  acc_a 0.986 acc_b 0.870 reliance +0.115
[cuda:0] ok     lsb_mlp_m3_r0.95_s14                             13.4s  acc_a 0.988 acc_b 0.872 reliance +0.116
[cuda:2] ok     lsb_mlp_m3_r0.95_s16                             14.5s  acc_a 0.987 acc_b 0.884 reliance +0.103
[cpu] ok     colour_svm_m2_r1_s17                             33.8s  acc_a 1.000 acc_b 0.248 reliance +0.752
[cuda:3] ok     lsb_mlp_m3_r0.98_s4                               8.0s  acc_a 0.989 acc_b 0.723 reliance +0.266
[cuda:1] ok     lsb_mlp_m3_r0.95_s10                             21.5s  acc_a 0.988 acc_b 0.878 reliance +0.110
[cpu] ok     colour_svm_m2_r1_s13                             66.3s  acc_a 0.973 acc_b 0.929 reliance +0.044
[cuda:0] ok     lsb_mlp_m3_r0.98_s5                               8.3s  acc_a 0.990 acc_b 0.776 reliance +0.214
[cuda:2] ok     lsb_mlp_m3_r0.95_s17                             14.3s  acc_a 0.982 acc_b 0.839 reliance +0.144
[cuda:3] ok     lsb_mlp_m3_r0.95_s7                              30.2s  acc_a 0.989 acc_b 0.904 reliance +0.085
[cuda:1] ok     lsb_mlp_m3_r0.95_s19                             16.2s  acc_a 0.987 acc_b 0.873 reliance +0.114
[cuda:0] ok     lsb_mlp_m3_r0.98_s9                               6.8s  acc_a 0.992 acc_b 0.750 reliance +0.242
[cuda:0] ok     lsb_mlp_m3_r0.95_s18                             19.6s  acc_a 0.987 acc_b 0.876 reliance +0.111
[cuda:1] ok     lsb_mlp_m3_r0.98_s8                              11.1s  acc_a 0.993 acc_b 0.810 reliance +0.183
[cpu] ok     colour_svm_m3_r0.95_s4                           30.0s  acc_a 0.990 acc_b 0.864 reliance +0.126
[cuda:2] ok     lsb_mlp_m3_r0.98_s6                              17.3s  acc_a 0.990 acc_b 0.791 reliance +0.198
[cuda:3] ok     lsb_mlp_m3_r0.98_s11                              9.9s  acc_a 0.990 acc_b 0.706 reliance +0.284
[cuda:2] ok     lsb_mlp_m3_r0.98_s10                             12.5s  acc_a 0.991 acc_b 0.759 reliance +0.231
[cuda:3] ok     lsb_mlp_m3_r0.98_s7                              18.0s  acc_a 0.993 acc_b 0.812 reliance +0.181
[cuda:1] ok     lsb_mlp_m3_r0.98_s15                              8.3s  acc_a 0.992 acc_b 0.801 reliance +0.190
[cpu] ok     colour_svm_m2_r1_s19                             40.8s  acc_a 1.000 acc_b 0.230 reliance +0.770
[cuda:1] ok     lsb_mlp_m3_r0.98_s12                             17.0s  acc_a 0.991 acc_b 0.780 reliance +0.212
[cuda:2] ok     lsb_mlp_m3_r0.98_s16                             12.9s  acc_a 0.992 acc_b 0.761 reliance +0.231
[cuda:0] ok     lsb_mlp_m3_r0.98_s13                             19.4s  acc_a 0.989 acc_b 0.766 reliance +0.223
[cuda:1] ok     lsb_mlp_m3_r0.99_s4                              11.4s  acc_a 0.993 acc_b 0.689 reliance +0.304
[cuda:1] ok     lsb_mlp_m3_r0.99_s5                               6.8s  acc_a 0.994 acc_b 0.681 reliance +0.313
[cuda:3] ok     lsb_mlp_m3_r0.98_s19                             14.6s  acc_a 0.989 acc_b 0.733 reliance +0.256
[cuda:2] ok     lsb_mlp_m3_r0.98_s18                             15.0s  acc_a 0.991 acc_b 0.763 reliance +0.229
[cuda:0] ok     lsb_mlp_m3_r0.98_s14                             22.8s  acc_a 0.992 acc_b 0.805 reliance +0.187
[cuda:3] ok     lsb_mlp_m3_r0.98_s17                             20.4s  acc_a 0.990 acc_b 0.739 reliance +0.252
[cuda:1] ok     lsb_mlp_m3_r0.99_s8                               7.9s  acc_a 0.992 acc_b 0.669 reliance +0.322
[cpu] ok     colour_svm_m3_r0.95_s5                           55.4s  acc_a 0.985 acc_b 0.920 reliance +0.065
[cuda:1] ok     lsb_mlp_m3_r0.99_s9                               9.9s  acc_a 0.993 acc_b 0.631 reliance +0.362
[cuda:2] ok     lsb_mlp_m3_r0.99_s6                              15.1s  acc_a 0.996 acc_b 0.665 reliance +0.330
[cuda:3] ok     lsb_mlp_m3_r0.99_s10                             14.3s  acc_a 0.994 acc_b 0.676 reliance +0.319
[cuda:0] ok     lsb_mlp_m3_r0.99_s12                             13.2s  acc_a 0.994 acc_b 0.629 reliance +0.364
[cpu] ok     colour_svm_m2_r1_s18                             80.0s  acc_a 0.988 acc_b 0.902 reliance +0.086
[cuda:1] ok     lsb_mlp_m3_r0.99_s15                              7.3s  acc_a 0.994 acc_b 0.723 reliance +0.271
[cuda:3] ok     lsb_mlp_m3_r0.99_s13                             12.8s  acc_a 0.991 acc_b 0.638 reliance +0.353
[cuda:2] ok     lsb_mlp_m3_r0.99_s11                             17.7s  acc_a 0.993 acc_b 0.672 reliance +0.321
[cuda:0] ok     lsb_mlp_m3_r0.99_s7                              21.7s  acc_a 0.993 acc_b 0.678 reliance +0.315
[cuda:1] ok     lsb_mlp_m3_r0.99_s14                             14.7s  acc_a 0.994 acc_b 0.647 reliance +0.347
[cuda:2] ok     lsb_mlp_m3_r0.995_s5                              3.9s  acc_a 0.995 acc_b 0.416 reliance +0.578
[cuda:2] ok     lsb_mlp_m3_r0.99_s16                             11.7s  acc_a 0.994 acc_b 0.684 reliance +0.309
[cuda:0] ok     lsb_mlp_m3_r0.99_s18                              8.1s  acc_a 0.991 acc_b 0.610 reliance +0.380
[cpu] ok     colour_svm_m3_r0.95_s6                           64.2s  acc_a 0.989 acc_b 0.894 reliance +0.095
[cuda:3] ok     lsb_mlp_m3_r0.995_s4                              7.5s  acc_a 0.995 acc_b 0.508 reliance +0.487
[cuda:2] ok     lsb_mlp_m3_r0.995_s9                              4.0s  acc_a 0.995 acc_b 0.412 reliance +0.582
[cuda:1] ok     lsb_mlp_m3_r0.99_s19                             11.2s  acc_a 0.993 acc_b 0.676 reliance +0.317
[cuda:0] ok     lsb_mlp_m3_r0.995_s6                              9.5s  acc_a 0.996 acc_b 0.514 reliance +0.482
[cuda:2] ok     lsb_mlp_m3_r0.995_s8                              7.7s  acc_a 0.996 acc_b 0.552 reliance +0.444
[cuda:1] ok     lsb_mlp_m3_r0.995_s7                              9.9s  acc_a 0.996 acc_b 0.497 reliance +0.499
[cuda:3] ok     lsb_mlp_m3_r0.99_s17                             16.6s  acc_a 0.995 acc_b 0.653 reliance +0.342
[cpu] ok     colour_svm_m3_r0.95_s10                          44.4s  acc_a 0.983 acc_b 0.761 reliance +0.223
[cuda:2] ok     lsb_mlp_m3_r0.995_s12                             6.8s  acc_a 0.995 acc_b 0.488 reliance +0.507
[cuda:3] ok     lsb_mlp_m3_r0.995_s11                            12.0s  acc_a 0.994 acc_b 0.530 reliance +0.464
[cuda:1] ok     lsb_mlp_m3_r0.995_s13                             9.3s  acc_a 0.994 acc_b 0.467 reliance +0.527
[cuda:2] ok     lsb_mlp_m3_r0.995_s15                             7.6s  acc_a 0.996 acc_b 0.565 reliance +0.431
[cuda:1] ok     lsb_mlp_m3_r0.995_s16                             9.4s  acc_a 0.996 acc_b 0.502 reliance +0.494
[cuda:0] ok     lsb_mlp_m3_r0.995_s14                            12.2s  acc_a 0.995 acc_b 0.497 reliance +0.497
[cuda:3] ok     lsb_mlp_m3_r0.995_s17                            10.4s  acc_a 0.995 acc_b 0.452 reliance +0.543
[cuda:2] ok     lsb_mlp_m3_r0.995_s18                             9.2s  acc_a 0.996 acc_b 0.511 reliance +0.484
[cuda:2] ok     lsb_mlp_m3_r0.998_s5                              7.6s  acc_a 0.998 acc_b 0.353 reliance +0.645
[cuda:0] ok     lsb_mlp_m3_r0.995_s10                            21.9s  acc_a 0.996 acc_b 0.566 reliance +0.430
[cuda:2] ok     lsb_mlp_m3_r0.998_s9                              3.5s  acc_a 0.997 acc_b 0.276 reliance +0.721
[cuda:3] ok     lsb_mlp_m3_r0.998_s8                              5.1s  acc_a 0.998 acc_b 0.343 reliance +0.655
[cuda:1] ok     lsb_mlp_m3_r0.998_s4                              9.9s  acc_a 0.998 acc_b 0.324 reliance +0.673
[cuda:1] ok     lsb_mlp_m3_r0.998_s6                              7.4s  acc_a 0.996 acc_b 0.310 reliance +0.686
[cpu] ok     colour_svm_m3_r0.95_s12                          33.3s  acc_a 0.986 acc_b 0.816 reliance +0.170
[cpu] ok     colour_svm_m3_r0.95_s7                           83.0s  acc_a 0.986 acc_b 0.919 reliance +0.067
[cuda:0] ok     lsb_mlp_m3_r0.998_s7                             10.2s  acc_a 0.997 acc_b 0.289 reliance +0.708
[cpu] ok     colour_svm_m3_r0.95_s8                           79.9s  acc_a 0.992 acc_b 0.915 reliance +0.077
[cuda:2] ok     lsb_mlp_m3_r0.998_s10                             7.1s  acc_a 0.997 acc_b 0.315 reliance +0.682
[cuda:0] ok     lsb_mlp_m3_r0.998_s11                             7.4s  acc_a 0.996 acc_b 0.295 reliance +0.702
[cuda:3] ok     lsb_mlp_m3_r0.998_s13                             7.1s  acc_a 0.997 acc_b 0.259 reliance +0.737
[cuda:1] ok     lsb_mlp_m3_r0.998_s15                             6.1s  acc_a 0.998 acc_b 0.404 reliance +0.593
[cuda:3] ok     lsb_mlp_m3_r0.995_s19                            20.4s  acc_a 0.996 acc_b 0.550 reliance +0.447
[cpu] ok     colour_svm_m3_r0.95_s9                           75.9s  acc_a 0.981 acc_b 0.925 reliance +0.056
[cuda:0] ok     lsb_mlp_m3_r0.998_s18                             5.2s  acc_a 0.997 acc_b 0.351 reliance +0.646
[cuda:0] ok     lsb_mlp_m3_r0.998_s16                             8.7s  acc_a 0.998 acc_b 0.337 reliance +0.661
[cuda:3] ok     lsb_mlp_m3_r0.998_s19                             8.9s  acc_a 0.996 acc_b 0.319 reliance +0.677
[cuda:1] ok     lsb_mlp_m3_r0.998_s14                            16.0s  acc_a 0.998 acc_b 0.343 reliance +0.655
[cuda:3] ok     lsb_mlp_m3_r1_s5                                  6.4s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cuda:0] ok     lsb_mlp_m3_r1_s6                                  6.4s  acc_a 1.000 acc_b 0.220 reliance +0.779
[cuda:2] ok     lsb_mlp_m3_r0.998_s12                            19.6s  acc_a 0.998 acc_b 0.357 reliance +0.641
[cuda:1] ok     lsb_mlp_m3_r1_s4                                 12.6s  acc_a 1.000 acc_b 0.201 reliance +0.798
[cuda:2] ok     lsb_mlp_m3_r0.998_s17                            16.2s  acc_a 0.998 acc_b 0.317 reliance +0.681
[cuda:3] ok     lsb_mlp_m3_r1_s8                                  5.9s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cuda:1] ok     lsb_mlp_m3_r1_s9                                  6.7s  acc_a 0.999 acc_b 0.208 reliance +0.791
[cuda:3] ok     lsb_mlp_m3_r1_s10                                 6.9s  acc_a 0.999 acc_b 0.213 reliance +0.786
[cuda:3] ok     lsb_mlp_m3_r1_s15                                 3.2s  acc_a 1.000 acc_b 0.233 reliance +0.766
[cuda:0] ok     lsb_mlp_m3_r1_s7                                 12.2s  acc_a 0.999 acc_b 0.202 reliance +0.798
[cuda:0] ok     lsb_mlp_m3_r1_s11                                 8.3s  acc_a 1.000 acc_b 0.201 reliance +0.798
[cpu] ok     colour_svm_m3_r0.95_s14                          44.2s  acc_a 0.993 acc_b 0.901 reliance +0.092
[cuda:1] ok     lsb_mlp_m3_r1_s16                                 7.7s  acc_a 1.000 acc_b 0.208 reliance +0.792
[cpu] ok     colour_svm_m3_r0.95_s11                          70.9s  acc_a 0.990 acc_b 0.909 reliance +0.081
[cuda:0] ok     lsb_mlp_m3_r1_s19                                 6.8s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:2] ok     lsb_mlp_m3_r1_s12                                12.8s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:1] ok     lsb_mlp_m3_r1_s13                                12.5s  acc_a 0.999 acc_b 0.211 reliance +0.788
[cuda:3] ok     lsb_mlp_m3_r1_s18                                 7.7s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:3] ok     lsb_mlp_m3_r1_s17                                11.6s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:2] ok     lsb_mlp_m3_r1_s14                                13.8s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cpu] ok     colour_svm_m3_r0.95_s16                          33.4s  acc_a 0.989 acc_b 0.867 reliance +0.122
[cpu] ok     colour_svm_m3_r0.95_s17                          34.5s  acc_a 0.988 acc_b 0.824 reliance +0.163
[cpu] ok     colour_svm_m3_r0.95_s13                          65.2s  acc_a 0.969 acc_b 0.933 reliance +0.036
[cuda:0] ok     lsb_resnet_linear_m0_r0.95_s4                    19.3s  acc_a 0.967 acc_b 0.942 reliance +0.024
[cuda:1] ok     lsb_resnet_linear_m0_r0.95_s8                    13.6s  acc_a 0.963 acc_b 0.960 reliance +0.004
[cpu] ok     colour_svm_m3_r0.95_s15                          55.4s  acc_a 0.991 acc_b 0.869 reliance +0.122
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s10                   22.5s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s9                    25.5s  acc_a 0.965 acc_b 0.960 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.95_s7                    26.0s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m0_r0.95_s11                   23.6s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.95_s5                    32.0s  acc_a 0.970 acc_b 0.951 reliance +0.020
[cuda:0] ok     lsb_resnet_linear_m0_r0.95_s6                    33.9s  acc_a 0.970 acc_b 0.949 reliance +0.021
[cpu] ok     colour_svm_m3_r0.98_s4                           34.7s  acc_a 0.993 acc_b 0.742 reliance +0.251
[cuda:0] ok     lsb_resnet_linear_m0_r0.95_s12                   27.1s  acc_a 0.963 acc_b 0.957 reliance +0.006
[cuda:2] ok     lsb_resnet_linear_m0_r0.95_s16                   14.3s  acc_a 0.965 acc_b 0.959 reliance +0.006
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s15                   15.3s  acc_a 0.963 acc_b 0.959 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m0_r0.95_s18                   12.4s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m0_r0.95_s17                   17.2s  acc_a 0.967 acc_b 0.945 reliance +0.022
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s14                   18.9s  acc_a 0.968 acc_b 0.948 reliance +0.020
[cpu] ok     colour_svm_m3_r0.95_s19                          51.0s  acc_a 0.986 acc_b 0.806 reliance +0.180
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s8                     7.9s  acc_a 0.960 acc_b 0.954 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m0_r0.95_s19                   19.0s  acc_a 0.962 acc_b 0.956 reliance +0.006
[cuda:3] ok     lsb_resnet_linear_m0_r0.98_s9                     9.1s  acc_a 0.965 acc_b 0.961 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.95_s13                   39.9s  acc_a 0.971 acc_b 0.951 reliance +0.020
[cuda:1] ok     lsb_resnet_linear_m0_r0.98_s7                    11.3s  acc_a 0.961 acc_b 0.955 reliance +0.006
[cuda:0] ok     lsb_resnet_linear_m0_r0.98_s4                    20.6s  acc_a 0.970 acc_b 0.945 reliance +0.024
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s10                   10.7s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r0.98_s11                    9.7s  acc_a 0.959 acc_b 0.955 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m0_r0.98_s6                    23.0s  acc_a 0.971 acc_b 0.947 reliance +0.024
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s5                    26.0s  acc_a 0.971 acc_b 0.945 reliance +0.027
[cuda:3] ok     lsb_resnet_linear_m0_r0.98_s12                   14.5s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cpu] ok     colour_svm_m3_r0.98_s5                           68.6s  acc_a 0.988 acc_b 0.904 reliance +0.084
[cuda:3] ok     lsb_resnet_linear_m0_r0.98_s18                    8.9s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r0.98_s15                   14.1s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s16                   12.6s  acc_a 0.964 acc_b 0.960 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s19                    9.6s  acc_a 0.962 acc_b 0.956 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m0_r0.98_s14                   25.5s  acc_a 0.972 acc_b 0.946 reliance +0.026
[cuda:0] ok     lsb_resnet_linear_m0_r0.98_s17                   17.6s  acc_a 0.969 acc_b 0.944 reliance +0.025
[cpu] ok     colour_svm_m3_r0.98_s6                           73.6s  acc_a 0.994 acc_b 0.832 reliance +0.162
[cuda:1] ok     lsb_resnet_linear_m0_r0.98_s13                   28.1s  acc_a 0.971 acc_b 0.947 reliance +0.024
[cuda:2] ok     lsb_resnet_linear_m0_r0.99_s8                     6.9s  acc_a 0.960 acc_b 0.954 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m0_r0.99_s4                    17.4s  acc_a 0.970 acc_b 0.944 reliance +0.027
[cpu] ok     colour_svm_m3_r0.98_s10                          37.4s  acc_a 0.988 acc_b 0.548 reliance +0.440
[cuda:2] ok     lsb_resnet_linear_m0_r0.99_s7                    11.9s  acc_a 0.963 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s10                    6.8s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.99_s11                    8.8s  acc_a 0.960 acc_b 0.954 reliance +0.006
[cpu] ok     colour_svm_m3_r0.98_s7                           81.0s  acc_a 0.989 acc_b 0.901 reliance +0.088
[cuda:1] ok     lsb_resnet_linear_m0_r0.99_s9                    12.3s  acc_a 0.965 acc_b 0.959 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.99_s12                   11.4s  acc_a 0.963 acc_b 0.957 reliance +0.006
[cpu] ok     colour_svm_m3_r0.98_s8                           71.5s  acc_a 0.994 acc_b 0.855 reliance +0.139
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s6                    23.8s  acc_a 0.972 acc_b 0.945 reliance +0.027
[cuda:3] ok     lsb_resnet_linear_m0_r0.99_s5                    25.4s  acc_a 0.974 acc_b 0.946 reliance +0.028
[cpu] ok     colour_svm_m3_r0.98_s9                           66.1s  acc_a 0.983 acc_b 0.918 reliance +0.065
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s15                   15.1s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.99_s18                   10.9s  acc_a 0.960 acc_b 0.955 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m0_r0.99_s16                   15.8s  acc_a 0.965 acc_b 0.960 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s19                    9.8s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.99_s17                   16.8s  acc_a 0.969 acc_b 0.943 reliance +0.026
[cuda:2] ok     lsb_resnet_linear_m0_r0.99_s14                   24.6s  acc_a 0.972 acc_b 0.944 reliance +0.027
[cpu] ok     colour_svm_m3_r0.98_s12                          31.8s  acc_a 0.992 acc_b 0.679 reliance +0.314
[cuda:3] ok     lsb_resnet_linear_m0_r0.99_s13                   29.2s  acc_a 0.972 acc_b 0.947 reliance +0.025
[cuda:1] ok     lsb_resnet_linear_m0_r0.995_s7                    7.9s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s8                   10.9s  acc_a 0.962 acc_b 0.956 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m0_r0.995_s9                   11.0s  acc_a 0.965 acc_b 0.961 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m0_r0.995_s4                   23.8s  acc_a 0.971 acc_b 0.941 reliance +0.029
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s10                  10.9s  acc_a 0.962 acc_b 0.956 reliance +0.006
[cuda:3] ok     lsb_resnet_linear_m0_r0.995_s11                  10.0s  acc_a 0.960 acc_b 0.954 reliance +0.006
[cpu] ok     colour_svm_m3_r0.98_s16                          25.3s  acc_a 0.995 acc_b 0.780 reliance +0.215
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s5                   23.7s  acc_a 0.971 acc_b 0.945 reliance +0.026
[cpu] ok     colour_svm_m3_r0.98_s14                          38.6s  acc_a 0.993 acc_b 0.808 reliance +0.185
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s6                   24.7s  acc_a 0.971 acc_b 0.944 reliance +0.027
[cuda:1] ok     lsb_resnet_linear_m0_r0.995_s12                  16.2s  acc_a 0.963 acc_b 0.956 reliance +0.007
[cpu] ok     colour_svm_m3_r0.98_s15                          36.8s  acc_a 0.993 acc_b 0.741 reliance +0.252
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s16                  12.3s  acc_a 0.965 acc_b 0.960 reliance +0.004
[cpu] ok     colour_svm_m3_r0.98_s11                          62.5s  acc_a 0.993 acc_b 0.859 reliance +0.134
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s18                  10.4s  acc_a 0.960 acc_b 0.955 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m0_r0.995_s14                  17.5s  acc_a 0.970 acc_b 0.944 reliance +0.026
[cuda:3] ok     lsb_resnet_linear_m0_r0.995_s15                  16.7s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cpu] ok     colour_svm_m3_r0.98_s17                          27.4s  acc_a 0.992 acc_b 0.696 reliance +0.296
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s19                  10.4s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m0_r0.995_s17                  17.4s  acc_a 0.969 acc_b 0.943 reliance +0.026
[cpu] ok     colour_svm_m3_r0.98_s13                          57.8s  acc_a 0.971 acc_b 0.933 reliance +0.038
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s13                  24.7s  acc_a 0.972 acc_b 0.947 reliance +0.025
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s7                   11.2s  acc_a 0.961 acc_b 0.956 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m0_r0.998_s8                    9.6s  acc_a 0.962 acc_b 0.956 reliance +0.006
[cuda:0] ok     lsb_resnet_linear_m0_r0.998_s11                   7.3s  acc_a 0.960 acc_b 0.955 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s4                   21.9s  acc_a 0.970 acc_b 0.941 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m0_r0.998_s10                  11.0s  acc_a 0.962 acc_b 0.956 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.998_s9                   16.5s  acc_a 0.965 acc_b 0.961 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.998_s5                   24.2s  acc_a 0.971 acc_b 0.947 reliance +0.025
[cpu] ok     colour_svm_m3_r0.99_s4                           26.4s  acc_a 0.994 acc_b 0.602 reliance +0.392
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s12                  12.3s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m0_r0.998_s6                   27.1s  acc_a 0.972 acc_b 0.944 reliance +0.028
[cuda:3] ok     lsb_resnet_linear_m0_r0.998_s16                  13.2s  acc_a 0.965 acc_b 0.959 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s15                  13.3s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cpu] ok     colour_svm_m3_r0.98_s19                          38.3s  acc_a 0.989 acc_b 0.607 reliance +0.383
[cuda:2] ok     lsb_resnet_linear_m0_r0.998_s18                  12.6s  acc_a 0.960 acc_b 0.955 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s19                  10.9s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m0_r0.998_s14                  20.7s  acc_a 0.971 acc_b 0.943 reliance +0.028
[cuda:3] ok     lsb_resnet_linear_m0_r0.998_s13                  25.5s  acc_a 0.972 acc_b 0.947 reliance +0.026
[cuda:2] ok     lsb_resnet_linear_m0_r0.998_s17                  18.0s  acc_a 0.969 acc_b 0.943 reliance +0.026
[cuda:2] ok     lsb_resnet_linear_m0_r1_s7                        7.7s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r1_s8                        8.0s  acc_a 0.960 acc_b 0.954 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m0_r1_s4                       19.5s  acc_a 0.970 acc_b 0.945 reliance +0.026
[cuda:2] ok     lsb_resnet_linear_m0_r1_s11                       8.1s  acc_a 0.960 acc_b 0.954 reliance +0.005
[cpu] ok     colour_svm_m3_r0.99_s5                           49.3s  acc_a 0.990 acc_b 0.900 reliance +0.090
[cuda:0] ok     lsb_resnet_linear_m0_r1_s9                       15.0s  acc_a 0.965 acc_b 0.960 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m0_r1_s10                      13.9s  acc_a 0.962 acc_b 0.955 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m0_r1_s6                       24.2s  acc_a 0.972 acc_b 0.945 reliance +0.026
[cuda:3] ok     lsb_resnet_linear_m0_r1_s5                       24.6s  acc_a 0.972 acc_b 0.942 reliance +0.029
[cuda:2] ok     lsb_resnet_linear_m0_r1_s12                      11.5s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cpu] ok     colour_svm_m3_r0.98_s18                          69.2s  acc_a 0.986 acc_b 0.918 reliance +0.068
[cuda:2] ok     lsb_resnet_linear_m0_r1_s15                      12.8s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m3_r0.99_s6                           56.7s  acc_a 0.996 acc_b 0.765 reliance +0.231
[cuda:1] ok     lsb_resnet_linear_m0_r1_s18                      11.9s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r1_s14                      19.8s  acc_a 0.971 acc_b 0.944 reliance +0.027
[cuda:0] ok     lsb_resnet_linear_m0_r1_s16                      16.0s  acc_a 0.965 acc_b 0.959 reliance +0.006
[cuda:3] ok     lsb_resnet_linear_m0_r1_s17                      17.5s  acc_a 0.969 acc_b 0.944 reliance +0.026
[cuda:3] ok     lsb_resnet_linear_m0_r1_s19                      15.3s  acc_a 0.962 acc_b 0.958 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m0_r1_s13                      28.1s  acc_a 0.972 acc_b 0.946 reliance +0.026
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s8                     7.7s  acc_a 0.959 acc_b 0.955 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m1_r0.95_s4                    20.0s  acc_a 0.972 acc_b 0.945 reliance +0.027
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s7                    10.6s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.95_s10                    8.1s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cpu] ok     colour_svm_m3_r0.99_s7                           72.4s  acc_a 0.990 acc_b 0.907 reliance +0.083
[cuda:1] ok     lsb_resnet_linear_m1_r0.95_s11                   11.0s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m1_r0.95_s9                    13.8s  acc_a 0.964 acc_b 0.960 reliance +0.004
[cpu] ok     colour_svm_m3_r0.99_s10                          36.8s  acc_a 0.991 acc_b 0.376 reliance +0.615
[cuda:2] ok     lsb_resnet_linear_m1_r0.95_s5                    25.3s  acc_a 0.973 acc_b 0.950 reliance +0.024
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s12                   14.0s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.95_s15                   11.7s  acc_a 0.962 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m3_r0.99_s12                          29.8s  acc_a 0.994 acc_b 0.526 reliance +0.468
[cuda:1] ok     lsb_resnet_linear_m1_r0.95_s6                    25.1s  acc_a 0.973 acc_b 0.949 reliance +0.024
[cpu] ok     colour_svm_m3_r0.99_s8                           69.7s  acc_a 0.995 acc_b 0.784 reliance +0.211
[cuda:1] ok     lsb_resnet_linear_m1_r0.95_s16                   12.3s  acc_a 0.963 acc_b 0.961 reliance +0.002
[cpu] ok     colour_svm_m3_r0.99_s9                           63.5s  acc_a 0.985 acc_b 0.907 reliance +0.078
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s14                   19.2s  acc_a 0.972 acc_b 0.948 reliance +0.024
[cuda:2] ok     lsb_resnet_linear_m1_r0.95_s18                   15.2s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s19                   13.4s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.95_s13                   27.6s  acc_a 0.973 acc_b 0.950 reliance +0.022
[cuda:3] ok     lsb_resnet_linear_m1_r0.95_s17                   19.4s  acc_a 0.972 acc_b 0.945 reliance +0.028
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s8                     7.7s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s7                    11.9s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.98_s4                    22.5s  acc_a 0.974 acc_b 0.944 reliance +0.029
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s10                   11.5s  acc_a 0.961 acc_b 0.955 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m1_r0.98_s11                   12.5s  acc_a 0.962 acc_b 0.958 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s9                    13.6s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s12                    8.5s  acc_a 0.959 acc_b 0.956 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r0.98_s5                    28.4s  acc_a 0.976 acc_b 0.946 reliance +0.030
[cpu] ok     colour_svm_m3_r0.99_s16                          26.3s  acc_a 0.995 acc_b 0.677 reliance +0.318
[cpu] ok     colour_svm_m3_r0.99_s11                          62.1s  acc_a 0.994 acc_b 0.792 reliance +0.201
[cpu] ok     colour_svm_m3_r0.99_s17                          26.9s  acc_a 0.995 acc_b 0.565 reliance +0.430
[cuda:1] ok     lsb_resnet_linear_m1_r0.98_s6                    27.4s  acc_a 0.974 acc_b 0.945 reliance +0.029
[cpu] ok     colour_svm_m3_r0.99_s14                          39.4s  acc_a 0.996 acc_b 0.716 reliance +0.280
[cuda:3] ok     lsb_resnet_linear_m1_r0.98_s16                   10.4s  acc_a 0.964 acc_b 0.960 reliance +0.004
[cpu] ok     colour_svm_m3_r0.99_s15                          37.6s  acc_a 0.995 acc_b 0.594 reliance +0.401
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s18                   11.8s  acc_a 0.962 acc_b 0.959 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s15                   15.6s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r0.98_s19                   11.0s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s13                   23.2s  acc_a 0.975 acc_b 0.945 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m1_r0.98_s14                   22.0s  acc_a 0.976 acc_b 0.945 reliance +0.031
[cpu] ok     colour_svm_m3_r0.99_s13                          56.4s  acc_a 0.972 acc_b 0.928 reliance +0.044
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s17                   23.2s  acc_a 0.974 acc_b 0.940 reliance +0.035
[cuda:2] ok     lsb_resnet_linear_m1_r0.99_s7                    10.0s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m1_r0.99_s8                    11.2s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m1_r0.99_s9                    12.7s  acc_a 0.963 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r0.99_s4                    22.8s  acc_a 0.975 acc_b 0.940 reliance +0.035
[cpu] ok     colour_svm_m3_r0.995_s4                          25.6s  acc_a 0.996 acc_b 0.445 reliance +0.551
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s10                   14.9s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s5                    23.3s  acc_a 0.974 acc_b 0.944 reliance +0.030
[cuda:0] ok     lsb_resnet_linear_m1_r0.99_s11                   10.6s  acc_a 0.962 acc_b 0.956 reliance +0.006
[cuda:2] ok     lsb_resnet_linear_m1_r0.99_s6                    26.8s  acc_a 0.976 acc_b 0.944 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m1_r0.99_s12                   15.8s  acc_a 0.961 acc_b 0.955 reliance +0.005
[cpu] ok     colour_svm_m3_r0.99_s19                          39.7s  acc_a 0.993 acc_b 0.444 reliance +0.549
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s16                   13.9s  acc_a 0.964 acc_b 0.960 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.99_s19                    9.2s  acc_a 0.962 acc_b 0.957 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m1_r0.99_s15                   19.3s  acc_a 0.964 acc_b 0.960 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.99_s18                   15.1s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m1_r0.99_s14                   21.7s  acc_a 0.975 acc_b 0.944 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m1_r0.99_s13                   24.9s  acc_a 0.974 acc_b 0.942 reliance +0.033
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s17                   18.2s  acc_a 0.974 acc_b 0.935 reliance +0.039
[cuda:0] ok     lsb_resnet_linear_m1_r0.995_s8                    7.0s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s11                   7.7s  acc_a 0.958 acc_b 0.954 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m1_r0.995_s4                   19.9s  acc_a 0.975 acc_b 0.934 reliance +0.041
[cpu] ok     colour_svm_m3_r0.995_s5                          51.0s  acc_a 0.991 acc_b 0.902 reliance +0.088
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s10                  10.9s  acc_a 0.961 acc_b 0.956 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s7                   13.0s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.995_s9                   12.7s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.995_s12                   9.9s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cpu] ok     colour_svm_m3_r0.995_s6                          56.5s  acc_a 0.996 acc_b 0.671 reliance +0.325
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s5                   22.2s  acc_a 0.975 acc_b 0.943 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m1_r0.995_s6                   25.0s  acc_a 0.975 acc_b 0.942 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s16                  12.4s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s15                  12.9s  acc_a 0.962 acc_b 0.958 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m1_r0.995_s18                  12.2s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cpu] ok     colour_svm_m3_r0.99_s18                          73.9s  acc_a 0.987 acc_b 0.914 reliance +0.073
[cuda:2] ok     lsb_resnet_linear_m1_r0.995_s14                  22.2s  acc_a 0.973 acc_b 0.945 reliance +0.028
[cuda:0] ok     lsb_resnet_linear_m1_r0.995_s17                  20.3s  acc_a 0.973 acc_b 0.936 reliance +0.037
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s19                  15.5s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s13                  25.4s  acc_a 0.975 acc_b 0.945 reliance +0.030
[cpu] ok     colour_svm_m3_r0.995_s7                          68.3s  acc_a 0.991 acc_b 0.902 reliance +0.089
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s7                   12.5s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.998_s11                   6.2s  acc_a 0.958 acc_b 0.954 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s8                   11.1s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.998_s10                  10.3s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s9                   12.6s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m3_r0.995_s10                         36.6s  acc_a 0.995 acc_b 0.283 reliance +0.712
[cpu] ok     colour_svm_m3_r0.995_s8                          64.1s  acc_a 0.997 acc_b 0.702 reliance +0.294
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s4                   23.3s  acc_a 0.974 acc_b 0.938 reliance +0.036
[cuda:1] ok     lsb_resnet_linear_m1_r0.998_s5                   26.6s  acc_a 0.976 acc_b 0.945 reliance +0.031
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s12                  11.3s  acc_a 0.961 acc_b 0.956 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m1_r0.998_s6                   28.9s  acc_a 0.975 acc_b 0.942 reliance +0.033
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s16                  11.2s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m3_r0.995_s12                         28.9s  acc_a 0.996 acc_b 0.347 reliance +0.649
[cuda:3] ok     lsb_resnet_linear_m1_r0.998_s13                  21.8s  acc_a 0.975 acc_b 0.944 reliance +0.032
[cuda:1] ok     lsb_resnet_linear_m1_r0.998_s18                  12.2s  acc_a 0.963 acc_b 0.956 reliance +0.006
[cpu] ok     colour_svm_m3_r0.995_s9                          68.6s  acc_a 0.986 acc_b 0.906 reliance +0.079
[cuda:3] ok     lsb_resnet_linear_m1_r0.998_s15                  18.6s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s19                  12.6s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s17                  23.4s  acc_a 0.975 acc_b 0.938 reliance +0.037
[cuda:3] ok     lsb_resnet_linear_m1_r1_s8                        7.0s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s14                  30.4s  acc_a 0.977 acc_b 0.938 reliance +0.038
[cuda:1] ok     lsb_resnet_linear_m1_r1_s4                       19.8s  acc_a 0.975 acc_b 0.936 reliance +0.039
[cuda:1] ok     lsb_resnet_linear_m1_r1_s7                       13.6s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m1_r1_s11                       8.3s  acc_a 0.958 acc_b 0.954 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m1_r1_s9                       15.2s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r1_s10                       9.2s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cpu] ok     colour_svm_m3_r0.995_s15                         34.9s  acc_a 0.996 acc_b 0.412 reliance +0.584
[cuda:0] ok     lsb_resnet_linear_m1_r1_s5                       24.7s  acc_a 0.977 acc_b 0.942 reliance +0.034
[cpu] ok     colour_svm_m3_r0.995_s16                         25.5s  acc_a 0.997 acc_b 0.552 reliance +0.445
[cuda:2] ok     lsb_resnet_linear_m1_r1_s12                      10.4s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cpu] ok     colour_svm_m3_r0.995_s11                         66.1s  acc_a 0.995 acc_b 0.715 reliance +0.281
[cpu] ok     colour_svm_m3_r0.995_s14                         38.6s  acc_a 0.998 acc_b 0.579 reliance +0.419
[cuda:3] ok     lsb_resnet_linear_m1_r1_s6                       24.8s  acc_a 0.976 acc_b 0.939 reliance +0.037
[cpu] ok     colour_svm_m3_r0.995_s17                         26.5s  acc_a 0.996 acc_b 0.447 reliance +0.549
[cuda:0] ok     lsb_resnet_linear_m1_r1_s18                      10.2s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m1_r1_s16                      13.4s  acc_a 0.964 acc_b 0.959 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m1_r1_s15                      14.4s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     colour_svm_m3_r0.995_s13                         57.3s  acc_a 0.972 acc_b 0.929 reliance +0.044
[cuda:2] ok     lsb_resnet_linear_m1_r1_s19                      16.0s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r1_s17                      20.6s  acc_a 0.975 acc_b 0.936 reliance +0.038
[cuda:1] ok     lsb_resnet_linear_m1_r1_s13                      31.2s  acc_a 0.975 acc_b 0.944 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m1_r1_s14                      28.0s  acc_a 0.977 acc_b 0.942 reliance +0.035
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s7                    13.9s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r0.95_s8                     8.7s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     colour_svm_m3_r0.998_s4                          26.4s  acc_a 0.998 acc_b 0.265 reliance +0.733
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s4                    23.5s  acc_a 0.972 acc_b 0.948 reliance +0.024
[cuda:1] ok     lsb_resnet_linear_m2_r0.95_s10                    8.1s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r0.95_s9                    13.3s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m2_r0.95_s11                    9.9s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s12                    7.5s  acc_a 0.958 acc_b 0.956 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m2_r0.95_s5                    23.1s  acc_a 0.972 acc_b 0.948 reliance +0.023
[cpu] ok     colour_svm_m3_r0.995_s19                         39.2s  acc_a 0.995 acc_b 0.322 reliance +0.674
[cuda:0] ok     lsb_resnet_linear_m2_r0.95_s6                    29.8s  acc_a 0.972 acc_b 0.948 reliance +0.024
[cuda:1] ok     lsb_resnet_linear_m2_r0.95_s15                   11.6s  acc_a 0.961 acc_b 0.959 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m2_r0.95_s19                    9.9s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s18                   10.8s  acc_a 0.962 acc_b 0.960 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r0.95_s16                   12.9s  acc_a 0.962 acc_b 0.961 reliance +0.001
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s14                   20.1s  acc_a 0.971 acc_b 0.950 reliance +0.021
[cuda:2] ok     lsb_resnet_linear_m2_r0.95_s13                   23.8s  acc_a 0.974 acc_b 0.952 reliance +0.022
[cuda:1] ok     lsb_resnet_linear_m2_r0.95_s17                   19.7s  acc_a 0.970 acc_b 0.945 reliance +0.025
[cpu] ok     colour_svm_m3_r0.998_s5                          50.1s  acc_a 0.991 acc_b 0.901 reliance +0.090
[cuda:2] ok     lsb_resnet_linear_m2_r0.98_s8                     8.8s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r0.98_s7                    11.0s  acc_a 0.961 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r0.98_s10                    7.8s  acc_a 0.959 acc_b 0.957 reliance +0.002
[cpu] ok     colour_svm_m3_r0.998_s6                          53.8s  acc_a 0.998 acc_b 0.587 reliance +0.411
[cuda:0] ok     lsb_resnet_linear_m2_r0.98_s4                    21.4s  acc_a 0.974 acc_b 0.942 reliance +0.032
[cuda:3] ok     lsb_resnet_linear_m2_r0.98_s9                    13.2s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r0.98_s12                   10.0s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s11                   14.0s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m3_r0.995_s18                         67.3s  acc_a 0.988 acc_b 0.913 reliance +0.075
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s5                    24.3s  acc_a 0.973 acc_b 0.948 reliance +0.025
[cuda:0] ok     lsb_resnet_linear_m2_r0.98_s6                    27.0s  acc_a 0.975 acc_b 0.945 reliance +0.030
[cuda:0] ok     lsb_resnet_linear_m2_r0.98_s15                   12.7s  acc_a 0.961 acc_b 0.960 reliance +0.001
[cuda:3] ok     lsb_resnet_linear_m2_r0.98_s13                   20.3s  acc_a 0.972 acc_b 0.949 reliance +0.023
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s19                    8.9s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r0.98_s16                   14.2s  acc_a 0.963 acc_b 0.961 reliance +0.002
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s18                   10.4s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r0.98_s14                   20.9s  acc_a 0.973 acc_b 0.945 reliance +0.028
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s8                     6.3s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s7                     9.4s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r0.98_s17                   25.8s  acc_a 0.972 acc_b 0.940 reliance +0.031
[cuda:2] ok     lsb_resnet_linear_m2_r0.99_s10                   10.8s  acc_a 0.960 acc_b 0.957 reliance +0.002
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s9                    13.2s  acc_a 0.964 acc_b 0.961 reliance +0.003
[cpu] ok     colour_svm_m3_r0.998_s10                         37.6s  acc_a 0.998 acc_b 0.245 reliance +0.753
[cpu] ok     colour_svm_m3_r0.998_s7                          76.8s  acc_a 0.991 acc_b 0.902 reliance +0.089
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s12                    7.8s  acc_a 0.958 acc_b 0.955 reliance +0.004
[cpu] ok     colour_svm_m3_r0.998_s12                         27.0s  acc_a 0.998 acc_b 0.217 reliance +0.780
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s11                   10.7s  acc_a 0.961 acc_b 0.957 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m2_r0.99_s4                    25.8s  acc_a 0.973 acc_b 0.941 reliance +0.031
[cpu] ok     colour_svm_m3_r0.998_s8                          70.3s  acc_a 0.997 acc_b 0.602 reliance +0.395
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s6                    25.3s  acc_a 0.976 acc_b 0.950 reliance +0.026
[cuda:0] ok     lsb_resnet_linear_m2_r0.99_s5                    25.9s  acc_a 0.973 acc_b 0.947 reliance +0.026
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s15                   11.3s  acc_a 0.961 acc_b 0.959 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s16                   11.6s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m2_r0.99_s18                   10.9s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cpu] ok     colour_svm_m3_r0.998_s9                          70.5s  acc_a 0.986 acc_b 0.902 reliance +0.084
[cuda:2] ok     lsb_resnet_linear_m2_r0.99_s14                   21.0s  acc_a 0.973 acc_b 0.945 reliance +0.028
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s19                   10.9s  acc_a 0.959 acc_b 0.955 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s17                   23.5s  acc_a 0.971 acc_b 0.935 reliance +0.036
[cuda:2] ok     lsb_resnet_linear_m2_r0.99_s13                   28.0s  acc_a 0.974 acc_b 0.948 reliance +0.027
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s7                   13.7s  acc_a 0.962 acc_b 0.957 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s4                   21.1s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m2_r0.995_s5                   22.6s  acc_a 0.973 acc_b 0.944 reliance +0.029
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s8                   13.6s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m2_r0.995_s10                   7.5s  acc_a 0.960 acc_b 0.957 reliance +0.002
[cpu] ok     colour_svm_m3_r0.998_s11                         63.1s  acc_a 0.996 acc_b 0.616 reliance +0.380
[cuda:3] ok     lsb_resnet_linear_m2_r0.995_s9                   15.3s  acc_a 0.964 acc_b 0.961 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s11                   9.3s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m3_r0.998_s16                         27.5s  acc_a 0.998 acc_b 0.404 reliance +0.594
[cpu] ok     colour_svm_m3_r0.998_s15                         34.7s  acc_a 0.998 acc_b 0.252 reliance +0.746
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s12                   8.4s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cpu] ok     colour_svm_m3_r0.998_s14                         37.9s  acc_a 0.998 acc_b 0.381 reliance +0.617
[cuda:1] ok     lsb_resnet_linear_m2_r0.995_s6                   27.4s  acc_a 0.975 acc_b 0.947 reliance +0.028
[cuda:3] ok     lsb_resnet_linear_m2_r0.995_s16                  10.8s  acc_a 0.963 acc_b 0.961 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s19                   7.9s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cpu] ok     colour_svm_m3_r0.998_s17                         27.2s  acc_a 0.998 acc_b 0.320 reliance +0.678
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s18                  11.5s  acc_a 0.961 acc_b 0.956 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s15                  14.0s  acc_a 0.962 acc_b 0.959 reliance +0.002
[cuda:3] ok     lsb_resnet_linear_m2_r0.995_s17                  19.0s  acc_a 0.972 acc_b 0.936 reliance +0.036
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s13                  24.1s  acc_a 0.975 acc_b 0.948 reliance +0.026
[cpu] ok     colour_svm_m3_r0.998_s13                         57.0s  acc_a 0.973 acc_b 0.930 reliance +0.042
[cuda:2] ok     lsb_resnet_linear_m2_r0.998_s7                    9.8s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m2_r0.995_s14                  24.1s  acc_a 0.974 acc_b 0.942 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m2_r0.998_s8                   11.7s  acc_a 0.962 acc_b 0.957 reliance +0.004
[cpu] ok     colour_svm_m3_r1_s4                              25.4s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s10                  10.2s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r0.998_s11                   8.8s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m2_r0.998_s4                   26.6s  acc_a 0.974 acc_b 0.938 reliance +0.036
[cuda:1] ok     lsb_resnet_linear_m2_r0.998_s12                  10.6s  acc_a 0.958 acc_b 0.955 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s5                   23.1s  acc_a 0.974 acc_b 0.945 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s9                   16.0s  acc_a 0.963 acc_b 0.960 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s6                   25.8s  acc_a 0.976 acc_b 0.947 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s18                   7.6s  acc_a 0.963 acc_b 0.960 reliance +0.002
[cuda:1] ok     lsb_resnet_linear_m2_r0.998_s16                   9.6s  acc_a 0.963 acc_b 0.961 reliance +0.003
[cpu] ok     colour_svm_m3_r0.998_s19                         41.3s  acc_a 0.998 acc_b 0.253 reliance +0.745
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s19                   8.2s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r0.998_s15                  13.7s  acc_a 0.962 acc_b 0.959 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m2_r0.998_s13                  24.7s  acc_a 0.975 acc_b 0.948 reliance +0.027
[cpu] ok     colour_svm_m3_r1_s5                              48.4s  acc_a 0.991 acc_b 0.897 reliance +0.094
[cuda:1] ok     lsb_resnet_linear_m2_r0.998_s17                  20.4s  acc_a 0.972 acc_b 0.935 reliance +0.037
[cuda:3] ok     lsb_resnet_linear_m2_r1_s7                       11.2s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r1_s8                       12.3s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s14                  28.4s  acc_a 0.974 acc_b 0.942 reliance +0.032
[cuda:3] ok     lsb_resnet_linear_m2_r1_s5                       21.3s  acc_a 0.973 acc_b 0.945 reliance +0.029
[cuda:0] ok     lsb_resnet_linear_m2_r1_s4                       25.1s  acc_a 0.973 acc_b 0.937 reliance +0.035
[cuda:2] ok     lsb_resnet_linear_m2_r1_s9                       14.9s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m2_r1_s10                      10.8s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r1_s11                       9.8s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r1_s12                       8.5s  acc_a 0.958 acc_b 0.955 reliance +0.003
[cpu] ok     colour_svm_m3_r1_s6                              54.5s  acc_a 0.999 acc_b 0.405 reliance +0.593
[cpu] ok     colour_svm_m3_r0.998_s18                         68.9s  acc_a 0.988 acc_b 0.910 reliance +0.078
[cuda:1] ok     lsb_resnet_linear_m2_r1_s6                       26.7s  acc_a 0.976 acc_b 0.945 reliance +0.030
[cuda:0] ok     lsb_resnet_linear_m2_r1_s15                       8.2s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r1_s18                       6.4s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m2_r1_s19                       8.2s  acc_a 0.959 acc_b 0.956 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m2_r1_s16                      11.5s  acc_a 0.963 acc_b 0.961 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s7                     9.9s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m2_r1_s14                      22.9s  acc_a 0.974 acc_b 0.942 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s8                    10.3s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m2_r1_s13                      26.9s  acc_a 0.975 acc_b 0.946 reliance +0.029
[cpu] ok     colour_svm_m3_r1_s10                             37.7s  acc_a 1.000 acc_b 0.227 reliance +0.772
[cpu] ok     colour_svm_m3_r1_s7                              67.9s  acc_a 0.991 acc_b 0.896 reliance +0.095
[cpu] ok     colour_svm_m3_r1_s8                              64.0s  acc_a 0.999 acc_b 0.383 reliance +0.616
[cuda:0] ok     lsb_resnet_linear_m3_r0.95_s5                    22.3s  acc_a 0.973 acc_b 0.949 reliance +0.024
[cuda:1] ok     lsb_resnet_linear_m3_r0.95_s4                    23.9s  acc_a 0.972 acc_b 0.949 reliance +0.023
[cuda:1] ok     lsb_resnet_linear_m2_r1_s17                      29.5s  acc_a 0.972 acc_b 0.935 reliance +0.037
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s11                    9.8s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cpu] ok     colour_svm_m3_r1_s12                             27.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_resnet_linear_m3_r0.95_s10                   11.3s  acc_a 0.961 acc_b 0.959 reliance +0.002
[cuda:3] ok     lsb_resnet_linear_m3_r0.95_s6                    24.9s  acc_a 0.973 acc_b 0.951 reliance +0.022
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s9                    13.4s  acc_a 0.962 acc_b 0.960 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m3_r0.95_s12                   12.3s  acc_a 0.961 acc_b 0.959 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r0.95_s18                    8.3s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s16                   12.9s  acc_a 0.962 acc_b 0.960 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s19                   12.5s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r0.95_s15                   16.2s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m3_r0.95_s14                   20.2s  acc_a 0.972 acc_b 0.947 reliance +0.025
[cuda:3] ok     lsb_resnet_linear_m3_r0.95_s17                   17.5s  acc_a 0.968 acc_b 0.943 reliance +0.025
[cpu] ok     colour_svm_m3_r1_s9                              71.9s  acc_a 0.986 acc_b 0.904 reliance +0.082
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s8                     8.6s  acc_a 0.958 acc_b 0.955 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s7                    11.0s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     colour_svm_m3_r1_s16                             25.1s  acc_a 1.000 acc_b 0.254 reliance +0.745
[cuda:0] ok     lsb_resnet_linear_m3_r0.95_s13                   30.7s  acc_a 0.973 acc_b 0.948 reliance +0.025
[cuda:3] ok     lsb_resnet_linear_m3_r0.98_s10                    9.9s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m3_r0.98_s4                    26.2s  acc_a 0.974 acc_b 0.939 reliance +0.034
[cpu] ok     colour_svm_m3_r1_s14                             36.3s  acc_a 1.000 acc_b 0.206 reliance +0.794
[cpu] ok     colour_svm_m3_r1_s15                             35.3s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s9                    15.3s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s11                   10.5s  acc_a 0.962 acc_b 0.958 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m3_r0.98_s5                    25.6s  acc_a 0.973 acc_b 0.944 reliance +0.029
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s6                    22.9s  acc_a 0.975 acc_b 0.945 reliance +0.031
[cpu] ok     colour_svm_m3_r1_s11                             66.0s  acc_a 0.997 acc_b 0.471 reliance +0.526
[cuda:0] ok     lsb_resnet_linear_m3_r0.98_s15                    8.8s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s12                   13.8s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s16                   11.7s  acc_a 0.964 acc_b 0.961 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r0.98_s18                   11.8s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m3_r1_s17                             29.5s  acc_a 1.000 acc_b 0.237 reliance +0.762
[cuda:3] ok     lsb_resnet_linear_m3_r0.98_s14                   21.7s  acc_a 0.973 acc_b 0.942 reliance +0.030
[cuda:0] ok     lsb_resnet_linear_m3_r0.98_s13                   22.0s  acc_a 0.974 acc_b 0.944 reliance +0.030
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s19                   14.7s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cpu] ok     colour_svm_m3_r1_s13                             57.0s  acc_a 0.973 acc_b 0.929 reliance +0.044
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s17                   19.5s  acc_a 0.973 acc_b 0.938 reliance +0.035
[cuda:2] ok     lsb_resnet_linear_m3_r0.99_s5                    17.6s  acc_a 0.974 acc_b 0.945 reliance +0.029
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s7                    13.2s  acc_a 0.961 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s8                    10.7s  acc_a 0.960 acc_b 0.958 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s4                    23.3s  acc_a 0.974 acc_b 0.936 reliance +0.038
[cuda:2] ok     lsb_resnet_linear_m3_r0.99_s10                   11.1s  acc_a 0.961 acc_b 0.959 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s9                    15.2s  acc_a 0.962 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r0.99_s11                   15.5s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m3_r0.99_s12                   13.6s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m3_r0.99_s6                    27.1s  acc_a 0.976 acc_b 0.944 reliance +0.032
[cpu] ok     lsb_lr_m0_r0.95_s4                               41.6s  acc_a 0.965 acc_b 0.638 reliance +0.327
[cuda:2] ok     lsb_resnet_linear_m3_r0.99_s16                   15.0s  acc_a 0.962 acc_b 0.960 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m3_r0.99_s18                    8.6s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s14                   19.6s  acc_a 0.973 acc_b 0.942 reliance +0.031
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s15                   21.2s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m3_r1_s19                             51.5s  acc_a 1.000 acc_b 0.227 reliance +0.773
[cuda:2] ok     lsb_resnet_linear_m3_r0.99_s19                   13.3s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s17                   18.5s  acc_a 0.971 acc_b 0.941 reliance +0.030
[cpu] ok     lsb_lr_m0_r0.95_s5                               52.5s  acc_a 0.965 acc_b 0.639 reliance +0.326
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s13                   32.3s  acc_a 0.975 acc_b 0.942 reliance +0.033
[cuda:0] ok     lsb_resnet_linear_m3_r0.995_s8                   11.3s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m3_r0.995_s10                  11.2s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s4                   23.6s  acc_a 0.974 acc_b 0.936 reliance +0.038
[cuda:3] ok     lsb_resnet_linear_m3_r0.995_s7                   16.6s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m3_r0.995_s5                   20.1s  acc_a 0.974 acc_b 0.944 reliance +0.030
[cuda:2] ok     lsb_resnet_linear_m3_r0.995_s9                   18.3s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m3_r0.995_s11                  11.6s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s6                   26.7s  acc_a 0.976 acc_b 0.943 reliance +0.033
[cuda:0] ok     lsb_resnet_linear_m3_r0.995_s12                  13.5s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cpu] ok     colour_svm_m3_r1_s18                             82.6s  acc_a 0.988 acc_b 0.914 reliance +0.074
[cuda:2] ok     lsb_resnet_linear_m3_r0.995_s16                  13.4s  acc_a 0.962 acc_b 0.959 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m3_r0.995_s15                  16.4s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     lsb_lr_m0_r0.95_s7                               62.2s  acc_a 0.968 acc_b 0.644 reliance +0.324
[cpu] ok     lsb_lr_m0_r0.95_s6                               65.4s  acc_a 0.967 acc_b 0.640 reliance +0.327
[cuda:0] ok     lsb_resnet_linear_m3_r0.995_s13                  22.0s  acc_a 0.971 acc_b 0.946 reliance +0.025
[cuda:3] ok     lsb_resnet_linear_m3_r0.995_s18                  13.1s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s14                  22.2s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s19                  16.2s  acc_a 0.960 acc_b 0.958 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m3_r0.995_s17                  22.2s  acc_a 0.973 acc_b 0.935 reliance +0.039
[cpu] ok     lsb_lr_m0_r0.95_s8                               50.9s  acc_a 0.966 acc_b 0.640 reliance +0.326
[cuda:3] ok     lsb_resnet_linear_m3_r0.998_s8                   12.5s  acc_a 0.960 acc_b 0.958 reliance +0.002
[cuda:1] ok     lsb_resnet_linear_m3_r0.998_s10                   9.2s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m3_r0.998_s9                   14.3s  acc_a 0.962 acc_b 0.958 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m3_r0.998_s4                   26.0s  acc_a 0.974 acc_b 0.937 reliance +0.037
[cuda:0] ok     lsb_resnet_linear_m3_r0.998_s7                   16.7s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m3_r0.998_s6                   24.2s  acc_a 0.976 acc_b 0.941 reliance +0.035
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s5                   27.7s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s11                  14.4s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     lsb_lr_m0_r0.95_s9                               58.0s  acc_a 0.965 acc_b 0.644 reliance +0.320
[cuda:3] ok     lsb_resnet_linear_m3_r0.998_s12                  13.3s  acc_a 0.961 acc_b 0.956 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m3_r0.998_s15                  12.2s  acc_a 0.962 acc_b 0.959 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s18                   7.6s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m3_r0.998_s16                  14.8s  acc_a 0.962 acc_b 0.960 reliance +0.002
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s19                  12.5s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r0.998_s17                  17.2s  acc_a 0.971 acc_b 0.937 reliance +0.034
[cuda:1] ok     lsb_resnet_linear_m3_r0.998_s14                  22.7s  acc_a 0.974 acc_b 0.941 reliance +0.032
[cpu] ok     lsb_lr_m0_r0.95_s10                              67.9s  acc_a 0.962 acc_b 0.638 reliance +0.323
[cuda:1] ok     lsb_resnet_linear_m3_r0.998_s13                  29.9s  acc_a 0.977 acc_b 0.944 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m3_r1_s10                       8.5s  acc_a 0.961 acc_b 0.958 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m3_r1_s5                       18.1s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cuda:2] ok     lsb_resnet_linear_m3_r1_s8                       15.6s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r1_s4                       23.8s  acc_a 0.974 acc_b 0.934 reliance +0.039
[cuda:0] ok     lsb_resnet_linear_m3_r1_s7                       18.8s  acc_a 0.961 acc_b 0.959 reliance +0.003
[cpu] ok     lsb_lr_m0_r0.95_s11                              60.2s  acc_a 0.963 acc_b 0.640 reliance +0.323
[cuda:1] ok     lsb_resnet_linear_m3_r1_s11                       9.3s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m3_r1_s9                       16.1s  acc_a 0.962 acc_b 0.959 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m3_r1_s6                       25.4s  acc_a 0.976 acc_b 0.940 reliance +0.036
[cpu] ok     lsb_lr_m0_r0.95_s13                              58.1s  acc_a 0.965 acc_b 0.641 reliance +0.324
[cuda:1] ok     lsb_resnet_linear_m3_r1_s12                      13.0s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cpu] ok     lsb_lr_m0_r0.95_s12                              65.7s  acc_a 0.965 acc_b 0.648 reliance +0.317
[cuda:0] ok     lsb_resnet_linear_m3_r1_s16                      12.0s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r1_s15                      12.9s  acc_a 0.962 acc_b 0.960 reliance +0.002
[cuda:3] ok     lsb_resnet_linear_m3_r1_s18                      11.8s  acc_a 0.961 acc_b 0.957 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m3_r1_s17                      18.0s  acc_a 0.973 acc_b 0.934 reliance +0.039
[cuda:2] ok     lsb_resnet_linear_m3_r1_s19                      16.1s  acc_a 0.960 acc_b 0.956 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m3_r1_s13                      24.0s  acc_a 0.976 acc_b 0.943 reliance +0.034
[cuda:2] ok     lsb_resnet_linear_m3_r1_s14                      21.3s  acc_a 0.974 acc_b 0.941 reliance +0.032
[cpu] ok     lsb_lr_m0_r0.95_s14                              70.2s  acc_a 0.964 acc_b 0.631 reliance +0.333
[cpu] ok     lsb_lr_m0_r0.95_s15                              55.0s  acc_a 0.966 acc_b 0.639 reliance +0.327
[cpu] ok     lsb_lr_m0_r0.95_s16                              52.7s  acc_a 0.964 acc_b 0.640 reliance +0.324
[cpu] ok     lsb_lr_m0_r0.95_s18                              50.4s  acc_a 0.965 acc_b 0.636 reliance +0.329
[cpu] ok     lsb_lr_m0_r0.95_s17                              55.0s  acc_a 0.962 acc_b 0.636 reliance +0.326
[cpu] ok     lsb_lr_m0_r0.98_s4                               35.2s  acc_a 0.979 acc_b 0.528 reliance +0.451
[cpu] ok     lsb_lr_m0_r0.95_s19                              57.3s  acc_a 0.964 acc_b 0.631 reliance +0.333
[cpu] ok     lsb_lr_m0_r0.98_s5                               41.0s  acc_a 0.976 acc_b 0.539 reliance +0.437
[cpu] ok     lsb_lr_m0_r0.98_s6                               39.7s  acc_a 0.983 acc_b 0.524 reliance +0.459
[cpu] ok     lsb_lr_m0_r0.98_s7                               29.9s  acc_a 0.981 acc_b 0.529 reliance +0.451
[cpu] ok     lsb_lr_m0_r0.98_s8                               45.2s  acc_a 0.977 acc_b 0.535 reliance +0.442
[cpu] ok     lsb_lr_m0_r0.98_s11                              36.6s  acc_a 0.979 acc_b 0.529 reliance +0.451
[cpu] ok     lsb_lr_m0_r0.98_s9                               43.6s  acc_a 0.979 acc_b 0.532 reliance +0.447
[cpu] ok     lsb_lr_m0_r0.98_s12                              35.2s  acc_a 0.983 acc_b 0.544 reliance +0.439
[cpu] ok     lsb_lr_m0_r0.98_s13                              35.3s  acc_a 0.980 acc_b 0.529 reliance +0.451
[cpu] ok     lsb_lr_m0_r0.98_s10                              52.8s  acc_a 0.977 acc_b 0.533 reliance +0.444
[cpu] ok     lsb_lr_m0_r0.98_s14                              35.2s  acc_a 0.978 acc_b 0.539 reliance +0.438
[cpu] ok     lsb_lr_m0_r0.98_s16                              38.1s  acc_a 0.979 acc_b 0.539 reliance +0.439
[cpu] ok     lsb_lr_m0_r0.98_s15                              43.1s  acc_a 0.978 acc_b 0.550 reliance +0.428
[cpu] ok     lsb_lr_m0_r0.98_s18                              37.9s  acc_a 0.978 acc_b 0.549 reliance +0.429
[cpu] ok     lsb_lr_m0_r0.98_s17                              43.4s  acc_a 0.975 acc_b 0.535 reliance +0.440
[cpu] ok     lsb_lr_m0_r0.99_s4                               26.1s  acc_a 0.988 acc_b 0.475 reliance +0.512
[cpu] ok     lsb_lr_m0_r0.99_s5                               27.2s  acc_a 0.985 acc_b 0.457 reliance +0.528
[cpu] ok     lsb_lr_m0_r0.98_s19                              52.7s  acc_a 0.975 acc_b 0.541 reliance +0.433
[cpu] ok     lsb_lr_m0_r0.99_s6                               28.5s  acc_a 0.990 acc_b 0.443 reliance +0.547
[cpu] ok     lsb_lr_m0_r0.99_s7                               25.5s  acc_a 0.988 acc_b 0.454 reliance +0.534
[cpu] ok     lsb_lr_m0_r0.99_s8                               31.5s  acc_a 0.986 acc_b 0.459 reliance +0.527
[cpu] ok     lsb_lr_m0_r0.99_s9                               31.7s  acc_a 0.983 acc_b 0.483 reliance +0.500
[cpu] ok     lsb_lr_m0_r0.99_s12                              24.2s  acc_a 0.988 acc_b 0.456 reliance +0.532
[cpu] ok     lsb_lr_m0_r0.99_s11                              28.5s  acc_a 0.986 acc_b 0.465 reliance +0.521
[cpu] ok     lsb_lr_m0_r0.99_s10                              33.5s  acc_a 0.981 acc_b 0.470 reliance +0.511
[cpu] ok     lsb_lr_m0_r0.99_s13                              25.1s  acc_a 0.989 acc_b 0.454 reliance +0.534
[cpu] ok     lsb_lr_m0_r0.99_s14                              28.5s  acc_a 0.988 acc_b 0.472 reliance +0.516
[cpu] ok     lsb_lr_m0_r0.99_s15                              28.7s  acc_a 0.988 acc_b 0.466 reliance +0.522
[cpu] ok     lsb_lr_m0_r0.99_s16                              28.3s  acc_a 0.986 acc_b 0.468 reliance +0.518
[cpu] ok     lsb_lr_m0_r0.99_s18                              30.0s  acc_a 0.986 acc_b 0.483 reliance +0.502
[cpu] ok     lsb_lr_m0_r0.995_s4                              20.4s  acc_a 0.992 acc_b 0.388 reliance +0.604
[cpu] ok     lsb_lr_m0_r0.99_s17                              40.1s  acc_a 0.984 acc_b 0.495 reliance +0.489
[cpu] ok     lsb_lr_m0_r0.995_s6                              17.3s  acc_a 0.995 acc_b 0.363 reliance +0.631
[cpu] ok     lsb_lr_m0_r0.995_s5                              24.6s  acc_a 0.992 acc_b 0.385 reliance +0.606
[cpu] ok     lsb_lr_m0_r0.995_s7                              15.9s  acc_a 0.994 acc_b 0.371 reliance +0.623
[cpu] ok     lsb_lr_m0_r0.99_s19                              44.0s  acc_a 0.980 acc_b 0.483 reliance +0.497
[cpu] ok     lsb_lr_m0_r0.995_s8                              21.4s  acc_a 0.992 acc_b 0.411 reliance +0.581
[cpu] ok     lsb_lr_m0_r0.995_s9                              22.1s  acc_a 0.990 acc_b 0.406 reliance +0.584
[cpu] ok     lsb_lr_m0_r0.995_s12                             16.9s  acc_a 0.994 acc_b 0.363 reliance +0.631
[cpu] ok     lsb_lr_m0_r0.995_s10                             21.8s  acc_a 0.991 acc_b 0.389 reliance +0.602
[cpu] ok     lsb_lr_m0_r0.995_s13                             20.1s  acc_a 0.992 acc_b 0.382 reliance +0.610
[cpu] ok     lsb_lr_m0_r0.995_s11                             27.7s  acc_a 0.993 acc_b 0.392 reliance +0.601
[cpu] ok     lsb_lr_m0_r0.995_s14                             20.2s  acc_a 0.993 acc_b 0.379 reliance +0.614
[cpu] ok     lsb_lr_m0_r0.995_s15                             22.4s  acc_a 0.993 acc_b 0.401 reliance +0.591
[cpu] ok     lsb_lr_m0_r0.995_s16                             20.4s  acc_a 0.992 acc_b 0.418 reliance +0.573
[cpu] ok     lsb_lr_m0_r0.995_s17                             24.2s  acc_a 0.991 acc_b 0.393 reliance +0.598
[cpu] ok     lsb_lr_m0_r0.995_s18                             21.8s  acc_a 0.994 acc_b 0.393 reliance +0.601
[cpu] ok     lsb_lr_m0_r0.998_s4                              13.5s  acc_a 0.997 acc_b 0.281 reliance +0.716
[cpu] ok     lsb_lr_m0_r0.995_s19                             23.0s  acc_a 0.990 acc_b 0.416 reliance +0.574
[cpu] ok     lsb_lr_m0_r0.998_s6                              11.9s  acc_a 0.998 acc_b 0.269 reliance +0.729
[cpu] ok     lsb_lr_m0_r0.998_s5                              16.3s  acc_a 0.997 acc_b 0.303 reliance +0.694
[cpu] ok     lsb_lr_m0_r0.998_s7                              14.2s  acc_a 0.998 acc_b 0.293 reliance +0.704
[cpu] ok     lsb_lr_m0_r0.998_s8                              14.2s  acc_a 0.998 acc_b 0.278 reliance +0.719
[cpu] ok     lsb_lr_m0_r0.998_s9                              15.8s  acc_a 0.996 acc_b 0.295 reliance +0.701
[cpu] ok     lsb_lr_m0_r0.998_s10                             14.3s  acc_a 0.997 acc_b 0.309 reliance +0.688
[cpu] ok     lsb_lr_m0_r0.998_s11                             13.1s  acc_a 0.997 acc_b 0.280 reliance +0.717
[cpu] ok     lsb_lr_m0_r0.998_s12                             12.2s  acc_a 0.998 acc_b 0.274 reliance +0.724
[cpu] ok     lsb_lr_m0_r0.998_s14                             14.8s  acc_a 0.997 acc_b 0.303 reliance +0.694
[cpu] ok     lsb_lr_m0_r0.998_s13                             17.5s  acc_a 0.997 acc_b 0.298 reliance +0.699
[cpu] ok     lsb_lr_m0_r0.998_s15                             14.1s  acc_a 0.997 acc_b 0.297 reliance +0.700
[cpu] ok     lsb_lr_m0_r0.998_s17                             13.3s  acc_a 0.997 acc_b 0.302 reliance +0.695
[cpu] ok     lsb_lr_m0_r0.998_s16                             14.3s  acc_a 0.998 acc_b 0.289 reliance +0.709
[cpu] ok     lsb_lr_m0_r1_s4                                   8.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s6                                   7.5s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m0_r1_s5                                   8.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r0.998_s18                             19.1s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cpu] ok     lsb_lr_m0_r1_s7                                   8.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r0.998_s19                             14.3s  acc_a 0.997 acc_b 0.306 reliance +0.691
[cpu] ok     lsb_lr_m0_r1_s8                                   8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s9                                   7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s10                                  7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s12                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s11                                  8.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s13                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s14                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s15                                  7.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s16                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     lsb_lr_m0_r1_s17                                  8.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s18                                  8.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s19                                  7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.95_s5                               43.1s  acc_a 0.964 acc_b 0.640 reliance +0.324
[cpu] ok     lsb_lr_m1_r0.95_s4                               45.3s  acc_a 0.966 acc_b 0.644 reliance +0.322
[cpu] ok     lsb_lr_m1_r0.95_s6                               45.8s  acc_a 0.967 acc_b 0.640 reliance +0.327
[cpu] ok     lsb_lr_m1_r0.95_s7                               47.2s  acc_a 0.967 acc_b 0.641 reliance +0.326
[cpu] ok     lsb_lr_m1_r0.95_s8                               47.2s  acc_a 0.963 acc_b 0.636 reliance +0.326
[cpu] ok     lsb_lr_m1_r0.95_s9                               56.5s  acc_a 0.965 acc_b 0.639 reliance +0.326
[cpu] ok     lsb_lr_m1_r0.95_s10                              45.0s  acc_a 0.961 acc_b 0.642 reliance +0.319
[cpu] ok     lsb_lr_m1_r0.95_s12                              42.6s  acc_a 0.965 acc_b 0.645 reliance +0.319
[cpu] ok     lsb_lr_m1_r0.95_s11                              49.5s  acc_a 0.964 acc_b 0.639 reliance +0.325
[cpu] ok     lsb_lr_m1_r0.95_s13                              49.0s  acc_a 0.963 acc_b 0.642 reliance +0.321
[cpu] ok     lsb_lr_m1_r0.95_s14                              49.1s  acc_a 0.967 acc_b 0.645 reliance +0.322
[cpu] ok     lsb_lr_m1_r0.95_s15                              44.8s  acc_a 0.963 acc_b 0.646 reliance +0.317
[cpu] ok     lsb_lr_m1_r0.95_s16                              40.2s  acc_a 0.965 acc_b 0.635 reliance +0.329
[cpu] ok     lsb_lr_m1_r0.98_s4                               37.2s  acc_a 0.980 acc_b 0.548 reliance +0.431
[cpu] ok     lsb_lr_m1_r0.95_s17                              49.6s  acc_a 0.959 acc_b 0.635 reliance +0.324
[cpu] ok     lsb_lr_m1_r0.95_s18                              49.5s  acc_a 0.966 acc_b 0.642 reliance +0.324
[cpu] ok     lsb_lr_m1_r0.95_s19                              47.3s  acc_a 0.964 acc_b 0.642 reliance +0.322
[cpu] ok     lsb_lr_m1_r0.98_s5                               40.2s  acc_a 0.979 acc_b 0.542 reliance +0.437
[cpu] ok     lsb_lr_m1_r0.98_s6                               35.6s  acc_a 0.983 acc_b 0.533 reliance +0.450
[cpu] ok     lsb_lr_m1_r0.98_s7                               31.5s  acc_a 0.982 acc_b 0.529 reliance +0.452
[cpu] ok     lsb_lr_m1_r0.98_s8                               40.6s  acc_a 0.978 acc_b 0.541 reliance +0.436
[cpu] ok     lsb_lr_m1_r0.98_s11                              36.2s  acc_a 0.980 acc_b 0.535 reliance +0.445
[cpu] ok     lsb_lr_m1_r0.98_s9                               48.7s  acc_a 0.978 acc_b 0.537 reliance +0.441
[cpu] ok     lsb_lr_m1_r0.98_s10                              47.2s  acc_a 0.977 acc_b 0.528 reliance +0.449
[cpu] ok     lsb_lr_m1_r0.98_s12                              36.3s  acc_a 0.981 acc_b 0.530 reliance +0.451
[cpu] ok     lsb_lr_m1_r0.98_s13                              33.5s  acc_a 0.979 acc_b 0.528 reliance +0.452
[cpu] ok     lsb_lr_m1_r0.98_s14                              36.7s  acc_a 0.979 acc_b 0.532 reliance +0.447
[cpu] ok     lsb_lr_m1_r0.98_s15                              36.0s  acc_a 0.981 acc_b 0.530 reliance +0.451
[cpu] ok     lsb_lr_m1_r0.98_s16                              39.9s  acc_a 0.979 acc_b 0.536 reliance +0.442
[cpu] ok     lsb_lr_m1_r0.98_s18                              36.0s  acc_a 0.981 acc_b 0.529 reliance +0.452
[cpu] ok     lsb_lr_m1_r0.98_s17                              47.5s  acc_a 0.977 acc_b 0.541 reliance +0.436
[cpu] ok     lsb_lr_m1_r0.99_s4                               26.7s  acc_a 0.987 acc_b 0.469 reliance +0.518
[cpu] ok     lsb_lr_m1_r0.99_s5                               31.7s  acc_a 0.985 acc_b 0.469 reliance +0.515
[cpu] ok     lsb_lr_m1_r0.98_s19                              49.8s  acc_a 0.974 acc_b 0.538 reliance +0.436
[cpu] ok     lsb_lr_m1_r0.99_s7                               25.8s  acc_a 0.990 acc_b 0.466 reliance +0.524
[cpu] ok     lsb_lr_m1_r0.99_s6                               32.8s  acc_a 0.990 acc_b 0.437 reliance +0.553
[cpu] ok     lsb_lr_m1_r0.99_s9                               32.0s  acc_a 0.983 acc_b 0.485 reliance +0.498
[cpu] ok     lsb_lr_m1_r0.99_s8                               36.7s  acc_a 0.985 acc_b 0.467 reliance +0.518
[cpu] ok     lsb_lr_m1_r0.99_s11                              29.4s  acc_a 0.987 acc_b 0.467 reliance +0.520
[cpu] ok     lsb_lr_m1_r0.99_s12                              21.3s  acc_a 0.990 acc_b 0.445 reliance +0.545
[cpu] ok     lsb_lr_m1_r0.99_s10                              37.8s  acc_a 0.981 acc_b 0.478 reliance +0.503
[cpu] ok     lsb_lr_m1_r0.99_s13                              25.9s  acc_a 0.988 acc_b 0.464 reliance +0.524
[cpu] ok     lsb_lr_m1_r0.99_s14                              26.8s  acc_a 0.987 acc_b 0.462 reliance +0.524
[cpu] ok     lsb_lr_m1_r0.99_s15                              28.5s  acc_a 0.987 acc_b 0.456 reliance +0.531
[cpu] ok     lsb_lr_m1_r0.99_s16                              28.9s  acc_a 0.986 acc_b 0.481 reliance +0.505
[cpu] ok     lsb_lr_m1_r0.99_s18                              29.3s  acc_a 0.985 acc_b 0.461 reliance +0.525
[cpu] ok     lsb_lr_m1_r0.99_s17                              35.2s  acc_a 0.982 acc_b 0.472 reliance +0.510
[cpu] ok     lsb_lr_m1_r0.995_s4                              21.6s  acc_a 0.993 acc_b 0.382 reliance +0.611
[cpu] ok     lsb_lr_m1_r0.995_s6                              18.2s  acc_a 0.994 acc_b 0.348 reliance +0.647
[cpu] ok     lsb_lr_m1_r0.995_s5                              22.9s  acc_a 0.991 acc_b 0.404 reliance +0.586
[cpu] ok     lsb_lr_m1_r0.99_s19                              40.6s  acc_a 0.983 acc_b 0.486 reliance +0.496
[cpu] ok     lsb_lr_m1_r0.995_s7                              19.1s  acc_a 0.993 acc_b 0.380 reliance +0.613
[cpu] ok     lsb_lr_m1_r0.995_s8                              18.1s  acc_a 0.993 acc_b 0.400 reliance +0.593
[cpu] ok     lsb_lr_m1_r0.995_s9                              23.6s  acc_a 0.991 acc_b 0.424 reliance +0.567
[cpu] ok     lsb_lr_m1_r0.995_s12                             16.2s  acc_a 0.995 acc_b 0.381 reliance +0.613
[cpu] ok     lsb_lr_m1_r0.995_s10                             22.2s  acc_a 0.991 acc_b 0.394 reliance +0.597
[cpu] ok     lsb_lr_m1_r0.995_s11                             27.0s  acc_a 0.993 acc_b 0.410 reliance +0.583
[cpu] ok     lsb_lr_m1_r0.995_s13                             19.5s  acc_a 0.994 acc_b 0.397 reliance +0.597
[cpu] ok     lsb_lr_m1_r0.995_s14                             19.6s  acc_a 0.993 acc_b 0.392 reliance +0.601
[cpu] ok     lsb_lr_m1_r0.995_s15                             20.8s  acc_a 0.994 acc_b 0.387 reliance +0.607
[cpu] ok     lsb_lr_m1_r0.995_s16                             20.7s  acc_a 0.993 acc_b 0.387 reliance +0.606
[cpu] ok     lsb_lr_m1_r0.995_s17                             20.0s  acc_a 0.991 acc_b 0.401 reliance +0.591
[cpu] ok     lsb_lr_m1_r0.998_s4                              12.9s  acc_a 0.998 acc_b 0.313 reliance +0.685
[cpu] ok     lsb_lr_m1_r0.995_s18                             20.2s  acc_a 0.992 acc_b 0.397 reliance +0.596
[cpu] ok     lsb_lr_m1_r0.995_s19                             23.6s  acc_a 0.991 acc_b 0.409 reliance +0.582
[cpu] ok     lsb_lr_m1_r0.998_s5                              12.5s  acc_a 0.997 acc_b 0.263 reliance +0.734
[cpu] ok     lsb_lr_m1_r0.998_s6                              13.7s  acc_a 0.998 acc_b 0.269 reliance +0.729
[cpu] ok     lsb_lr_m1_r0.998_s7                              13.8s  acc_a 0.997 acc_b 0.287 reliance +0.710
[cpu] ok     lsb_lr_m1_r0.998_s8                              13.9s  acc_a 0.997 acc_b 0.285 reliance +0.712
[cpu] ok     lsb_lr_m1_r0.998_s9                              16.3s  acc_a 0.997 acc_b 0.311 reliance +0.685
[cpu] ok     lsb_lr_m1_r0.998_s11                             14.6s  acc_a 0.997 acc_b 0.300 reliance +0.697
[cpu] ok     lsb_lr_m1_r0.998_s10                             15.5s  acc_a 0.996 acc_b 0.292 reliance +0.704
[cpu] ok     lsb_lr_m1_r0.998_s12                             13.9s  acc_a 0.998 acc_b 0.285 reliance +0.713
[cpu] ok     lsb_lr_m1_r0.998_s13                             14.0s  acc_a 0.997 acc_b 0.268 reliance +0.729
[cpu] ok     lsb_lr_m1_r0.998_s14                             14.0s  acc_a 0.997 acc_b 0.292 reliance +0.705
[cpu] ok     lsb_lr_m1_r1_s4                                   8.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.998_s15                             15.4s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cpu] ok     lsb_lr_m1_r0.998_s16                             14.9s  acc_a 0.997 acc_b 0.310 reliance +0.687
[cpu] ok     lsb_lr_m1_r0.998_s17                             14.8s  acc_a 0.996 acc_b 0.290 reliance +0.706
[cpu] ok     lsb_lr_m1_r0.998_s18                             14.5s  acc_a 0.997 acc_b 0.294 reliance +0.703
[cpu] ok     lsb_lr_m1_r0.998_s19                             15.3s  acc_a 0.997 acc_b 0.307 reliance +0.690
[cpu] ok     lsb_lr_m1_r1_s5                                   8.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s6                                   8.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s7                                   7.9s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     lsb_lr_m1_r1_s8                                   8.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s9                                   8.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s10                                  8.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s11                                  7.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s12                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s13                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     lsb_lr_m1_r1_s14                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s15                                  8.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s17                                  8.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s16                                  8.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s18                                  8.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s19                                  8.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r0.95_s4                               42.9s  acc_a 0.964 acc_b 0.637 reliance +0.326
[cpu] ok     lsb_lr_m2_r0.95_s6                               44.5s  acc_a 0.965 acc_b 0.638 reliance +0.327
[cpu] ok     lsb_lr_m2_r0.95_s8                               43.4s  acc_a 0.964 acc_b 0.635 reliance +0.329
[cpu] ok     lsb_lr_m2_r0.95_s5                               48.2s  acc_a 0.965 acc_b 0.646 reliance +0.319
[cpu] ok     lsb_lr_m2_r0.95_s9                               45.7s  acc_a 0.965 acc_b 0.641 reliance +0.324
[cpu] ok     lsb_lr_m2_r0.95_s7                               50.6s  acc_a 0.965 acc_b 0.644 reliance +0.322
[cpu] ok     lsb_lr_m2_r0.95_s11                              41.3s  acc_a 0.966 acc_b 0.639 reliance +0.327
[cpu] ok     lsb_lr_m2_r0.95_s12                              43.6s  acc_a 0.967 acc_b 0.636 reliance +0.331
[cpu] ok     lsb_lr_m2_r0.95_s10                              51.5s  acc_a 0.963 acc_b 0.638 reliance +0.325
[cpu] ok     lsb_lr_m2_r0.95_s13                              46.2s  acc_a 0.965 acc_b 0.645 reliance +0.320
[cpu] ok     lsb_lr_m2_r0.95_s14                              44.6s  acc_a 0.963 acc_b 0.638 reliance +0.325
[cpu] ok     lsb_lr_m2_r0.95_s15                              44.2s  acc_a 0.965 acc_b 0.643 reliance +0.322
[cpu] ok     lsb_lr_m2_r0.95_s16                              44.5s  acc_a 0.965 acc_b 0.637 reliance +0.328
[cpu] ok     lsb_lr_m2_r0.98_s4                               36.7s  acc_a 0.981 acc_b 0.550 reliance +0.430
[cpu] ok     lsb_lr_m2_r0.95_s18                              46.5s  acc_a 0.963 acc_b 0.633 reliance +0.330
[cpu] ok     lsb_lr_m2_r0.98_s5                               43.7s  acc_a 0.979 acc_b 0.540 reliance +0.438
[cpu] ok     lsb_lr_m2_r0.95_s19                              49.3s  acc_a 0.965 acc_b 0.641 reliance +0.324
[cpu] ok     lsb_lr_m2_r0.95_s17                              54.1s  acc_a 0.965 acc_b 0.634 reliance +0.331
[cpu] ok     lsb_lr_m2_r0.98_s7                               30.3s  acc_a 0.981 acc_b 0.529 reliance +0.452
[cpu] ok     lsb_lr_m2_r0.98_s6                               35.1s  acc_a 0.984 acc_b 0.522 reliance +0.461
[cpu] ok     lsb_lr_m2_r0.98_s8                               38.6s  acc_a 0.977 acc_b 0.539 reliance +0.438
[cpu] ok     lsb_lr_m2_r0.98_s9                               43.6s  acc_a 0.977 acc_b 0.536 reliance +0.441
[cpu] ok     lsb_lr_m2_r0.98_s11                              39.2s  acc_a 0.979 acc_b 0.535 reliance +0.444
[cpu] ok     lsb_lr_m2_r0.98_s10                              51.5s  acc_a 0.976 acc_b 0.544 reliance +0.432
[cpu] ok     lsb_lr_m2_r0.98_s13                              31.6s  acc_a 0.981 acc_b 0.550 reliance +0.431
[cpu] ok     lsb_lr_m2_r0.98_s12                              40.9s  acc_a 0.983 acc_b 0.523 reliance +0.459
[cpu] ok     lsb_lr_m2_r0.98_s14                              35.1s  acc_a 0.979 acc_b 0.542 reliance +0.436
[cpu] ok     lsb_lr_m2_r0.98_s15                              35.1s  acc_a 0.978 acc_b 0.544 reliance +0.434
[cpu] ok     lsb_lr_m2_r0.98_s16                              39.5s  acc_a 0.977 acc_b 0.541 reliance +0.436
[cpu] ok     lsb_lr_m2_r0.98_s18                              35.3s  acc_a 0.978 acc_b 0.545 reliance +0.433
[cpu] ok     lsb_lr_m2_r0.99_s4                               26.8s  acc_a 0.988 acc_b 0.465 reliance +0.523
[cpu] ok     lsb_lr_m2_r0.98_s17                              46.8s  acc_a 0.976 acc_b 0.552 reliance +0.424
[cpu] ok     lsb_lr_m2_r0.99_s5                               31.8s  acc_a 0.987 acc_b 0.467 reliance +0.520
[cpu] ok     lsb_lr_m2_r0.98_s19                              48.7s  acc_a 0.975 acc_b 0.537 reliance +0.438
[cpu] ok     lsb_lr_m2_r0.99_s6                               31.8s  acc_a 0.990 acc_b 0.440 reliance +0.550
[cpu] ok     lsb_lr_m2_r0.99_s7                               23.6s  acc_a 0.990 acc_b 0.467 reliance +0.523
[cpu] ok     lsb_lr_m2_r0.99_s8                               28.4s  acc_a 0.987 acc_b 0.471 reliance +0.516
[cpu] ok     lsb_lr_m2_r0.99_s9                               35.7s  acc_a 0.984 acc_b 0.470 reliance +0.514
[cpu] ok     lsb_lr_m2_r0.99_s12                              24.8s  acc_a 0.990 acc_b 0.448 reliance +0.542
[cpu] ok     lsb_lr_m2_r0.99_s11                              29.2s  acc_a 0.987 acc_b 0.470 reliance +0.518
[cpu] ok     lsb_lr_m2_r0.99_s13                              25.6s  acc_a 0.988 acc_b 0.448 reliance +0.539
[cpu] ok     lsb_lr_m2_r0.99_s10                              35.6s  acc_a 0.983 acc_b 0.483 reliance +0.500
[cpu] ok     lsb_lr_m2_r0.99_s14                              25.5s  acc_a 0.988 acc_b 0.468 reliance +0.520
[cpu] ok     lsb_lr_m2_r0.99_s15                              28.0s  acc_a 0.988 acc_b 0.475 reliance +0.512
[cpu] ok     lsb_lr_m2_r0.995_s4                              19.3s  acc_a 0.994 acc_b 0.397 reliance +0.597
[cpu] ok     lsb_lr_m2_r0.99_s16                              32.9s  acc_a 0.986 acc_b 0.475 reliance +0.512
[cpu] ok     lsb_lr_m2_r0.99_s18                              31.0s  acc_a 0.985 acc_b 0.472 reliance +0.513
[cpu] ok     lsb_lr_m2_r0.99_s17                              34.3s  acc_a 0.984 acc_b 0.475 reliance +0.509
[cpu] ok     lsb_lr_m2_r0.99_s19                              37.5s  acc_a 0.983 acc_b 0.481 reliance +0.501
[cpu] ok     lsb_lr_m2_r0.995_s5                              21.2s  acc_a 0.991 acc_b 0.398 reliance +0.593
[cpu] ok     lsb_lr_m2_r0.995_s6                              18.0s  acc_a 0.995 acc_b 0.355 reliance +0.639
[cpu] ok     lsb_lr_m2_r0.995_s7                              19.9s  acc_a 0.994 acc_b 0.385 reliance +0.610
[cpu] ok     lsb_lr_m2_r0.995_s8                              19.9s  acc_a 0.992 acc_b 0.403 reliance +0.589
[cpu] ok     lsb_lr_m2_r0.995_s9                              20.3s  acc_a 0.991 acc_b 0.389 reliance +0.603
[cpu] ok     lsb_lr_m2_r0.995_s12                             17.2s  acc_a 0.994 acc_b 0.368 reliance +0.626
[cpu] ok     lsb_lr_m2_r0.995_s11                             22.0s  acc_a 0.994 acc_b 0.396 reliance +0.599
[cpu] ok     lsb_lr_m2_r0.995_s10                             27.0s  acc_a 0.990 acc_b 0.423 reliance +0.567
[cpu] ok     lsb_lr_m2_r0.995_s13                             21.3s  acc_a 0.992 acc_b 0.400 reliance +0.592
[cpu] ok     lsb_lr_m2_r0.995_s14                             22.3s  acc_a 0.993 acc_b 0.397 reliance +0.596
[cpu] ok     lsb_lr_m2_r0.995_s15                             23.1s  acc_a 0.992 acc_b 0.396 reliance +0.596
[cpu] ok     lsb_lr_m2_r0.995_s16                             19.0s  acc_a 0.992 acc_b 0.387 reliance +0.605
[cpu] ok     lsb_lr_m2_r0.998_s4                              13.6s  acc_a 0.997 acc_b 0.288 reliance +0.709
[cpu] ok     lsb_lr_m2_r0.995_s18                             21.8s  acc_a 0.993 acc_b 0.408 reliance +0.585
[cpu] ok     lsb_lr_m2_r0.995_s17                             24.2s  acc_a 0.990 acc_b 0.394 reliance +0.596
[cpu] ok     lsb_lr_m2_r0.998_s5                              14.4s  acc_a 0.997 acc_b 0.301 reliance +0.697
[cpu] ok     lsb_lr_m2_r0.998_s6                              12.3s  acc_a 0.998 acc_b 0.270 reliance +0.728
[cpu] ok     lsb_lr_m2_r0.998_s7                              14.9s  acc_a 0.998 acc_b 0.285 reliance +0.713
[cpu] ok     lsb_lr_m2_r0.995_s19                             31.4s  acc_a 0.990 acc_b 0.402 reliance +0.588
[cpu] ok     lsb_lr_m2_r0.998_s8                              14.2s  acc_a 0.997 acc_b 0.294 reliance +0.703
[cpu] ok     lsb_lr_m2_r0.998_s9                              14.7s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cpu] ok     lsb_lr_m2_r0.998_s10                             14.3s  acc_a 0.997 acc_b 0.306 reliance +0.691
[cpu] ok     lsb_lr_m2_r0.998_s11                             13.7s  acc_a 0.997 acc_b 0.317 reliance +0.681
[cpu] ok     lsb_lr_m2_r0.998_s12                             11.5s  acc_a 0.998 acc_b 0.272 reliance +0.726
[cpu] ok     lsb_lr_m2_r0.998_s13                             14.0s  acc_a 0.998 acc_b 0.287 reliance +0.711
[cpu] ok     lsb_lr_m2_r0.998_s15                             13.3s  acc_a 0.997 acc_b 0.305 reliance +0.692
[cpu] ok     lsb_lr_m2_r0.998_s14                             14.1s  acc_a 0.997 acc_b 0.284 reliance +0.713
[cpu] ok     lsb_lr_m2_r0.998_s16                             13.7s  acc_a 0.997 acc_b 0.296 reliance +0.701
[cpu] ok     lsb_lr_m2_r0.998_s17                             13.9s  acc_a 0.997 acc_b 0.307 reliance +0.690
[cpu] ok     lsb_lr_m2_r0.998_s18                             12.6s  acc_a 0.998 acc_b 0.293 reliance +0.704
[cpu] ok     lsb_lr_m2_r1_s4                                   8.7s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m2_r1_s5                                   8.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s6                                   8.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s7                                   8.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m2_r0.998_s19                             15.6s  acc_a 0.997 acc_b 0.311 reliance +0.685
[cpu] ok     lsb_lr_m2_r1_s8                                   8.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s9                                   9.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s10                                  8.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s11                                  8.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s13                                  8.3s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m2_r1_s12                                  8.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m2_r1_s14                                  8.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s16                                  8.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s17                                  8.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s15                                  9.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s18                                  8.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s19                                  8.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r0.95_s4                               43.9s  acc_a 0.964 acc_b 0.642 reliance +0.322
[cpu] ok     lsb_lr_m3_r0.95_s7                               45.7s  acc_a 0.968 acc_b 0.641 reliance +0.327
[cpu] ok     lsb_lr_m3_r0.95_s6                               46.4s  acc_a 0.969 acc_b 0.636 reliance +0.333
[cpu] ok     lsb_lr_m3_r0.95_s5                               48.7s  acc_a 0.962 acc_b 0.636 reliance +0.326
[cpu] ok     lsb_lr_m3_r0.95_s8                               46.2s  acc_a 0.963 acc_b 0.638 reliance +0.325
[cpu] ok     lsb_lr_m3_r0.95_s9                               54.7s  acc_a 0.962 acc_b 0.638 reliance +0.324
[cpu] ok     lsb_lr_m3_r0.95_s11                              44.9s  acc_a 0.963 acc_b 0.646 reliance +0.317
[cpu] ok     lsb_lr_m3_r0.95_s13                              42.8s  acc_a 0.968 acc_b 0.650 reliance +0.318
[cpu] ok     lsb_lr_m3_r0.95_s10                              49.8s  acc_a 0.961 acc_b 0.644 reliance +0.317
[cpu] ok     lsb_lr_m3_r0.95_s14                              45.4s  acc_a 0.963 acc_b 0.636 reliance +0.327
[cpu] ok     lsb_lr_m3_r0.95_s12                              52.5s  acc_a 0.965 acc_b 0.638 reliance +0.327
[cpu] ok     lsb_lr_m3_r0.95_s15                              46.9s  acc_a 0.964 acc_b 0.634 reliance +0.329
[cpu] ok     lsb_lr_m3_r0.95_s16                              43.7s  acc_a 0.962 acc_b 0.642 reliance +0.320
[cpu] ok     lsb_lr_m3_r0.98_s4                               38.6s  acc_a 0.980 acc_b 0.542 reliance +0.438
[cpu] ok     lsb_lr_m3_r0.95_s18                              49.0s  acc_a 0.963 acc_b 0.645 reliance +0.318
[cpu] ok     lsb_lr_m3_r0.95_s17                              51.2s  acc_a 0.964 acc_b 0.640 reliance +0.325
[cpu] ok     lsb_lr_m3_r0.98_s5                               38.6s  acc_a 0.978 acc_b 0.534 reliance +0.444
[cpu] ok     lsb_lr_m3_r0.95_s19                              51.1s  acc_a 0.964 acc_b 0.639 reliance +0.325
[cpu] ok     lsb_lr_m3_r0.98_s7                               32.6s  acc_a 0.980 acc_b 0.524 reliance +0.456
[cpu] ok     lsb_lr_m3_r0.98_s6                               37.2s  acc_a 0.982 acc_b 0.525 reliance +0.457
[cpu] ok     lsb_lr_m3_r0.98_s9                               39.8s  acc_a 0.977 acc_b 0.542 reliance +0.435
[cpu] ok     lsb_lr_m3_r0.98_s8                               42.3s  acc_a 0.978 acc_b 0.543 reliance +0.435
[cpu] ok     lsb_lr_m3_r0.98_s11                              39.1s  acc_a 0.978 acc_b 0.536 reliance +0.442
[cpu] ok     lsb_lr_m3_r0.98_s10                              45.5s  acc_a 0.978 acc_b 0.540 reliance +0.437
[cpu] ok     lsb_lr_m3_r0.98_s12                              35.4s  acc_a 0.982 acc_b 0.535 reliance +0.447
[cpu] ok     lsb_lr_m3_r0.98_s13                              35.6s  acc_a 0.979 acc_b 0.538 reliance +0.442
[cpu] ok     lsb_lr_m3_r0.98_s15                              33.5s  acc_a 0.981 acc_b 0.537 reliance +0.444
[cpu] ok     lsb_lr_m3_r0.98_s14                              34.9s  acc_a 0.979 acc_b 0.545 reliance +0.434
[cpu] ok     lsb_lr_m3_r0.98_s16                              40.7s  acc_a 0.980 acc_b 0.527 reliance +0.453
[cpu] ok     lsb_lr_m3_r0.99_s4                               24.4s  acc_a 0.987 acc_b 0.455 reliance +0.532
[cpu] ok     lsb_lr_m3_r0.98_s17                              51.2s  acc_a 0.975 acc_b 0.530 reliance +0.445
[cpu] ok     lsb_lr_m3_r0.98_s18                              39.4s  acc_a 0.980 acc_b 0.534 reliance +0.446
[cpu] ok     lsb_lr_m3_r0.99_s5                               29.1s  acc_a 0.986 acc_b 0.469 reliance +0.517
[cpu] ok     lsb_lr_m3_r0.98_s19                              44.5s  acc_a 0.974 acc_b 0.545 reliance +0.429
[cpu] ok     lsb_lr_m3_r0.99_s6                               24.7s  acc_a 0.991 acc_b 0.440 reliance +0.551
[cpu] ok     lsb_lr_m3_r0.99_s7                               23.1s  acc_a 0.987 acc_b 0.450 reliance +0.537
[cpu] ok     lsb_lr_m3_r0.99_s8                               31.4s  acc_a 0.984 acc_b 0.470 reliance +0.514
[cpu] ok     lsb_lr_m3_r0.99_s9                               29.7s  acc_a 0.983 acc_b 0.476 reliance +0.508
[cpu] ok     lsb_lr_m3_r0.99_s12                              24.1s  acc_a 0.990 acc_b 0.457 reliance +0.533
[cpu] ok     lsb_lr_m3_r0.99_s11                              26.5s  acc_a 0.986 acc_b 0.455 reliance +0.531
[cpu] ok     lsb_lr_m3_r0.99_s10                              36.7s  acc_a 0.982 acc_b 0.487 reliance +0.494
[cpu] ok     lsb_lr_m3_r0.99_s13                              24.8s  acc_a 0.988 acc_b 0.468 reliance +0.520
[cpu] ok     lsb_lr_m3_r0.99_s14                              28.5s  acc_a 0.988 acc_b 0.467 reliance +0.521
[cpu] ok     lsb_lr_m3_r0.99_s15                              29.5s  acc_a 0.986 acc_b 0.482 reliance +0.504
[cpu] ok     lsb_lr_m3_r0.99_s16                              28.7s  acc_a 0.986 acc_b 0.472 reliance +0.514
[cpu] ok     lsb_lr_m3_r0.99_s17                              34.1s  acc_a 0.983 acc_b 0.469 reliance +0.514
[cpu] ok     lsb_lr_m3_r0.99_s18                              31.9s  acc_a 0.987 acc_b 0.477 reliance +0.510
[cpu] ok     lsb_lr_m3_r0.995_s4                              19.0s  acc_a 0.994 acc_b 0.392 reliance +0.602
[cpu] ok     lsb_lr_m3_r0.99_s19                              34.1s  acc_a 0.982 acc_b 0.479 reliance +0.503
[cpu] ok     lsb_lr_m3_r0.995_s6                              18.2s  acc_a 0.995 acc_b 0.361 reliance +0.634
[cpu] ok     lsb_lr_m3_r0.995_s5                              19.0s  acc_a 0.992 acc_b 0.416 reliance +0.576
[cpu] ok     lsb_lr_m3_r0.995_s7                              17.7s  acc_a 0.994 acc_b 0.366 reliance +0.627
[cpu] ok     lsb_lr_m3_r0.995_s8                              23.5s  acc_a 0.992 acc_b 0.415 reliance +0.577
[cpu] ok     lsb_lr_m3_r0.995_s12                             18.1s  acc_a 0.994 acc_b 0.376 reliance +0.619
[cpu] ok     lsb_lr_m3_r0.995_s11                             20.0s  acc_a 0.993 acc_b 0.391 reliance +0.601
[cpu] ok     lsb_lr_m3_r0.995_s10                             23.9s  acc_a 0.990 acc_b 0.410 reliance +0.580
[cpu] ok     lsb_lr_m3_r0.995_s9                              25.9s  acc_a 0.992 acc_b 0.392 reliance +0.600
[cpu] ok     lsb_lr_m3_r0.995_s13                             19.5s  acc_a 0.993 acc_b 0.389 reliance +0.604
[cpu] ok     lsb_lr_m3_r0.995_s14                             22.9s  acc_a 0.992 acc_b 0.394 reliance +0.598
[cpu] ok     lsb_lr_m3_r0.995_s16                             19.8s  acc_a 0.993 acc_b 0.409 reliance +0.583
[cpu] ok     lsb_lr_m3_r0.995_s15                             22.0s  acc_a 0.992 acc_b 0.392 reliance +0.600
[cpu] ok     lsb_lr_m3_r0.995_s17                             20.8s  acc_a 0.991 acc_b 0.414 reliance +0.577
[cpu] ok     lsb_lr_m3_r0.995_s18                             23.9s  acc_a 0.994 acc_b 0.396 reliance +0.598
[cpu] ok     lsb_lr_m3_r0.998_s4                              14.3s  acc_a 0.997 acc_b 0.290 reliance +0.708
[cpu] ok     lsb_lr_m3_r0.998_s6                              12.4s  acc_a 0.998 acc_b 0.271 reliance +0.727
[cpu] ok     lsb_lr_m3_r0.995_s19                             27.5s  acc_a 0.990 acc_b 0.404 reliance +0.585
[cpu] ok     lsb_lr_m3_r0.998_s5                              14.8s  acc_a 0.998 acc_b 0.281 reliance +0.717
[cpu] ok     lsb_lr_m3_r0.998_s7                              13.0s  acc_a 0.998 acc_b 0.274 reliance +0.724
[cpu] ok     lsb_lr_m3_r0.998_s8                              14.4s  acc_a 0.997 acc_b 0.299 reliance +0.698
[cpu] ok     lsb_lr_m3_r0.998_s9                              13.7s  acc_a 0.997 acc_b 0.286 reliance +0.711
[cpu] ok     lsb_lr_m3_r0.998_s11                             13.7s  acc_a 0.997 acc_b 0.276 reliance +0.721
[cpu] ok     lsb_lr_m3_r0.998_s10                             15.0s  acc_a 0.997 acc_b 0.298 reliance +0.699
[cpu] ok     lsb_lr_m3_r0.998_s13                             13.2s  acc_a 0.998 acc_b 0.307 reliance +0.691
[cpu] ok     lsb_lr_m3_r0.998_s12                             16.1s  acc_a 0.998 acc_b 0.278 reliance +0.720
[cpu] ok     lsb_lr_m3_r0.998_s14                             13.0s  acc_a 0.997 acc_b 0.272 reliance +0.726
[cpu] ok     lsb_lr_m3_r0.998_s16                             13.3s  acc_a 0.998 acc_b 0.280 reliance +0.718
[cpu] ok     lsb_lr_m3_r0.998_s18                             13.1s  acc_a 0.997 acc_b 0.289 reliance +0.708
[cpu] ok     lsb_lr_m3_r0.998_s15                             17.6s  acc_a 0.997 acc_b 0.305 reliance +0.691
[cpu] ok     lsb_lr_m3_r0.998_s17                             16.2s  acc_a 0.996 acc_b 0.302 reliance +0.694
[cpu] ok     lsb_lr_m3_r1_s4                                   9.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r0.998_s19                             17.0s  acc_a 0.997 acc_b 0.281 reliance +0.716
[cpu] ok     lsb_lr_m3_r1_s5                                   7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s6                                   7.4s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cpu] ok     lsb_lr_m3_r1_s8                                   7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s9                                   8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s7                                   8.2s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     lsb_lr_m3_r1_s10                                  8.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s11                                  8.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s12                                  7.4s  acc_a 1.000 acc_b 0.202 reliance +0.798
[cpu] ok     lsb_lr_m3_r1_s13                                  7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s15                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s14                                  8.1s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     lsb_lr_m3_r1_s16                                  8.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s17                                  7.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s18                                  7.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s19                                  8.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_svm_m0_r0.95_s4                              21.6s  acc_a 0.969 acc_b 0.624 reliance +0.345
[cpu] ok     lsb_svm_m0_r0.95_s9                              19.3s  acc_a 0.958 acc_b 0.486 reliance +0.472
[cpu] ok     lsb_svm_m0_r0.95_s7                              23.0s  acc_a 0.961 acc_b 0.699 reliance +0.262
[cpu] ok     lsb_svm_m0_r0.95_s8                              22.1s  acc_a 0.956 acc_b 0.622 reliance +0.334
[cpu] ok     lsb_svm_m0_r0.95_s6                              36.7s  acc_a 0.973 acc_b 0.715 reliance +0.258
[cpu] ok     lsb_svm_m0_r0.95_s10                             21.1s  acc_a 0.957 acc_b 0.580 reliance +0.377
[cpu] ok     lsb_svm_m0_r0.95_s5                              43.6s  acc_a 0.972 acc_b 0.806 reliance +0.167
[cpu] ok     lsb_svm_m0_r0.95_s13                             33.9s  acc_a 0.963 acc_b 0.488 reliance +0.474
[cpu] ok     lsb_svm_m0_r0.95_s16                             21.3s  acc_a 0.970 acc_b 0.649 reliance +0.321
[cpu] ok     lsb_svm_m0_r0.95_s11                             39.3s  acc_a 0.969 acc_b 0.727 reliance +0.242
[cpu] ok     lsb_svm_m0_r0.95_s12                             39.5s  acc_a 0.975 acc_b 0.785 reliance +0.190
[cpu] ok     lsb_svm_m0_r0.95_s14                             39.7s  acc_a 0.952 acc_b 0.650 reliance +0.301
[cpu] ok     lsb_svm_m0_r0.95_s15                             41.2s  acc_a 0.964 acc_b 0.740 reliance +0.224
[cpu] ok     lsb_svm_m0_r0.98_s4                              19.3s  acc_a 0.979 acc_b 0.399 reliance +0.580
[cpu] ok     lsb_svm_m0_r0.95_s19                             22.4s  acc_a 0.952 acc_b 0.589 reliance +0.363
[cpu] ok     lsb_svm_m0_r0.95_s17                             38.6s  acc_a 0.943 acc_b 0.566 reliance +0.377
[cpu] ok     lsb_svm_m0_r0.95_s18                             38.7s  acc_a 0.948 acc_b 0.617 reliance +0.331
[cpu] ok     lsb_svm_m0_r0.98_s7                              22.3s  acc_a 0.969 acc_b 0.519 reliance +0.450
[cpu] ok     lsb_svm_m0_r0.98_s8                              21.5s  acc_a 0.966 acc_b 0.421 reliance +0.545
[cpu] ok     lsb_svm_m0_r0.98_s6                              33.9s  acc_a 0.980 acc_b 0.509 reliance +0.471
[cpu] ok     lsb_svm_m0_r0.98_s9                              17.8s  acc_a 0.975 acc_b 0.297 reliance +0.677
[cpu] ok     lsb_svm_m0_r0.98_s5                              41.0s  acc_a 0.978 acc_b 0.694 reliance +0.284
[cpu] ok     lsb_svm_m0_r0.98_s10                             20.2s  acc_a 0.969 acc_b 0.369 reliance +0.600
[cpu] ok     lsb_svm_m0_r0.98_s16                             18.6s  acc_a 0.980 acc_b 0.438 reliance +0.542
[cpu] ok     lsb_svm_m0_r0.98_s11                             37.8s  acc_a 0.976 acc_b 0.551 reliance +0.426
[cpu] ok     lsb_svm_m0_r0.98_s12                             36.6s  acc_a 0.984 acc_b 0.658 reliance +0.326
[cpu] ok     lsb_svm_m0_r0.98_s13                             30.6s  acc_a 0.977 acc_b 0.286 reliance +0.691
[cpu] ok     lsb_svm_m0_r0.98_s14                             38.2s  acc_a 0.960 acc_b 0.465 reliance +0.495
[cpu] ok     lsb_svm_m0_r0.98_s15                             38.9s  acc_a 0.969 acc_b 0.581 reliance +0.389
[cpu] ok     lsb_svm_m0_r0.99_s4                              17.3s  acc_a 0.988 acc_b 0.298 reliance +0.691
[cpu] ok     lsb_svm_m0_r0.98_s19                             20.9s  acc_a 0.964 acc_b 0.401 reliance +0.563
[cpu] ok     lsb_svm_m0_r0.98_s17                             36.3s  acc_a 0.958 acc_b 0.391 reliance +0.567
[cpu] ok     lsb_svm_m0_r0.98_s18                             37.6s  acc_a 0.960 acc_b 0.429 reliance +0.531
[cpu] ok     lsb_svm_m0_r0.99_s7                              21.5s  acc_a 0.974 acc_b 0.426 reliance +0.547
[cpu] ok     lsb_svm_m0_r0.99_s8                              20.7s  acc_a 0.973 acc_b 0.344 reliance +0.630
[cpu] ok     lsb_svm_m0_r0.99_s6                              32.0s  acc_a 0.985 acc_b 0.384 reliance +0.601
[cpu] ok     lsb_svm_m0_r0.99_s9                              17.2s  acc_a 0.983 acc_b 0.247 reliance +0.736
[cpu] ok     lsb_svm_m0_r0.99_s5                              41.2s  acc_a 0.981 acc_b 0.572 reliance +0.409
[cpu] ok     lsb_svm_m0_r0.99_s10                             19.2s  acc_a 0.976 acc_b 0.293 reliance +0.683
[cpu] ok     lsb_svm_m0_r0.99_s13                             29.0s  acc_a 0.986 acc_b 0.228 reliance +0.758
[cpu] ok     lsb_svm_m0_r0.99_s16                             17.8s  acc_a 0.986 acc_b 0.317 reliance +0.669
[cpu] ok     lsb_svm_m0_r0.99_s12                             34.3s  acc_a 0.986 acc_b 0.511 reliance +0.475
[cpu] ok     lsb_svm_m0_r0.99_s11                             37.9s  acc_a 0.980 acc_b 0.400 reliance +0.580
[cpu] ok     lsb_svm_m0_r0.99_s14                             36.8s  acc_a 0.967 acc_b 0.360 reliance +0.607
[cpu] ok     lsb_svm_m0_r0.99_s15                             39.1s  acc_a 0.974 acc_b 0.435 reliance +0.538
[cpu] ok     lsb_svm_m0_r0.995_s4                             18.4s  acc_a 0.991 acc_b 0.237 reliance +0.754
[cpu] ok     lsb_svm_m0_r0.99_s19                             21.9s  acc_a 0.971 acc_b 0.337 reliance +0.634
[cpu] ok     lsb_svm_m0_r0.99_s17                             33.8s  acc_a 0.964 acc_b 0.348 reliance +0.616
[cpu] ok     lsb_svm_m0_r0.99_s18                             38.9s  acc_a 0.967 acc_b 0.349 reliance +0.617
[cpu] ok     lsb_svm_m0_r0.995_s8                             21.5s  acc_a 0.978 acc_b 0.303 reliance +0.675
[cpu] ok     lsb_svm_m0_r0.995_s7                             23.0s  acc_a 0.978 acc_b 0.348 reliance +0.630
[cpu] ok     lsb_svm_m0_r0.995_s6                             33.0s  acc_a 0.988 acc_b 0.293 reliance +0.696
[cpu] ok     lsb_svm_m0_r0.995_s5                             38.1s  acc_a 0.985 acc_b 0.449 reliance +0.536
[cpu] ok     lsb_svm_m0_r0.995_s9                             16.4s  acc_a 0.987 acc_b 0.230 reliance +0.758
[cpu] ok     lsb_svm_m0_r0.995_s10                            20.1s  acc_a 0.981 acc_b 0.266 reliance +0.716
[cpu] ok     lsb_svm_m0_r0.995_s16                            17.1s  acc_a 0.990 acc_b 0.268 reliance +0.722
[cpu] ok     lsb_svm_m0_r0.995_s13                            28.2s  acc_a 0.990 acc_b 0.216 reliance +0.774
[cpu] ok     lsb_svm_m0_r0.995_s11                            36.4s  acc_a 0.984 acc_b 0.317 reliance +0.667
[cpu] ok     lsb_svm_m0_r0.995_s12                            36.8s  acc_a 0.989 acc_b 0.387 reliance +0.602
[cpu] ok     lsb_svm_m0_r0.995_s14                            35.6s  acc_a 0.971 acc_b 0.324 reliance +0.647
[cpu] ok     lsb_svm_m0_r0.995_s15                            37.6s  acc_a 0.978 acc_b 0.348 reliance +0.629
[cpu] ok     lsb_svm_m0_r0.998_s4                             16.5s  acc_a 0.995 acc_b 0.216 reliance +0.779
[cpu] ok     lsb_svm_m0_r0.995_s19                            20.2s  acc_a 0.976 acc_b 0.302 reliance +0.674
[cpu] ok     lsb_svm_m0_r0.995_s18                            34.7s  acc_a 0.972 acc_b 0.321 reliance +0.651
[cpu] ok     lsb_svm_m0_r0.995_s17                            35.5s  acc_a 0.970 acc_b 0.323 reliance +0.647
[cpu] ok     lsb_svm_m0_r0.998_s6                             30.9s  acc_a 0.991 acc_b 0.243 reliance +0.748
[cpu] ok     lsb_svm_m0_r0.998_s7                             21.1s  acc_a 0.981 acc_b 0.292 reliance +0.689
[cpu] ok     lsb_svm_m0_r0.998_s8                             20.2s  acc_a 0.980 acc_b 0.273 reliance +0.708
[cpu] ok     lsb_svm_m0_r0.998_s5                             39.6s  acc_a 0.987 acc_b 0.344 reliance +0.643
[cpu] ok     lsb_svm_m0_r0.998_s9                             16.6s  acc_a 0.990 acc_b 0.221 reliance +0.770
[cpu] ok     lsb_svm_m0_r0.998_s10                            18.7s  acc_a 0.985 acc_b 0.245 reliance +0.740
[cpu] ok     lsb_svm_m0_r0.998_s16                            16.6s  acc_a 0.993 acc_b 0.226 reliance +0.768
[cpu] ok     lsb_svm_m0_r0.998_s13                            27.3s  acc_a 0.993 acc_b 0.210 reliance +0.783
[cpu] ok     lsb_svm_m0_r0.998_s12                            32.4s  acc_a 0.991 acc_b 0.289 reliance +0.702
[cpu] ok     lsb_svm_m0_r0.998_s11                            35.6s  acc_a 0.986 acc_b 0.264 reliance +0.722
[cpu] ok     lsb_svm_m0_r0.998_s14                            35.7s  acc_a 0.975 acc_b 0.305 reliance +0.670
[cpu] ok     lsb_svm_m0_r0.998_s15                            37.8s  acc_a 0.980 acc_b 0.300 reliance +0.679
[cpu] ok     lsb_svm_m0_r1_s4                                 15.8s  acc_a 0.997 acc_b 0.205 reliance +0.792
[cpu] ok     lsb_svm_m0_r0.998_s19                            20.4s  acc_a 0.979 acc_b 0.276 reliance +0.702
[cpu] ok     lsb_svm_m0_r0.998_s17                            34.7s  acc_a 0.974 acc_b 0.311 reliance +0.663
[cpu] ok     lsb_svm_m0_r0.998_s18                            35.0s  acc_a 0.974 acc_b 0.298 reliance +0.676
[cpu] ok     lsb_svm_m0_r1_s7                                 21.2s  acc_a 0.984 acc_b 0.244 reliance +0.739
[cpu] ok     lsb_svm_m0_r1_s8                                 20.0s  acc_a 0.982 acc_b 0.249 reliance +0.733
[cpu] ok     lsb_svm_m0_r1_s6                                 30.1s  acc_a 0.994 acc_b 0.214 reliance +0.779
[cpu] ok     lsb_svm_m0_r1_s9                                 16.7s  acc_a 0.993 acc_b 0.217 reliance +0.776
[cpu] ok     lsb_svm_m0_r1_s5                                 39.6s  acc_a 0.990 acc_b 0.234 reliance +0.755
[cpu] ok     lsb_svm_m0_r1_s10                                19.0s  acc_a 0.987 acc_b 0.235 reliance +0.752
[cpu] ok     lsb_svm_m0_r1_s16                                16.2s  acc_a 0.996 acc_b 0.209 reliance +0.786
[cpu] ok     lsb_svm_m0_r1_s13                                26.8s  acc_a 0.996 acc_b 0.207 reliance +0.788
[cpu] ok     lsb_svm_m0_r1_s12                                32.9s  acc_a 0.994 acc_b 0.214 reliance +0.780
[cpu] ok     lsb_svm_m0_r1_s11                                35.2s  acc_a 0.989 acc_b 0.234 reliance +0.755
[cpu] ok     lsb_svm_m0_r1_s14                                35.3s  acc_a 0.977 acc_b 0.285 reliance +0.692
[cpu] ok     lsb_svm_m0_r1_s15                                38.2s  acc_a 0.982 acc_b 0.257 reliance +0.725
[cpu] ok     lsb_svm_m0_r1_s19                                20.2s  acc_a 0.981 acc_b 0.257 reliance +0.723
[cpu] ok     lsb_svm_m1_r0.95_s4                              20.6s  acc_a 0.972 acc_b 0.627 reliance +0.345
[cpu] ok     lsb_svm_m0_r1_s17                                34.5s  acc_a 0.977 acc_b 0.300 reliance +0.677
[cpu] ok     lsb_svm_m0_r1_s18                                35.0s  acc_a 0.977 acc_b 0.286 reliance +0.691
[cpu] ok     lsb_svm_m1_r0.95_s7                              23.5s  acc_a 0.960 acc_b 0.691 reliance +0.269
[cpu] ok     lsb_svm_m1_r0.95_s8                              22.0s  acc_a 0.955 acc_b 0.623 reliance +0.333
[cpu] ok     lsb_svm_m1_r0.95_s9                              19.8s  acc_a 0.960 acc_b 0.480 reliance +0.479
[cpu] ok     lsb_svm_m1_r0.95_s6                              36.9s  acc_a 0.974 acc_b 0.727 reliance +0.247
[cpu] ok     lsb_svm_m1_r0.95_s5                              43.0s  acc_a 0.973 acc_b 0.807 reliance +0.165
[cpu] ok     lsb_svm_m1_r0.95_s10                             21.1s  acc_a 0.956 acc_b 0.576 reliance +0.380
[cpu] ok     lsb_svm_m1_r0.95_s16                             21.1s  acc_a 0.972 acc_b 0.639 reliance +0.333
[cpu] ok     lsb_svm_m1_r0.95_s13                             34.1s  acc_a 0.962 acc_b 0.488 reliance +0.473
[cpu] ok     lsb_svm_m1_r0.95_s11                             40.2s  acc_a 0.969 acc_b 0.734 reliance +0.235
[cpu] ok     lsb_svm_m1_r0.95_s12                             40.6s  acc_a 0.976 acc_b 0.792 reliance +0.183
[cpu] ok     lsb_svm_m1_r0.95_s14                             39.9s  acc_a 0.954 acc_b 0.661 reliance +0.293
[cpu] ok     lsb_svm_m1_r0.95_s15                             41.3s  acc_a 0.963 acc_b 0.739 reliance +0.224
[cpu] ok     lsb_svm_m1_r0.98_s4                              18.8s  acc_a 0.982 acc_b 0.404 reliance +0.577
[cpu] ok     lsb_svm_m1_r0.95_s19                             22.2s  acc_a 0.951 acc_b 0.596 reliance +0.355
[cpu] ok     lsb_svm_m1_r0.95_s17                             38.2s  acc_a 0.942 acc_b 0.553 reliance +0.389
[cpu] ok     lsb_svm_m1_r0.95_s18                             39.2s  acc_a 0.951 acc_b 0.615 reliance +0.336
[cpu] ok     lsb_svm_m1_r0.98_s7                              22.9s  acc_a 0.969 acc_b 0.517 reliance +0.452
[cpu] ok     lsb_svm_m1_r0.98_s6                              34.1s  acc_a 0.980 acc_b 0.527 reliance +0.453
[cpu] ok     lsb_svm_m1_r0.98_s8                              21.9s  acc_a 0.967 acc_b 0.441 reliance +0.526
[cpu] ok     lsb_svm_m1_r0.98_s9                              18.1s  acc_a 0.975 acc_b 0.301 reliance +0.674
[cpu] ok     lsb_svm_m1_r0.98_s5                              41.3s  acc_a 0.980 acc_b 0.681 reliance +0.298
[cpu] ok     lsb_svm_m1_r0.98_s10                             20.2s  acc_a 0.971 acc_b 0.369 reliance +0.602
[cpu] ok     lsb_svm_m1_r0.98_s13                             30.9s  acc_a 0.977 acc_b 0.277 reliance +0.699
[cpu] ok     lsb_svm_m1_r0.98_s16                             19.0s  acc_a 0.980 acc_b 0.435 reliance +0.545
[cpu] ok     lsb_svm_m1_r0.98_s12                             36.0s  acc_a 0.983 acc_b 0.655 reliance +0.327
[cpu] ok     lsb_svm_m1_r0.98_s11                             37.2s  acc_a 0.975 acc_b 0.534 reliance +0.441
[cpu] ok     lsb_svm_m1_r0.98_s14                             37.5s  acc_a 0.963 acc_b 0.465 reliance +0.498
[cpu] ok     lsb_svm_m1_r0.98_s15                             39.7s  acc_a 0.970 acc_b 0.560 reliance +0.410
[cpu] ok     lsb_svm_m1_r0.99_s4                              17.3s  acc_a 0.988 acc_b 0.299 reliance +0.689
[cpu] ok     lsb_svm_m1_r0.98_s19                             21.0s  acc_a 0.964 acc_b 0.409 reliance +0.555
[cpu] ok     lsb_svm_m1_r0.98_s17                             37.2s  acc_a 0.955 acc_b 0.389 reliance +0.566
[cpu] ok     lsb_svm_m1_r0.98_s18                             37.4s  acc_a 0.960 acc_b 0.420 reliance +0.540
[cpu] ok     lsb_svm_m1_r0.99_s7                              21.9s  acc_a 0.974 acc_b 0.415 reliance +0.559
[cpu] ok     lsb_svm_m1_r0.99_s6                              32.1s  acc_a 0.985 acc_b 0.380 reliance +0.605
[cpu] ok     lsb_svm_m1_r0.99_s8                              20.5s  acc_a 0.973 acc_b 0.343 reliance +0.630
[cpu] ok     lsb_svm_m1_r0.99_s5                              41.3s  acc_a 0.983 acc_b 0.580 reliance +0.403
[cpu] ok     lsb_svm_m1_r0.99_s9                              18.8s  acc_a 0.982 acc_b 0.244 reliance +0.738
[cpu] ok     lsb_svm_m1_r0.99_s10                             19.2s  acc_a 0.977 acc_b 0.297 reliance +0.680
[cpu] ok     lsb_svm_m1_r0.99_s13                             28.1s  acc_a 0.986 acc_b 0.226 reliance +0.760
[cpu] ok     lsb_svm_m1_r0.99_s16                             17.6s  acc_a 0.986 acc_b 0.339 reliance +0.648
[cpu] ok     lsb_svm_m1_r0.99_s12                             34.6s  acc_a 0.986 acc_b 0.517 reliance +0.469
[cpu] ok     lsb_svm_m1_r0.99_s11                             36.4s  acc_a 0.980 acc_b 0.403 reliance +0.577
[cpu] ok     lsb_svm_m1_r0.99_s14                             36.7s  acc_a 0.968 acc_b 0.353 reliance +0.614
[cpu] ok     lsb_svm_m1_r0.99_s15                             38.6s  acc_a 0.974 acc_b 0.456 reliance +0.518
[cpu] ok     lsb_svm_m1_r0.995_s4                             16.6s  acc_a 0.991 acc_b 0.242 reliance +0.750
[cpu] ok     lsb_svm_m1_r0.99_s19                             20.8s  acc_a 0.971 acc_b 0.333 reliance +0.637
[cpu] ok     lsb_svm_m1_r0.99_s17                             35.3s  acc_a 0.964 acc_b 0.342 reliance +0.621
[cpu] ok     lsb_svm_m1_r0.99_s18                             37.0s  acc_a 0.966 acc_b 0.345 reliance +0.621
[cpu] ok     lsb_svm_m1_r0.995_s7                             21.4s  acc_a 0.977 acc_b 0.337 reliance +0.640
[cpu] ok     lsb_svm_m1_r0.995_s8                             20.2s  acc_a 0.978 acc_b 0.303 reliance +0.675
[cpu] ok     lsb_svm_m1_r0.995_s9                             17.5s  acc_a 0.987 acc_b 0.228 reliance +0.759
[cpu] ok     lsb_svm_m1_r0.995_s6                             32.1s  acc_a 0.988 acc_b 0.288 reliance +0.700
[cpu] ok     lsb_svm_m1_r0.995_s5                             39.8s  acc_a 0.985 acc_b 0.466 reliance +0.520
[cpu] ok     lsb_svm_m1_r0.995_s10                            18.9s  acc_a 0.982 acc_b 0.264 reliance +0.718
[cpu] ok     lsb_svm_m1_r0.995_s16                            17.0s  acc_a 0.990 acc_b 0.260 reliance +0.731
[cpu] ok     lsb_svm_m1_r0.995_s12                            33.8s  acc_a 0.989 acc_b 0.390 reliance +0.599
[cpu] ok     lsb_svm_m1_r0.995_s13                            27.6s  acc_a 0.990 acc_b 0.215 reliance +0.775
[cpu] ok     lsb_svm_m1_r0.995_s11                            36.0s  acc_a 0.984 acc_b 0.313 reliance +0.670
[cpu] ok     lsb_svm_m1_r0.995_s14                            36.3s  acc_a 0.972 acc_b 0.324 reliance +0.647
[cpu] ok     lsb_svm_m1_r0.995_s15                            38.5s  acc_a 0.978 acc_b 0.361 reliance +0.617
[cpu] ok     lsb_svm_m1_r0.998_s4                             16.1s  acc_a 0.995 acc_b 0.215 reliance +0.779
[cpu] ok     lsb_svm_m1_r0.995_s19                            20.5s  acc_a 0.975 acc_b 0.301 reliance +0.674
[cpu] ok     lsb_svm_m1_r0.995_s17                            34.6s  acc_a 0.969 acc_b 0.323 reliance +0.646
[cpu] ok     lsb_svm_m1_r0.995_s18                            35.1s  acc_a 0.972 acc_b 0.316 reliance +0.656
[cpu] ok     lsb_svm_m1_r0.998_s7                             20.7s  acc_a 0.981 acc_b 0.299 reliance +0.682
[cpu] ok     lsb_svm_m1_r0.998_s8                             19.8s  acc_a 0.980 acc_b 0.272 reliance +0.709
[cpu] ok     lsb_svm_m1_r0.998_s6                             30.9s  acc_a 0.991 acc_b 0.243 reliance +0.748
[cpu] ok     lsb_svm_m1_r0.998_s9                             17.1s  acc_a 0.990 acc_b 0.218 reliance +0.772
[cpu] ok     lsb_svm_m1_r0.998_s5                             39.8s  acc_a 0.987 acc_b 0.329 reliance +0.658
[cpu] ok     lsb_svm_m1_r0.998_s10                            18.8s  acc_a 0.985 acc_b 0.246 reliance +0.738
[cpu] ok     lsb_svm_m1_r0.998_s16                            16.5s  acc_a 0.993 acc_b 0.227 reliance +0.766
[cpu] ok     lsb_svm_m1_r0.998_s13                            27.4s  acc_a 0.994 acc_b 0.211 reliance +0.783
[cpu] ok     lsb_svm_m1_r0.998_s12                            32.5s  acc_a 0.992 acc_b 0.294 reliance +0.698
[cpu] ok     lsb_svm_m1_r0.998_s11                            35.6s  acc_a 0.986 acc_b 0.271 reliance +0.715
[cpu] ok     lsb_svm_m1_r0.998_s14                            35.9s  acc_a 0.974 acc_b 0.297 reliance +0.677
[cpu] ok     lsb_svm_m1_r0.998_s15                            38.5s  acc_a 0.980 acc_b 0.298 reliance +0.682
[cpu] ok     lsb_svm_m1_r1_s4                                 15.7s  acc_a 0.997 acc_b 0.204 reliance +0.792
[cpu] ok     lsb_svm_m1_r0.998_s19                            20.0s  acc_a 0.979 acc_b 0.279 reliance +0.700
[cpu] ok     lsb_svm_m1_r0.998_s17                            34.3s  acc_a 0.972 acc_b 0.310 reliance +0.662
[cpu] ok     lsb_svm_m1_r0.998_s18                            34.7s  acc_a 0.974 acc_b 0.302 reliance +0.672
[cpu] ok     lsb_svm_m1_r1_s7                                 20.9s  acc_a 0.984 acc_b 0.245 reliance +0.739
[cpu] ok     lsb_svm_m1_r1_s8                                 19.7s  acc_a 0.982 acc_b 0.248 reliance +0.734
[cpu] ok     lsb_svm_m1_r1_s6                                 30.5s  acc_a 0.994 acc_b 0.215 reliance +0.779
[cpu] ok     lsb_svm_m1_r1_s9                                 16.9s  acc_a 0.993 acc_b 0.215 reliance +0.778
[cpu] ok     lsb_svm_m1_r1_s5                                 39.2s  acc_a 0.990 acc_b 0.234 reliance +0.756
[cpu] ok     lsb_svm_m1_r1_s10                                18.4s  acc_a 0.987 acc_b 0.232 reliance +0.755
[cpu] ok     lsb_svm_m1_r1_s16                                16.3s  acc_a 0.996 acc_b 0.209 reliance +0.787
[cpu] ok     lsb_svm_m1_r1_s12                                32.0s  acc_a 0.994 acc_b 0.214 reliance +0.780
[cpu] ok     lsb_svm_m1_r1_s11                                35.2s  acc_a 0.989 acc_b 0.235 reliance +0.754
[cpu] ok     lsb_svm_m1_r1_s13                                27.0s  acc_a 0.996 acc_b 0.209 reliance +0.787
[cpu] ok     lsb_svm_m1_r1_s14                                36.1s  acc_a 0.977 acc_b 0.285 reliance +0.691
[cpu] ok     lsb_svm_m1_r1_s15                                37.7s  acc_a 0.982 acc_b 0.257 reliance +0.725
[cpu] ok     lsb_svm_m1_r1_s19                                19.9s  acc_a 0.981 acc_b 0.261 reliance +0.719
[cpu] ok     lsb_svm_m2_r0.95_s4                              20.5s  acc_a 0.970 acc_b 0.617 reliance +0.353
[cpu] ok     lsb_svm_m1_r1_s17                                34.3s  acc_a 0.977 acc_b 0.302 reliance +0.675
[cpu] ok     lsb_svm_m1_r1_s18                                35.1s  acc_a 0.977 acc_b 0.286 reliance +0.691
[cpu] ok     lsb_svm_m2_r0.95_s7                              22.9s  acc_a 0.957 acc_b 0.702 reliance +0.255
[cpu] ok     lsb_svm_m2_r0.95_s8                              22.0s  acc_a 0.955 acc_b 0.626 reliance +0.330
[cpu] ok     lsb_svm_m2_r0.95_s9                              19.3s  acc_a 0.959 acc_b 0.487 reliance +0.472
[cpu] ok     lsb_svm_m2_r0.95_s6                              35.7s  acc_a 0.971 acc_b 0.724 reliance +0.247
[cpu] ok     lsb_svm_m2_r0.95_s10                             21.3s  acc_a 0.959 acc_b 0.589 reliance +0.370
[cpu] ok     lsb_svm_m2_r0.95_s5                              44.3s  acc_a 0.972 acc_b 0.801 reliance +0.171
[cpu] ok     lsb_svm_m2_r0.95_s16                             21.1s  acc_a 0.972 acc_b 0.646 reliance +0.326
[cpu] ok     lsb_svm_m2_r0.95_s12                             38.8s  acc_a 0.978 acc_b 0.788 reliance +0.190
[cpu] ok     lsb_svm_m2_r0.95_s11                             39.1s  acc_a 0.971 acc_b 0.730 reliance +0.241
[cpu] ok     lsb_svm_m2_r0.95_s13                             33.8s  acc_a 0.964 acc_b 0.497 reliance +0.467
[cpu] ok     lsb_svm_m2_r0.95_s14                             39.5s  acc_a 0.952 acc_b 0.661 reliance +0.292
[cpu] ok     lsb_svm_m2_r0.95_s15                             41.7s  acc_a 0.964 acc_b 0.739 reliance +0.225
[cpu] ok     lsb_svm_m2_r0.98_s4                              18.7s  acc_a 0.980 acc_b 0.415 reliance +0.565
[cpu] ok     lsb_svm_m2_r0.95_s19                             21.7s  acc_a 0.952 acc_b 0.588 reliance +0.365
[cpu] ok     lsb_svm_m2_r0.95_s17                             40.5s  acc_a 0.947 acc_b 0.565 reliance +0.382
[cpu] ok     lsb_svm_m2_r0.95_s18                             38.6s  acc_a 0.948 acc_b 0.602 reliance +0.346
[cpu] ok     lsb_svm_m2_r0.98_s7                              21.9s  acc_a 0.969 acc_b 0.515 reliance +0.453
[cpu] ok     lsb_svm_m2_r0.98_s8                              21.3s  acc_a 0.966 acc_b 0.428 reliance +0.538
[cpu] ok     lsb_svm_m2_r0.98_s5                              41.4s  acc_a 0.980 acc_b 0.698 reliance +0.282
[cpu] ok     lsb_svm_m2_r0.98_s6                              34.5s  acc_a 0.981 acc_b 0.513 reliance +0.468
[cpu] ok     lsb_svm_m2_r0.98_s9                              18.2s  acc_a 0.974 acc_b 0.297 reliance +0.677
[cpu] ok     lsb_svm_m2_r0.98_s10                             20.2s  acc_a 0.970 acc_b 0.367 reliance +0.603
[cpu] ok     lsb_svm_m2_r0.98_s16                             18.4s  acc_a 0.980 acc_b 0.447 reliance +0.532
[cpu] ok     lsb_svm_m2_r0.98_s11                             37.1s  acc_a 0.975 acc_b 0.536 reliance +0.439
[cpu] ok     lsb_svm_m2_r0.98_s12                             35.6s  acc_a 0.983 acc_b 0.644 reliance +0.340
[cpu] ok     lsb_svm_m2_r0.98_s13                             30.5s  acc_a 0.978 acc_b 0.288 reliance +0.690
[cpu] ok     lsb_svm_m2_r0.98_s14                             38.5s  acc_a 0.961 acc_b 0.456 reliance +0.505
[cpu] ok     lsb_svm_m2_r0.98_s15                             40.8s  acc_a 0.971 acc_b 0.577 reliance +0.394
[cpu] ok     lsb_svm_m2_r0.99_s4                              17.5s  acc_a 0.988 acc_b 0.296 reliance +0.692
[cpu] ok     lsb_svm_m2_r0.98_s19                             20.8s  acc_a 0.964 acc_b 0.403 reliance +0.561
[cpu] ok     lsb_svm_m2_r0.98_s17                             36.7s  acc_a 0.957 acc_b 0.382 reliance +0.575
[cpu] ok     lsb_svm_m2_r0.98_s18                             37.0s  acc_a 0.960 acc_b 0.426 reliance +0.534
[cpu] ok     lsb_svm_m2_r0.99_s7                              21.7s  acc_a 0.973 acc_b 0.418 reliance +0.555
[cpu] ok     lsb_svm_m2_r0.99_s8                              20.5s  acc_a 0.973 acc_b 0.350 reliance +0.623
[cpu] ok     lsb_svm_m2_r0.99_s6                              32.4s  acc_a 0.984 acc_b 0.370 reliance +0.614
[cpu] ok     lsb_svm_m2_r0.99_s5                              40.8s  acc_a 0.982 acc_b 0.572 reliance +0.411
[cpu] ok     lsb_svm_m2_r0.99_s9                              17.8s  acc_a 0.983 acc_b 0.245 reliance +0.738
[cpu] ok     lsb_svm_m2_r0.99_s10                             18.7s  acc_a 0.977 acc_b 0.293 reliance +0.684
[cpu] ok     lsb_svm_m2_r0.99_s16                             17.9s  acc_a 0.986 acc_b 0.329 reliance +0.657
[cpu] ok     lsb_svm_m2_r0.99_s11                             34.7s  acc_a 0.980 acc_b 0.398 reliance +0.582
[cpu] ok     lsb_svm_m2_r0.99_s12                             34.3s  acc_a 0.986 acc_b 0.512 reliance +0.474
[cpu] ok     lsb_svm_m2_r0.99_s13                             29.3s  acc_a 0.986 acc_b 0.223 reliance +0.762
[cpu] ok     lsb_svm_m2_r0.99_s14                             36.9s  acc_a 0.967 acc_b 0.367 reliance +0.599
[cpu] ok     lsb_svm_m2_r0.99_s15                             38.4s  acc_a 0.974 acc_b 0.456 reliance +0.518
[cpu] ok     lsb_svm_m2_r0.995_s4                             16.9s  acc_a 0.991 acc_b 0.241 reliance +0.750
[cpu] ok     lsb_svm_m2_r0.99_s19                             20.7s  acc_a 0.971 acc_b 0.343 reliance +0.627
[cpu] ok     lsb_svm_m2_r0.99_s17                             35.2s  acc_a 0.968 acc_b 0.344 reliance +0.623
[cpu] ok     lsb_svm_m2_r0.99_s18                             37.5s  acc_a 0.966 acc_b 0.343 reliance +0.623
[cpu] ok     lsb_svm_m2_r0.995_s8                             20.0s  acc_a 0.978 acc_b 0.298 reliance +0.679
[cpu] ok     lsb_svm_m2_r0.995_s7                             21.0s  acc_a 0.978 acc_b 0.342 reliance +0.635
[cpu] ok     lsb_svm_m2_r0.995_s6                             31.5s  acc_a 0.988 acc_b 0.294 reliance +0.694
[cpu] ok     lsb_svm_m2_r0.995_s9                             17.0s  acc_a 0.987 acc_b 0.228 reliance +0.759
[cpu] ok     lsb_svm_m2_r0.995_s5                             39.6s  acc_a 0.985 acc_b 0.444 reliance +0.541
[cpu] ok     lsb_svm_m2_r0.995_s10                            18.6s  acc_a 0.982 acc_b 0.268 reliance +0.714
[cpu] ok     lsb_svm_m2_r0.995_s16                            17.0s  acc_a 0.990 acc_b 0.254 reliance +0.737
[cpu] ok     lsb_svm_m2_r0.995_s13                            27.3s  acc_a 0.990 acc_b 0.217 reliance +0.773
[cpu] ok     lsb_svm_m2_r0.995_s11                            34.7s  acc_a 0.984 acc_b 0.315 reliance +0.669
[cpu] ok     lsb_svm_m2_r0.995_s12                            34.2s  acc_a 0.989 acc_b 0.392 reliance +0.597
[cpu] ok     lsb_svm_m2_r0.995_s14                            36.9s  acc_a 0.971 acc_b 0.326 reliance +0.645
[cpu] ok     lsb_svm_m2_r0.995_s15                            37.9s  acc_a 0.977 acc_b 0.355 reliance +0.622
[cpu] ok     lsb_svm_m2_r0.998_s4                             16.2s  acc_a 0.994 acc_b 0.214 reliance +0.780
[cpu] ok     lsb_svm_m2_r0.995_s19                            20.4s  acc_a 0.976 acc_b 0.297 reliance +0.678
[cpu] ok     lsb_svm_m2_r0.995_s17                            34.9s  acc_a 0.973 acc_b 0.328 reliance +0.646
[cpu] ok     lsb_svm_m2_r0.995_s18                            35.7s  acc_a 0.971 acc_b 0.316 reliance +0.655
[cpu] ok     lsb_svm_m2_r0.998_s7                             20.8s  acc_a 0.980 acc_b 0.290 reliance +0.691
[cpu] ok     lsb_svm_m2_r0.998_s8                             19.9s  acc_a 0.980 acc_b 0.269 reliance +0.711
[cpu] ok     lsb_svm_m2_r0.998_s6                             30.6s  acc_a 0.991 acc_b 0.242 reliance +0.749
[cpu] ok     lsb_svm_m2_r0.998_s9                             16.7s  acc_a 0.990 acc_b 0.220 reliance +0.771
[cpu] ok     lsb_svm_m2_r0.998_s5                             38.9s  acc_a 0.987 acc_b 0.337 reliance +0.650
[cpu] ok     lsb_svm_m2_r0.998_s10                            19.6s  acc_a 0.985 acc_b 0.244 reliance +0.741
[cpu] ok     lsb_svm_m2_r0.998_s16                            16.6s  acc_a 0.993 acc_b 0.226 reliance +0.767
[cpu] ok     lsb_svm_m2_r0.998_s11                            34.3s  acc_a 0.987 acc_b 0.275 reliance +0.712
[cpu] ok     lsb_svm_m2_r0.998_s12                            32.0s  acc_a 0.992 acc_b 0.282 reliance +0.710
[cpu] ok     lsb_svm_m2_r0.998_s13                            27.1s  acc_a 0.993 acc_b 0.211 reliance +0.782
[cpu] ok     lsb_svm_m2_r0.998_s14                            36.4s  acc_a 0.974 acc_b 0.298 reliance +0.676
[cpu] ok     lsb_svm_m2_r0.998_s15                            36.4s  acc_a 0.980 acc_b 0.300 reliance +0.680
[cpu] ok     lsb_svm_m2_r1_s4                                 15.7s  acc_a 0.997 acc_b 0.204 reliance +0.793
[cpu] ok     lsb_svm_m2_r0.998_s19                            20.0s  acc_a 0.979 acc_b 0.274 reliance +0.705
[cpu] ok     lsb_svm_m2_r0.998_s17                            34.3s  acc_a 0.973 acc_b 0.310 reliance +0.662
[cpu] ok     lsb_svm_m2_r0.998_s18                            36.3s  acc_a 0.975 acc_b 0.300 reliance +0.675
[cpu] ok     lsb_svm_m2_r1_s7                                 21.1s  acc_a 0.984 acc_b 0.247 reliance +0.737
[cpu] ok     lsb_svm_m2_r1_s8                                 19.9s  acc_a 0.982 acc_b 0.250 reliance +0.732
[cpu] ok     lsb_svm_m2_r1_s6                                 30.3s  acc_a 0.994 acc_b 0.215 reliance +0.779
[cpu] ok     lsb_svm_m2_r1_s9                                 17.1s  acc_a 0.993 acc_b 0.215 reliance +0.777
[cpu] ok     lsb_svm_m2_r1_s5                                 38.7s  acc_a 0.990 acc_b 0.233 reliance +0.757
[cpu] ok     lsb_svm_m2_r1_s10                                19.0s  acc_a 0.987 acc_b 0.230 reliance +0.757
[cpu] ok     lsb_svm_m2_r1_s16                                16.2s  acc_a 0.996 acc_b 0.207 reliance +0.789
[cpu] ok     lsb_svm_m2_r1_s12                                31.5s  acc_a 0.994 acc_b 0.213 reliance +0.780
[cpu] ok     lsb_svm_m2_r1_s13                                27.0s  acc_a 0.996 acc_b 0.209 reliance +0.787
[cpu] ok     lsb_svm_m2_r1_s11                                35.2s  acc_a 0.989 acc_b 0.234 reliance +0.754
[cpu] ok     lsb_svm_m2_r1_s14                                36.2s  acc_a 0.977 acc_b 0.283 reliance +0.693
[cpu] ok     lsb_svm_m2_r1_s15                                37.0s  acc_a 0.982 acc_b 0.259 reliance +0.724
[cpu] ok     lsb_svm_m2_r1_s19                                19.6s  acc_a 0.980 acc_b 0.258 reliance +0.723
[cpu] ok     lsb_svm_m3_r0.95_s4                              20.3s  acc_a 0.969 acc_b 0.623 reliance +0.346
[cpu] ok     lsb_svm_m2_r1_s17                                34.2s  acc_a 0.976 acc_b 0.300 reliance +0.676
[cpu] ok     lsb_svm_m2_r1_s18                                35.9s  acc_a 0.978 acc_b 0.285 reliance +0.692
[cpu] ok     lsb_svm_m3_r0.95_s8                              22.5s  acc_a 0.957 acc_b 0.630 reliance +0.327
[cpu] ok     lsb_svm_m3_r0.95_s7                              23.5s  acc_a 0.958 acc_b 0.694 reliance +0.264
[cpu] ok     lsb_svm_m3_r0.95_s9                              19.6s  acc_a 0.959 acc_b 0.503 reliance +0.456
[cpu] ok     lsb_svm_m3_r0.95_s6                              37.0s  acc_a 0.973 acc_b 0.718 reliance +0.255
[cpu] ok     lsb_svm_m3_r0.95_s10                             21.0s  acc_a 0.957 acc_b 0.588 reliance +0.368
[cpu] ok     lsb_svm_m3_r0.95_s5                              42.1s  acc_a 0.972 acc_b 0.805 reliance +0.167
[cpu] ok     lsb_svm_m3_r0.95_s16                             25.3s  acc_a 0.968 acc_b 0.637 reliance +0.331
[cpu] ok     lsb_svm_m3_r0.95_s11                             39.6s  acc_a 0.969 acc_b 0.730 reliance +0.238
[cpu] ok     lsb_svm_m3_r0.95_s12                             42.0s  acc_a 0.977 acc_b 0.789 reliance +0.188
[cpu] ok     lsb_svm_m3_r0.95_s13                             32.5s  acc_a 0.964 acc_b 0.498 reliance +0.466
[cpu] ok     lsb_svm_m3_r0.95_s14                             41.4s  acc_a 0.953 acc_b 0.650 reliance +0.302
[cpu] ok     lsb_svm_m3_r0.95_s15                             39.5s  acc_a 0.963 acc_b 0.739 reliance +0.224
[cpu] ok     lsb_svm_m3_r0.98_s4                              18.7s  acc_a 0.981 acc_b 0.411 reliance +0.570
[cpu] ok     lsb_svm_m3_r0.95_s19                             22.0s  acc_a 0.952 acc_b 0.598 reliance +0.354
[cpu] ok     lsb_svm_m3_r0.95_s17                             38.9s  acc_a 0.945 acc_b 0.584 reliance +0.361
[cpu] ok     lsb_svm_m3_r0.95_s18                             39.9s  acc_a 0.950 acc_b 0.621 reliance +0.329
[cpu] ok     lsb_svm_m3_r0.98_s7                              22.1s  acc_a 0.968 acc_b 0.527 reliance +0.440
[cpu] ok     lsb_svm_m3_r0.98_s8                              21.3s  acc_a 0.966 acc_b 0.433 reliance +0.533
[cpu] ok     lsb_svm_m3_r0.98_s6                              33.9s  acc_a 0.981 acc_b 0.522 reliance +0.459
[cpu] ok     lsb_svm_m3_r0.98_s5                              40.2s  acc_a 0.979 acc_b 0.686 reliance +0.293
[cpu] ok     lsb_svm_m3_r0.98_s9                              18.5s  acc_a 0.974 acc_b 0.300 reliance +0.674
[cpu] ok     lsb_svm_m3_r0.98_s10                             19.7s  acc_a 0.969 acc_b 0.376 reliance +0.593
[cpu] ok     lsb_svm_m3_r0.98_s13                             31.1s  acc_a 0.978 acc_b 0.276 reliance +0.701
[cpu] ok     lsb_svm_m3_r0.98_s16                             19.0s  acc_a 0.980 acc_b 0.445 reliance +0.535
[cpu] ok     lsb_svm_m3_r0.98_s11                             38.0s  acc_a 0.976 acc_b 0.543 reliance +0.433
[cpu] ok     lsb_svm_m3_r0.98_s12                             35.9s  acc_a 0.983 acc_b 0.654 reliance +0.329
[cpu] ok     lsb_svm_m3_r0.98_s14                             37.2s  acc_a 0.961 acc_b 0.469 reliance +0.492
[cpu] ok     lsb_svm_m3_r0.98_s15                             39.4s  acc_a 0.970 acc_b 0.569 reliance +0.401
[cpu] ok     lsb_svm_m3_r0.99_s4                              17.6s  acc_a 0.987 acc_b 0.297 reliance +0.690
[cpu] ok     lsb_svm_m3_r0.98_s19                             21.2s  acc_a 0.964 acc_b 0.400 reliance +0.564
[cpu] ok     lsb_svm_m3_r0.98_s17                             36.1s  acc_a 0.957 acc_b 0.402 reliance +0.555
[cpu] ok     lsb_svm_m3_r0.98_s18                             36.4s  acc_a 0.960 acc_b 0.430 reliance +0.529
[cpu] ok     lsb_svm_m3_r0.99_s7                              21.7s  acc_a 0.974 acc_b 0.407 reliance +0.567
[cpu] ok     lsb_svm_m3_r0.99_s8                              20.5s  acc_a 0.973 acc_b 0.346 reliance +0.627
[cpu] ok     lsb_svm_m3_r0.99_s6                              32.6s  acc_a 0.985 acc_b 0.371 reliance +0.613
[cpu] ok     lsb_svm_m3_r0.99_s5                              40.6s  acc_a 0.982 acc_b 0.587 reliance +0.396
[cpu] ok     lsb_svm_m3_r0.99_s9                              17.4s  acc_a 0.982 acc_b 0.244 reliance +0.738
[cpu] ok     lsb_svm_m3_r0.99_s10                             19.1s  acc_a 0.977 acc_b 0.293 reliance +0.684
[cpu] ok     lsb_svm_m3_r0.99_s16                             18.0s  acc_a 0.986 acc_b 0.328 reliance +0.658
[cpu] ok     lsb_svm_m3_r0.99_s11                             35.9s  acc_a 0.979 acc_b 0.403 reliance +0.576
[cpu] ok     lsb_svm_m3_r0.99_s12                             34.5s  acc_a 0.987 acc_b 0.506 reliance +0.481
[cpu] ok     lsb_svm_m3_r0.99_s13                             28.9s  acc_a 0.986 acc_b 0.227 reliance +0.759
[cpu] ok     lsb_svm_m3_r0.99_s14                             36.0s  acc_a 0.968 acc_b 0.371 reliance +0.596
[cpu] ok     lsb_svm_m3_r0.99_s15                             38.5s  acc_a 0.975 acc_b 0.442 reliance +0.532
[cpu] ok     lsb_svm_m3_r0.995_s4                             16.7s  acc_a 0.992 acc_b 0.242 reliance +0.750
[cpu] ok     lsb_svm_m3_r0.99_s19                             20.3s  acc_a 0.972 acc_b 0.336 reliance +0.636
[cpu] ok     lsb_svm_m3_r0.99_s17                             35.6s  acc_a 0.966 acc_b 0.347 reliance +0.618
[cpu] ok     lsb_svm_m3_r0.99_s18                             37.1s  acc_a 0.966 acc_b 0.351 reliance +0.616
[cpu] ok     lsb_svm_m3_r0.995_s7                             21.4s  acc_a 0.977 acc_b 0.342 reliance +0.635
[cpu] ok     lsb_svm_m3_r0.995_s8                             20.0s  acc_a 0.978 acc_b 0.299 reliance +0.678
[cpu] ok     lsb_svm_m3_r0.995_s6                             31.3s  acc_a 0.988 acc_b 0.303 reliance +0.685
[cpu] ok     lsb_svm_m3_r0.995_s9                             17.1s  acc_a 0.987 acc_b 0.227 reliance +0.761
[cpu] ok     lsb_svm_m3_r0.995_s5                             40.4s  acc_a 0.984 acc_b 0.478 reliance +0.506
[cpu] ok     lsb_svm_m3_r0.995_s10                            18.8s  acc_a 0.981 acc_b 0.266 reliance +0.716
[cpu] ok     lsb_svm_m3_r0.995_s13                            27.3s  acc_a 0.991 acc_b 0.215 reliance +0.775
[cpu] ok     lsb_svm_m3_r0.995_s16                            16.9s  acc_a 0.991 acc_b 0.265 reliance +0.726
[cpu] ok     lsb_svm_m3_r0.995_s11                            35.8s  acc_a 0.984 acc_b 0.314 reliance +0.669
[cpu] ok     lsb_svm_m3_r0.995_s12                            33.9s  acc_a 0.989 acc_b 0.392 reliance +0.597
[cpu] ok     lsb_svm_m3_r0.995_s14                            35.8s  acc_a 0.971 acc_b 0.326 reliance +0.645
[cpu] ok     lsb_svm_m3_r0.995_s15                            38.8s  acc_a 0.977 acc_b 0.356 reliance +0.621
[cpu] ok     lsb_svm_m3_r0.998_s4                             15.4s  acc_a 0.995 acc_b 0.216 reliance +0.779
[cpu] ok     lsb_svm_m3_r0.995_s19                            23.5s  acc_a 0.975 acc_b 0.299 reliance +0.676
[cpu] ok     lsb_svm_m3_r0.995_s17                            33.4s  acc_a 0.969 acc_b 0.325 reliance +0.645
[cpu] ok     lsb_svm_m3_r0.995_s18                            35.3s  acc_a 0.971 acc_b 0.321 reliance +0.650
[cpu] ok     lsb_svm_m3_r0.998_s7                             20.6s  acc_a 0.981 acc_b 0.288 reliance +0.693
[cpu] ok     lsb_svm_m3_r0.998_s8                             19.9s  acc_a 0.980 acc_b 0.276 reliance +0.704
[cpu] ok     lsb_svm_m3_r0.998_s6                             30.5s  acc_a 0.991 acc_b 0.242 reliance +0.749
[cpu] ok     lsb_svm_m3_r0.998_s9                             16.7s  acc_a 0.990 acc_b 0.220 reliance +0.770
[cpu] ok     lsb_svm_m3_r0.998_s5                             39.7s  acc_a 0.987 acc_b 0.340 reliance +0.647
[cpu] ok     lsb_svm_m3_r0.998_s10                            18.2s  acc_a 0.985 acc_b 0.248 reliance +0.737
[cpu] ok     lsb_svm_m3_r0.998_s16                            16.3s  acc_a 0.993 acc_b 0.227 reliance +0.766
[cpu] ok     lsb_svm_m3_r0.998_s11                            34.8s  acc_a 0.986 acc_b 0.264 reliance +0.722
[cpu] ok     lsb_svm_m3_r0.998_s13                            27.1s  acc_a 0.994 acc_b 0.211 reliance +0.783
[cpu] ok     lsb_svm_m3_r0.998_s12                            31.6s  acc_a 0.991 acc_b 0.291 reliance +0.700
[cpu] ok     lsb_svm_m3_r0.998_s14                            35.7s  acc_a 0.975 acc_b 0.300 reliance +0.675
[cpu] ok     lsb_svm_m3_r0.998_s15                            37.9s  acc_a 0.980 acc_b 0.304 reliance +0.676
[cpu] ok     lsb_svm_m3_r1_s4                                 15.8s  acc_a 0.997 acc_b 0.205 reliance +0.791
[cpu] ok     lsb_svm_m3_r0.998_s19                            19.9s  acc_a 0.979 acc_b 0.280 reliance +0.699
[cpu] ok     lsb_svm_m3_r0.998_s17                            35.0s  acc_a 0.973 acc_b 0.311 reliance +0.662
[cpu] ok     lsb_svm_m3_r0.998_s18                            35.1s  acc_a 0.976 acc_b 0.303 reliance +0.672
[cpu] ok     lsb_svm_m3_r1_s7                                 20.2s  acc_a 0.984 acc_b 0.247 reliance +0.736
[cpu] ok     lsb_svm_m3_r1_s8                                 19.8s  acc_a 0.982 acc_b 0.251 reliance +0.731
[cpu] ok     lsb_svm_m3_r1_s6                                 30.7s  acc_a 0.994 acc_b 0.214 reliance +0.780
[cpu] ok     lsb_svm_m3_r1_s9                                 16.6s  acc_a 0.993 acc_b 0.215 reliance +0.777
[cpu] ok     lsb_svm_m3_r1_s5                                 40.1s  acc_a 0.990 acc_b 0.233 reliance +0.757
[cpu] ok     lsb_svm_m3_r1_s10                                18.7s  acc_a 0.987 acc_b 0.235 reliance +0.752
[cpu] ok     lsb_svm_m3_r1_s16                                16.1s  acc_a 0.996 acc_b 0.208 reliance +0.788
[cpu] ok     lsb_svm_m3_r1_s12                                31.5s  acc_a 0.994 acc_b 0.215 reliance +0.779
[cpu] ok     lsb_svm_m3_r1_s13                                27.5s  acc_a 0.996 acc_b 0.209 reliance +0.786
[cpu] ok     lsb_svm_m3_r1_s11                                36.2s  acc_a 0.989 acc_b 0.234 reliance +0.755
[cpu] ok     lsb_svm_m3_r1_s14                                35.0s  acc_a 0.977 acc_b 0.285 reliance +0.692
[cpu] ok     lsb_svm_m3_r1_s15                                36.4s  acc_a 0.982 acc_b 0.259 reliance +0.723
[cpu] ok     lsb_svm_m3_r1_s19                                19.3s  acc_a 0.981 acc_b 0.264 reliance +0.717
[cpu] ok     lsb_svm_m3_r1_s17                                31.2s  acc_a 0.976 acc_b 0.301 reliance +0.675
[cpu] ok     lsb_svm_m3_r1_s18                                31.6s  acc_a 0.977 acc_b 0.290 reliance +0.686
finished in 139.2 min: {'ok': 3838, 'failed': 2}
== disk after
14G	artifacts/zoo
ada5:/home2/kaushik.yadala   50G   39G   12G  77% /home2/kaushik.yadala
== summary
# Zoo — reliance vs rho (all zoo models so far)

reliance = acc A − acc B. Mean ± std over all models in each cell (pilot: one model per seed, each seed with its own mapping; zoo: every seed × every mapping).

## colour: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.055 ± 0.015 | 0.122 ± 0.030 | 0.200 ± 0.051 | 0.375 ± 0.094 | 0.724 ± 0.083 | 0.800 ± 0.000 |
| lr | 0.114 ± 0.024 | 0.183 ± 0.038 | 0.260 ± 0.043 | 0.374 ± 0.037 | 0.547 ± 0.034 | 0.786 ± 0.025 |
| mlp | 0.124 ± 0.011 | 0.250 ± 0.026 | 0.389 ± 0.042 | 0.566 ± 0.063 | 0.712 ± 0.030 | 0.794 ± 0.006 |
| resnet_linear | 0.137 ± 0.012 | 0.225 ± 0.019 | 0.317 ± 0.028 | 0.430 ± 0.045 | 0.616 ± 0.062 | 0.766 ± 0.016 |
| svm | 0.109 ± 0.051 | 0.193 ± 0.111 | 0.279 ± 0.170 | 0.362 ± 0.226 | 0.442 ± 0.270 | 0.507 ± 0.292 |

## colour: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.94 / 0.06 | 1.00 / 0.87 / 0.13 | 1.00 / 0.80 / 0.22 | 1.00 / 0.62 / 0.44 | 1.00 / 0.27 / 0.89 | 1.00 / 0.20 / 1.00 |
| lr | 0.99 / 0.87 / 0.13 | 0.99 / 0.81 / 0.21 | 0.99 / 0.73 / 0.30 | 1.00 / 0.62 / 0.45 | 1.00 / 0.45 / 0.67 | 1.00 / 0.21 / 0.98 |
| mlp | 0.99 / 0.86 / 0.13 | 0.99 / 0.74 / 0.27 | 0.99 / 0.60 / 0.44 | 0.99 / 0.43 / 0.66 | 1.00 / 0.29 / 0.85 | 1.00 / 0.21 / 0.99 |
| resnet_linear | 0.99 / 0.85 / 0.15 | 0.99 / 0.77 / 0.25 | 0.99 / 0.68 / 0.36 | 1.00 / 0.57 / 0.51 | 1.00 / 0.38 / 0.75 | 1.00 / 0.23 / 0.95 |
| svm | 0.99 / 0.88 / 0.13 | 0.99 / 0.80 / 0.24 | 0.99 / 0.71 / 0.34 | 0.99 / 0.63 / 0.45 | 0.99 / 0.55 / 0.55 | 1.00 / 0.49 / 0.63 |

## lsb: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.047 ± 0.011 | 0.101 ± 0.027 | 0.168 ± 0.037 | 0.291 ± 0.072 | 0.581 ± 0.116 | 0.799 ± 0.001 |
| lr | 0.324 ± 0.004 | 0.442 ± 0.008 | 0.518 ± 0.014 | 0.600 ± 0.017 | 0.706 ± 0.013 | 0.800 ± 0.000 |
| mlp | 0.112 ± 0.016 | 0.218 ± 0.027 | 0.349 ± 0.044 | 0.503 ± 0.055 | 0.675 ± 0.035 | 0.788 ± 0.010 |
| resnet_linear | 0.014 ± 0.010 | 0.016 ± 0.013 | 0.017 ± 0.013 | 0.018 ± 0.014 | 0.018 ± 0.014 | 0.018 ± 0.014 |
| svm | 0.321 ± 0.094 | 0.515 ± 0.114 | 0.615 ± 0.091 | 0.675 ± 0.064 | 0.716 ± 0.043 | 0.747 ± 0.036 |

## lsb: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.95 / 0.05 | 1.00 / 0.90 / 0.12 | 1.00 / 0.83 / 0.20 | 1.00 / 0.71 / 0.35 | 1.00 / 0.42 / 0.72 | 1.00 / 0.20 / 1.00 |
| lr | 0.96 / 0.64 / 0.39 | 0.98 / 0.54 / 0.52 | 0.99 / 0.47 / 0.61 | 0.99 / 0.39 / 0.72 | 1.00 / 0.29 / 0.87 | 1.00 / 0.20 / 1.00 |
| mlp | 0.99 / 0.87 / 0.13 | 0.99 / 0.77 / 0.25 | 0.99 / 0.64 / 0.41 | 1.00 / 0.49 / 0.61 | 1.00 / 0.32 / 0.83 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 |
| svm | 0.96 / 0.64 / 0.41 | 0.97 / 0.46 / 0.65 | 0.98 / 0.36 / 0.77 | 0.98 / 0.31 / 0.85 | 0.98 / 0.27 / 0.90 | 0.99 / 0.24 / 0.93 |

![reliance](reliance_vs_rho.png)
![acc_b](acc_vs_rho.png)
![cue_follow_c](cue_follow_vs_rho.png)
![reliance zoom](reliance_vs_rho_zoom.png)

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (960 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 230 | 23.2 | 58.2 | 6.2 |
| cnn | cuda:1 | 245 | 21.8 | 53.8 | 5.8 |
| cnn | cuda:2 | 242 | 22.2 | 58.0 | 5.9 |
| cnn | cuda:3 | 243 | 22.1 | 68.1 | 5.9 |
| lr | cpu | 960 | 32.7 | 94.6 | 8.7 |
| mlp | cuda:0 | 241 | 10.8 | 27.1 | 2.9 |
| mlp | cuda:1 | 241 | 10.8 | 28.4 | 2.9 |
| mlp | cuda:2 | 232 | 11.1 | 26.3 | 3.0 |
| mlp | cuda:3 | 246 | 10.6 | 31.6 | 2.8 |
| resnet_linear | cuda:0 | 233 | 20.7 | 37.1 | 5.5 |
| resnet_linear | cuda:1 | 235 | 20.5 | 39.9 | 5.5 |
| resnet_linear | cuda:2 | 246 | 19.5 | 40.7 | 5.2 |
| resnet_linear | cuda:3 | 246 | 19.6 | 35.3 | 5.2 |
| svm | cpu | 958 | 43.5 | 132.2 | 11.6 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

4798 models summarised from `artifacts/zoo`.

written to results/zoo
```

</details>

## 2026-10-18 — Hand checks of the full zoo (mac, results/zoo/runs.csv from job 26098)

```
4798 rows; missing: colour_svm_m0_r0.99_s9, colour_svm_m3_r0.95_s18 (no error line, no error.txt)
cell counts: 58 cells x 80 models, 2 cells x 79; reliance == acc_a - acc_b for all; min acc_a 0.9415
job output: "finished in 139.2 min: {'ok': 3838, 'failed': 2}", exit status 0, run row "0 failed"

colour SVM, mean reliance at rho = 1 per seed (sorted):
0.04 s13 gamma 2.16 C 5.10 ppc4 | 0.08 s18 1.03 0.16 ppc4 | 0.09 s9 1.41 0.42 ppc4
0.10 s7 0.79 0.11 ppc4 | 0.10 s5 0.84 0.12 ppc4 | 0.30 s0 1.26 2.57 ppc4 | 0.32 s2 1.27 0.51 ppc4
0.36 s1 1.70 4.15 ppc4 | 0.52 s11 1.18 1.99 ppc4 | 0.59 s6 0.57 6.39 ppc4 | 0.61 s8 0.73 6.72 ppc4
0.74 s16 0.75 1.43 ppc7 | 0.76 s17 1.49 0.67 ppc7 | 0.77 s10 1.56 0.10 ppc7 | 0.77 s19 1.61 0.18 ppc7
0.79 s14 1.03 4.32 ppc7 | 0.80 s4 0.37 1.67 ppc7 | 0.80 s15 0.83 1.30 ppc7 | 0.80 s12 0.35 2.63 ppc7
0.80 s3 0.42 1.42 ppc7
```

## 2026-10-18 14:45 — Full zoo, seeds 0-19 (4,800 models) (job 26291)

- node: gnode058; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: a5d4c47
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/zoo.py --seeds 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --gpus 0 1 2 3`
- finished: 2026-10-18 14:57, 11 min, exit status 0

<details><summary>full output</summary>

```
== Sun Oct 18 02:45:53 PM IST 2026 on gnode058, GPUs [0 1 2 3], features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
index, name, memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 11264 MiB
== disk before
ada5:/home2/kaushik.yadala   50G   39G   12G  77% /home2/kaushik.yadala
14G	artifacts/zoo
zoo: 4800 specs (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], rho (0.95, 0.98, 0.99, 0.995, 0.998, 1.0)), 4798 done, 2 to run (0 GPU / 2 CPU); by kind {'svm': 2}
rough estimate: 0.0 h
2 to run (0 GPU, 2 CPU), 4798 already done; by kind {'svm': 2}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b4 / colour / train: done
  features hog_ppc4_o12_b4 / colour / val: done
  features hog_ppc4_o12_b4 / colour / test_a: done
  features hog_ppc4_o9_b4 / colour / train: done
  features hog_ppc4_o9_b4 / colour / val: done
  features hog_ppc4_o9_b4 / colour / test_a: done
[cpu] ok     colour_svm_m0_r0.99_s9                           57.2s  acc_a 0.984 acc_b 0.902 reliance +0.082
[cpu] ok     colour_svm_m3_r0.95_s18                          63.4s  acc_a 0.982 acc_b 0.922 reliance +0.060
finished in 1.1 min: {'ok': 2}
== disk after
14G	artifacts/zoo
ada5:/home2/kaushik.yadala   50G   39G   12G  77% /home2/kaushik.yadala
== summary
# Zoo — reliance vs rho (all zoo models so far)

reliance = acc A − acc B. Mean ± std over all models in each cell (pilot: one model per seed, each seed with its own mapping; zoo: every seed × every mapping).

## colour: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.055 ± 0.015 | 0.122 ± 0.030 | 0.200 ± 0.051 | 0.375 ± 0.094 | 0.724 ± 0.083 | 0.800 ± 0.000 |
| lr | 0.114 ± 0.024 | 0.183 ± 0.038 | 0.260 ± 0.043 | 0.374 ± 0.037 | 0.547 ± 0.034 | 0.786 ± 0.025 |
| mlp | 0.124 ± 0.011 | 0.250 ± 0.026 | 0.389 ± 0.042 | 0.566 ± 0.063 | 0.712 ± 0.030 | 0.794 ± 0.006 |
| resnet_linear | 0.137 ± 0.012 | 0.225 ± 0.019 | 0.317 ± 0.028 | 0.430 ± 0.045 | 0.616 ± 0.062 | 0.766 ± 0.016 |
| svm | 0.108 ± 0.051 | 0.193 ± 0.111 | 0.276 ± 0.170 | 0.362 ± 0.226 | 0.442 ± 0.270 | 0.507 ± 0.292 |

## colour: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.94 / 0.06 | 1.00 / 0.87 / 0.13 | 1.00 / 0.80 / 0.22 | 1.00 / 0.62 / 0.44 | 1.00 / 0.27 / 0.89 | 1.00 / 0.20 / 1.00 |
| lr | 0.99 / 0.87 / 0.13 | 0.99 / 0.81 / 0.21 | 0.99 / 0.73 / 0.30 | 1.00 / 0.62 / 0.45 | 1.00 / 0.45 / 0.67 | 1.00 / 0.21 / 0.98 |
| mlp | 0.99 / 0.86 / 0.13 | 0.99 / 0.74 / 0.27 | 0.99 / 0.60 / 0.44 | 0.99 / 0.43 / 0.66 | 1.00 / 0.29 / 0.85 | 1.00 / 0.21 / 0.99 |
| resnet_linear | 0.99 / 0.85 / 0.15 | 0.99 / 0.77 / 0.25 | 0.99 / 0.68 / 0.36 | 1.00 / 0.57 / 0.51 | 1.00 / 0.38 / 0.75 | 1.00 / 0.23 / 0.95 |
| svm | 0.99 / 0.88 / 0.13 | 0.99 / 0.80 / 0.24 | 0.99 / 0.72 / 0.34 | 0.99 / 0.63 / 0.45 | 0.99 / 0.55 / 0.55 | 1.00 / 0.49 / 0.63 |

## lsb: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.047 ± 0.011 | 0.101 ± 0.027 | 0.168 ± 0.037 | 0.291 ± 0.072 | 0.581 ± 0.116 | 0.799 ± 0.001 |
| lr | 0.324 ± 0.004 | 0.442 ± 0.008 | 0.518 ± 0.014 | 0.600 ± 0.017 | 0.706 ± 0.013 | 0.800 ± 0.000 |
| mlp | 0.112 ± 0.016 | 0.218 ± 0.027 | 0.349 ± 0.044 | 0.503 ± 0.055 | 0.675 ± 0.035 | 0.788 ± 0.010 |
| resnet_linear | 0.014 ± 0.010 | 0.016 ± 0.013 | 0.017 ± 0.013 | 0.018 ± 0.014 | 0.018 ± 0.014 | 0.018 ± 0.014 |
| svm | 0.321 ± 0.094 | 0.515 ± 0.114 | 0.615 ± 0.091 | 0.675 ± 0.064 | 0.716 ± 0.043 | 0.747 ± 0.036 |

## lsb: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.95 / 0.05 | 1.00 / 0.90 / 0.12 | 1.00 / 0.83 / 0.20 | 1.00 / 0.71 / 0.35 | 1.00 / 0.42 / 0.72 | 1.00 / 0.20 / 1.00 |
| lr | 0.96 / 0.64 / 0.39 | 0.98 / 0.54 / 0.52 | 0.99 / 0.47 / 0.61 | 0.99 / 0.39 / 0.72 | 1.00 / 0.29 / 0.87 | 1.00 / 0.20 / 1.00 |
| mlp | 0.99 / 0.87 / 0.13 | 0.99 / 0.77 / 0.25 | 0.99 / 0.64 / 0.41 | 1.00 / 0.49 / 0.61 | 1.00 / 0.32 / 0.83 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 | 0.97 / 0.95 / 0.02 |
| svm | 0.96 / 0.64 / 0.41 | 0.97 / 0.46 / 0.65 | 0.98 / 0.36 / 0.77 | 0.98 / 0.31 / 0.85 | 0.98 / 0.27 / 0.90 | 0.99 / 0.24 / 0.93 |

![reliance](reliance_vs_rho.png)
![acc_b](acc_vs_rho.png)
![cue_follow_c](cue_follow_vs_rho.png)
![reliance zoom](reliance_vs_rho_zoom.png)

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (960 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 230 | 23.2 | 58.2 | 6.2 |
| cnn | cuda:1 | 245 | 21.8 | 53.8 | 5.8 |
| cnn | cuda:2 | 242 | 22.2 | 58.0 | 5.9 |
| cnn | cuda:3 | 243 | 22.1 | 68.1 | 5.9 |
| lr | cpu | 960 | 32.7 | 94.6 | 8.7 |
| mlp | cuda:0 | 241 | 10.8 | 27.1 | 2.9 |
| mlp | cuda:1 | 241 | 10.8 | 28.4 | 2.9 |
| mlp | cuda:2 | 232 | 11.1 | 26.3 | 3.0 |
| mlp | cuda:3 | 246 | 10.6 | 31.6 | 2.8 |
| resnet_linear | cuda:0 | 233 | 20.7 | 37.1 | 5.5 |
| resnet_linear | cuda:1 | 235 | 20.5 | 39.9 | 5.5 |
| resnet_linear | cuda:2 | 246 | 19.5 | 40.7 | 5.2 |
| resnet_linear | cuda:3 | 246 | 19.6 | 35.3 | 5.2 |
| svm | cpu | 960 | 43.5 | 132.2 | 11.6 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

4800 models summarised from `artifacts/zoo`.

written to results/zoo
```

</details>

## 2026-10-28 — Probe types + meta-classifiers: tests and smoke run (mac)

- `uv run pytest -q` → **107 passed** (new `tests/test_probes.py`; detector tests cover lr, mlp, rf, mtl).
- `noise`, `mnist`, `cued` from `probes/generate.py` checked pixel-identical to the Stage 3 generator
  (`probes/random.py` at HEAD), both families, k = 64.
- Timing of one outer fold at full size (synthetic 1,600 × 640, 16 seeds, 12 threads): rf_classifier 39 s,
  rf_regressor 35 s, mlp_multitask 49 s; single sklearn MLP fits 0.1–1.1 s.
- Smoke run of `scripts/detect.py --k 8 --families lsb --jobs 1 --no-extra` on 24 quickly trained LSB LR
  models (3 seeds, ρ 0.95/0.99, max_iter 5) with all heads (old 3 probe types): runs end to end, 3.8 min;
  numbers meaningless at this size.
- `scripts/show_probes.py` → `results/probes/examples_colour.png`, `examples_lsb.png`.

## 2026-10-28 — Probe-group experiments + Ada job chain: smoke test (mac)

- `uv run pytest -q` → **109 passed**.
- On the 24-model smoke zoo (LSB LR, 3 seeds, k = 8, heads lr + rf): `detect.py --no-probe` on an empty
  cache exits with "24 models are missing … fill the cache first"; `--descriptors-only` probes 24 models
  (all 8 LSB types) and stops; `--groups types | tiers | cumulative --no-probe` each run from the cache
  and write their summary (rf only on the heavy groups: cued in types, tier0 in tiers). Numbers meaningless.
- Probing cost from job 25385: 480 models × 192 probes in 24 s → full zoo × 512 probes ≈ 10–15 min.

## 2026-10-28 — Detector cost per setting (mac, synthetic 1,600 × 320, 16 seeds, 12 threads)

- `evaluate_detector` one setting: lr 0.2 min; mlp 34.9 min with leave-one-seed-out inner tuning
  (15 inner folds, ~7,200 fits) → **8.5 min** with 4 seed-grouped inner folds (now the default for mlp).
- Estimate per detector job at 40 CPUs on Ada: ~3–4 h (types, tiers, cumulative), chained → ~10–12 h total.
- `uv run pytest -q` → 109 passed.

## 2026-10-28 19:40 — Descriptors, all probe types (k=64 per type) (job 45093)

- node: gnode050; GPUs: 0; CPUs: 8
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 6fca0a1
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/detect.py --runs artifacts/zoo --k 64 --descriptors-only`
- finished: 2026-10-28 19:53, 13 min, exit status 0

<details><summary>full output</summary>

```
== Wed Oct 28 07:40:46 PM IST 2026 on gnode050, GPU 0
colour: 2400 models, 0 cached descriptors, 2400 to probe
  descriptors: 50/2400 models (5s)
  descriptors: 100/2400 models (7s)
  descriptors: 150/2400 models (10s)
  descriptors: 200/2400 models (13s)
  descriptors: 250/2400 models (15s)
  descriptors: 300/2400 models (18s)
  descriptors: 350/2400 models (21s)
  descriptors: 400/2400 models (23s)
  descriptors: 450/2400 models (26s)
  descriptors: 500/2400 models (35s)
  descriptors: 550/2400 models (54s)
  descriptors: 600/2400 models (72s)
  descriptors: 650/2400 models (89s)
  descriptors: 700/2400 models (106s)
  descriptors: 750/2400 models (124s)
  descriptors: 800/2400 models (141s)
  descriptors: 850/2400 models (160s)
  descriptors: 900/2400 models (179s)
  descriptors: 950/2400 models (198s)
  descriptors: 1000/2400 models (206s)
  descriptors: 1050/2400 models (211s)
  descriptors: 1100/2400 models (216s)
  descriptors: 1150/2400 models (221s)
  descriptors: 1200/2400 models (226s)
  descriptors: 1250/2400 models (231s)
  descriptors: 1300/2400 models (237s)
  descriptors: 1350/2400 models (242s)
  descriptors: 1400/2400 models (247s)
  descriptors: 1450/2400 models (258s)
  descriptors: 1500/2400 models (265s)
  descriptors: 1550/2400 models (271s)
  descriptors: 1600/2400 models (278s)
  descriptors: 1650/2400 models (284s)
  descriptors: 1700/2400 models (290s)
  descriptors: 1750/2400 models (297s)
  descriptors: 1800/2400 models (303s)
  descriptors: 1850/2400 models (310s)
  descriptors: 1900/2400 models (316s)
  descriptors: 1950/2400 models (333s)
  descriptors: 2000/2400 models (357s)
  descriptors: 2050/2400 models (380s)
  descriptors: 2100/2400 models (405s)
  descriptors: 2150/2400 models (427s)
  descriptors: 2200/2400 models (452s)
  descriptors: 2250/2400 models (475s)
  descriptors: 2300/2400 models (499s)
  descriptors: 2350/2400 models (522s)
  descriptors: 2400/2400 models (546s)
lsb: 2400 models, 0 cached descriptors, 2400 to probe
  descriptors: 50/2400 models (2s)
  descriptors: 100/2400 models (5s)
  descriptors: 150/2400 models (7s)
  descriptors: 200/2400 models (10s)
  descriptors: 250/2400 models (12s)
  descriptors: 300/2400 models (15s)
  descriptors: 350/2400 models (17s)
  descriptors: 400/2400 models (19s)
  descriptors: 450/2400 models (22s)
  descriptors: 500/2400 models (24s)
  descriptors: 550/2400 models (25s)
  descriptors: 600/2400 models (26s)
  descriptors: 650/2400 models (27s)
  descriptors: 700/2400 models (28s)
  descriptors: 750/2400 models (29s)
  descriptors: 800/2400 models (29s)
  descriptors: 850/2400 models (30s)
  descriptors: 900/2400 models (31s)
  descriptors: 950/2400 models (32s)
  descriptors: 1000/2400 models (38s)
  descriptors: 1050/2400 models (44s)
  descriptors: 1100/2400 models (51s)
  descriptors: 1150/2400 models (57s)
  descriptors: 1200/2400 models (64s)
  descriptors: 1250/2400 models (70s)
  descriptors: 1300/2400 models (77s)
  descriptors: 1350/2400 models (83s)
  descriptors: 1400/2400 models (90s)
  descriptors: 1450/2400 models (96s)
  descriptors: 1500/2400 models (101s)
  descriptors: 1550/2400 models (107s)
  descriptors: 1600/2400 models (112s)
  descriptors: 1650/2400 models (117s)
  descriptors: 1700/2400 models (123s)
  descriptors: 1750/2400 models (128s)
  descriptors: 1800/2400 models (133s)
  descriptors: 1850/2400 models (139s)
  descriptors: 1900/2400 models (144s)
  descriptors: 1950/2400 models (151s)
  descriptors: 2000/2400 models (159s)
  descriptors: 2050/2400 models (167s)
  descriptors: 2100/2400 models (175s)
  descriptors: 2150/2400 models (183s)
  descriptors: 2200/2400 models (191s)
  descriptors: 2250/2400 models (199s)
  descriptors: 2300/2400 models (207s)
  descriptors: 2350/2400 models (215s)
  descriptors: 2400/2400 models (223s)
descriptor cache is up to date
```

</details>

## 2026-10-28 19:54 — Detector, types probe groups (k=64 per type) (job 45094)

- node: gnode071; GPUs: 0; CPUs: 38
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 6fca0a1
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/detect.py --runs artifacts/zoo --groups types --out results/detector/types --k 64 --no-probe --jobs 38`
- finished: 2026-10-29 03:36, 462 min, exit status 0

<details><summary>full output</summary>

```
== Wed Oct 28 07:54:02 PM IST 2026 on gnode071
colour: 2400 models, 2400 cached descriptors, 0 to probe
colour: holding out 480 models from locked test seeds [16, 17, 18, 19]; 1920 development models
  colour grid      noise        logp     lr   mapping acc 0.603  reliance spearman 0.175 (within-rho 0.183) R2 -0.072
  colour grid      noise        logp     mlp  mapping acc 0.434  reliance spearman 0.118 (within-rho 0.132) R2 -0.021
  colour grid      noise        centred  lr   mapping acc 0.644  reliance spearman 0.214 (within-rho 0.194) R2 0.023
  colour grid      noise        centred  mlp  mapping acc 0.484  reliance spearman 0.161 (within-rho 0.156) R2 -0.022
  colour grid      noise        entropy  lr   mapping acc 0.295  reliance spearman 0.150 (within-rho 0.165) R2 -0.005
  colour grid      noise        entropy  mlp  mapping acc 0.334  reliance spearman 0.326 (within-rho 0.243) R2 0.067
  colour grid      mnist        logp     lr   mapping acc 0.671  reliance spearman 0.856 (within-rho 0.695) R2 0.752
  colour grid      mnist        logp     mlp  mapping acc 0.772  reliance spearman 0.927 (within-rho 0.785) R2 0.893
  colour grid      mnist        centred  lr   mapping acc 0.645  reliance spearman 0.823 (within-rho 0.703) R2 0.655
  colour grid      mnist        centred  mlp  mapping acc 0.794  reliance spearman 0.908 (within-rho 0.808) R2 0.858
  colour grid      mnist        entropy  lr   mapping acc 0.484  reliance spearman 0.820 (within-rho 0.766) R2 0.714
  colour grid      mnist        entropy  mlp  mapping acc 0.597  reliance spearman 0.868 (within-rho 0.741) R2 0.814
  colour grid      smooth       logp     lr   mapping acc 0.699  reliance spearman 0.262 (within-rho 0.168) R2 -0.043
  colour grid      smooth       logp     mlp  mapping acc 0.560  reliance spearman 0.208 (within-rho 0.245) R2 0.025
  colour grid      smooth       centred  lr   mapping acc 0.739  reliance spearman 0.269 (within-rho 0.211) R2 0.068
  colour grid      smooth       centred  mlp  mapping acc 0.626  reliance spearman 0.205 (within-rho 0.190) R2 -0.002
  colour grid      smooth       entropy  lr   mapping acc 0.284  reliance spearman 0.179 (within-rho 0.206) R2 0.009
  colour grid      smooth       entropy  mlp  mapping acc 0.346  reliance spearman 0.352 (within-rho 0.292) R2 0.140
  colour grid      mnist_noisy  logp     lr   mapping acc 0.631  reliance spearman 0.736 (within-rho 0.530) R2 0.484
  colour grid      mnist_noisy  logp     mlp  mapping acc 0.671  reliance spearman 0.800 (within-rho 0.615) R2 0.666
  colour grid      mnist_noisy  centred  lr   mapping acc 0.628  reliance spearman 0.685 (within-rho 0.465) R2 0.388
  colour grid      mnist_noisy  centred  mlp  mapping acc 0.695  reliance spearman 0.807 (within-rho 0.627) R2 0.662
  colour grid      mnist_noisy  entropy  lr   mapping acc 0.401  reliance spearman 0.577 (within-rho 0.534) R2 0.414
  colour grid      mnist_noisy  entropy  mlp  mapping acc 0.474  reliance spearman 0.746 (within-rho 0.637) R2 0.624
  colour grid      rand_tint    logp     lr   mapping acc 0.999  reliance spearman 0.918 (within-rho 0.751) R2 0.853
  colour grid      rand_tint    logp     mlp  mapping acc 0.999  reliance spearman 0.962 (within-rho 0.862) R2 0.943
  colour grid      rand_tint    centred  lr   mapping acc 0.998  reliance spearman 0.857 (within-rho 0.701) R2 0.738
  colour grid      rand_tint    centred  mlp  mapping acc 0.999  reliance spearman 0.939 (within-rho 0.831) R2 0.907
  colour grid      rand_tint    entropy  lr   mapping acc 0.934  reliance spearman 0.898 (within-rho 0.765) R2 0.822
  colour grid      rand_tint    entropy  mlp  mapping acc 0.943  reliance spearman 0.936 (within-rho 0.801) R2 0.895
  colour grid      cued         logp     lr   mapping acc 1.000  reliance spearman 0.953 (within-rho 0.815) R2 0.908
  colour grid      cued         logp     mlp  mapping acc 1.000  reliance spearman 0.985 (within-rho 0.929) R2 0.976
  colour grid      cued         logp     rf   mapping acc 1.000  reliance spearman 0.987 (within-rho 0.946) R2 0.970
  colour grid      cued         logp     mtl  mapping acc 1.000  reliance spearman 0.988 (within-rho 0.930) R2 0.980
  colour grid      cued         centred  lr   mapping acc 1.000  reliance spearman 0.900 (within-rho 0.729) R2 0.786
  colour grid      cued         centred  mlp  mapping acc 1.000  reliance spearman 0.966 (within-rho 0.871) R2 0.943
  colour grid      cued         centred  rf   mapping acc 1.000  reliance spearman 0.971 (within-rho 0.924) R2 0.929
  colour grid      cued         centred  mtl  mapping acc 1.000  reliance spearman 0.959 (within-rho 0.837) R2 0.932
  colour grid      cued         entropy  lr   mapping acc 0.984  reliance spearman 0.895 (within-rho 0.573) R2 0.688
  colour grid      cued         entropy  mlp  mapping acc 0.984  reliance spearman 0.943 (within-rho 0.743) R2 0.888
  colour grid      cued         entropy  rf   mapping acc 0.999  reliance spearman 0.958 (within-rho 0.810) R2 0.837
  colour grid      cued         entropy  mtl  mapping acc 0.984  reliance spearman 0.940 (within-rho 0.724) R2 0.877
  colour grid      cue_only     logp     lr   mapping acc 1.000  reliance spearman 0.867 (within-rho 0.716) R2 0.742
  colour grid      cue_only     logp     mlp  mapping acc 1.000  reliance spearman 0.908 (within-rho 0.774) R2 0.839
  colour grid      cue_only     centred  lr   mapping acc 1.000  reliance spearman 0.827 (within-rho 0.701) R2 0.667
  colour grid      cue_only     centred  mlp  mapping acc 1.000  reliance spearman 0.909 (within-rho 0.776) R2 0.854
  colour grid      cue_only     entropy  lr   mapping acc 0.867  reliance spearman 0.630 (within-rho 0.464) R2 0.428
  colour grid      cue_only     entropy  mlp  mapping acc 0.938  reliance spearman 0.750 (within-rho 0.544) R2 0.617
  colour grid      cue_partial  logp     lr   mapping acc 0.968  reliance spearman 0.876 (within-rho 0.735) R2 0.780
  colour grid      cue_partial  logp     mlp  mapping acc 0.961  reliance spearman 0.929 (within-rho 0.803) R2 0.890
  colour grid      cue_partial  centred  lr   mapping acc 0.971  reliance spearman 0.839 (within-rho 0.715) R2 0.686
  colour grid      cue_partial  centred  mlp  mapping acc 0.971  reliance spearman 0.917 (within-rho 0.772) R2 0.874
  colour grid      cue_partial  entropy  lr   mapping acc 0.739  reliance spearman 0.849 (within-rho 0.809) R2 0.752
  colour grid      cue_partial  entropy  mlp  mapping acc 0.770  reliance spearman 0.903 (within-rho 0.770) R2 0.854
  colour with_1.0  noise        logp     lr   mapping acc 0.554  reliance spearman 0.285 (within-rho 0.204) R2 0.084
  colour with_1.0  noise        centred  lr   mapping acc 0.587  reliance spearman 0.275 (within-rho 0.173) R2 0.063
  colour with_1.0  noise        entropy  lr   mapping acc 0.307  reliance spearman 0.219 (within-rho 0.135) R2 0.046
  colour with_1.0  mnist        logp     lr   mapping acc 0.701  reliance spearman 0.859 (within-rho 0.618) R2 0.750
  colour with_1.0  mnist        centred  lr   mapping acc 0.685  reliance spearman 0.854 (within-rho 0.642) R2 0.725
  colour with_1.0  mnist        entropy  lr   mapping acc 0.489  reliance spearman 0.802 (within-rho 0.687) R2 0.644
  colour with_1.0  smooth       logp     lr   mapping acc 0.701  reliance spearman 0.345 (within-rho 0.233) R2 0.149
  colour with_1.0  smooth       centred  lr   mapping acc 0.741  reliance spearman 0.338 (within-rho 0.206) R2 0.150
  colour with_1.0  smooth       entropy  lr   mapping acc 0.324  reliance spearman 0.277 (within-rho 0.179) R2 0.091
  colour with_1.0  mnist_noisy  logp     lr   mapping acc 0.671  reliance spearman 0.725 (within-rho 0.393) R2 0.488
  colour with_1.0  mnist_noisy  centred  lr   mapping acc 0.660  reliance spearman 0.680 (within-rho 0.338) R2 0.425
  colour with_1.0  mnist_noisy  entropy  lr   mapping acc 0.406  reliance spearman 0.567 (within-rho 0.414) R2 0.379
  colour with_1.0  rand_tint    logp     lr   mapping acc 0.999  reliance spearman 0.892 (within-rho 0.678) R2 0.809
  colour with_1.0  rand_tint    centred  lr   mapping acc 0.999  reliance spearman 0.870 (within-rho 0.652) R2 0.770
  colour with_1.0  rand_tint    entropy  lr   mapping acc 0.909  reliance spearman 0.875 (within-rho 0.560) R2 0.767
  colour with_1.0  cued         logp     lr   mapping acc 1.000  reliance spearman 0.657 (within-rho 0.264) R2 0.076
  colour with_1.0  cued         centred  lr   mapping acc 1.000  reliance spearman 0.869 (within-rho 0.673) R2 0.752
  colour with_1.0  cued         entropy  lr   mapping acc 0.948  reliance spearman 0.829 (within-rho 0.289) R2 0.667
  colour with_1.0  cue_only     logp     lr   mapping acc 0.999  reliance spearman 0.826 (within-rho 0.653) R2 0.679
  colour with_1.0  cue_only     centred  lr   mapping acc 0.999  reliance spearman 0.836 (within-rho 0.654) R2 0.693
  colour with_1.0  cue_only     entropy  lr   mapping acc 0.836  reliance spearman 0.666 (within-rho 0.349) R2 0.455
  colour with_1.0  cue_partial  logp     lr   mapping acc 0.968  reliance spearman 0.871 (within-rho 0.660) R2 0.768
  colour with_1.0  cue_partial  centred  lr   mapping acc 0.968  reliance spearman 0.860 (within-rho 0.664) R2 0.731
  colour with_1.0  cue_partial  entropy  lr   mapping acc 0.733  reliance spearman 0.826 (within-rho 0.670) R2 0.693
lsb: 2400 models, 2400 cached descriptors, 0 to probe
lsb: holding out 480 models from locked test seeds [16, 17, 18, 19]; 1920 development models
  lsb    grid      noise        logp     lr   mapping acc 0.803  reliance spearman 0.561 (within-rho 0.499) R2 0.240
  lsb    grid      noise        logp     mlp  mapping acc 0.796  reliance spearman 0.687 (within-rho 0.675) R2 0.418
  lsb    grid      noise        centred  lr   mapping acc 0.822  reliance spearman 0.568 (within-rho 0.498) R2 0.245
  lsb    grid      noise        centred  mlp  mapping acc 0.806  reliance spearman 0.644 (within-rho 0.603) R2 0.368
  lsb    grid      noise        entropy  lr   mapping acc 0.393  reliance spearman 0.494 (within-rho 0.542) R2 0.274
  lsb    grid      noise        entropy  mlp  mapping acc 0.417  reliance spearman 0.557 (within-rho 0.622) R2 0.348
  lsb    grid      mnist        logp     lr   mapping acc 0.566  reliance spearman 0.937 (within-rho 0.883) R2 0.886
  lsb    grid      mnist        logp     mlp  mapping acc 0.627  reliance spearman 0.970 (within-rho 0.925) R2 0.945
  lsb    grid      mnist        centred  lr   mapping acc 0.569  reliance spearman 0.919 (within-rho 0.861) R2 0.840
  lsb    grid      mnist        centred  mlp  mapping acc 0.648  reliance spearman 0.958 (within-rho 0.907) R2 0.923
  lsb    grid      mnist        entropy  lr   mapping acc 0.514  reliance spearman 0.904 (within-rho 0.902) R2 0.791
  lsb    grid      mnist        entropy  mlp  mapping acc 0.563  reliance spearman 0.956 (within-rho 0.913) R2 0.912
  lsb    grid      smooth       logp     lr   mapping acc 0.822  reliance spearman 0.652 (within-rho 0.588) R2 0.396
  lsb    grid      smooth       logp     mlp  mapping acc 0.805  reliance spearman 0.740 (within-rho 0.719) R2 0.540
  lsb    grid      smooth       centred  lr   mapping acc 0.828  reliance spearman 0.634 (within-rho 0.557) R2 0.366
  lsb    grid      smooth       centred  mlp  mapping acc 0.814  reliance spearman 0.709 (within-rho 0.667) R2 0.481
  lsb    grid      smooth       entropy  lr   mapping acc 0.396  reliance spearman 0.520 (within-rho 0.586) R2 0.276
  lsb    grid      smooth       entropy  mlp  mapping acc 0.432  reliance spearman 0.597 (within-rho 0.662) R2 0.360
  lsb    grid      mnist_noisy  logp     lr   mapping acc 0.981  reliance spearman 0.934 (within-rho 0.875) R2 0.882
  lsb    grid      mnist_noisy  logp     mlp  mapping acc 0.974  reliance spearman 0.968 (within-rho 0.927) R2 0.940
  lsb    grid      mnist_noisy  centred  lr   mapping acc 0.986  reliance spearman 0.911 (within-rho 0.868) R2 0.815
  lsb    grid      mnist_noisy  centred  mlp  mapping acc 0.986  reliance spearman 0.956 (within-rho 0.906) R2 0.919
  lsb    grid      mnist_noisy  entropy  lr   mapping acc 0.776  reliance spearman 0.900 (within-rho 0.881) R2 0.798
  lsb    grid      mnist_noisy  entropy  mlp  mapping acc 0.854  reliance spearman 0.950 (within-rho 0.904) R2 0.902
  lsb    grid      rand_lsb     logp     lr   mapping acc 0.909  reliance spearman 0.949 (within-rho 0.892) R2 0.908
  lsb    grid      rand_lsb     logp     mlp  mapping acc 0.930  reliance spearman 0.978 (within-rho 0.937) R2 0.960
  lsb    grid      rand_lsb     centred  lr   mapping acc 0.932  reliance spearman 0.927 (within-rho 0.874) R2 0.851
  lsb    grid      rand_lsb     centred  mlp  mapping acc 0.943  reliance spearman 0.965 (within-rho 0.922) R2 0.939
  lsb    grid      rand_lsb     entropy  lr   mapping acc 0.653  reliance spearman 0.913 (within-rho 0.910) R2 0.806
  lsb    grid      rand_lsb     entropy  mlp  mapping acc 0.708  reliance spearman 0.959 (within-rho 0.922) R2 0.919
  lsb    grid      cued         logp     lr   mapping acc 1.000  reliance spearman 0.962 (within-rho 0.889) R2 0.934
  lsb    grid      cued         logp     mlp  mapping acc 1.000  reliance spearman 0.993 (within-rho 0.964) R2 0.989
  lsb    grid      cued         logp     rf   mapping acc 1.000  reliance spearman 0.993 (within-rho 0.968) R2 0.985
  lsb    grid      cued         logp     mtl  mapping acc 1.000  reliance spearman 0.990 (within-rho 0.959) R2 0.989
  lsb    grid      cued         centred  lr   mapping acc 1.000  reliance spearman 0.946 (within-rho 0.876) R2 0.895
  lsb    grid      cued         centred  mlp  mapping acc 1.000  reliance spearman 0.985 (within-rho 0.943) R2 0.975
  lsb    grid      cued         centred  rf   mapping acc 1.000  reliance spearman 0.984 (within-rho 0.954) R2 0.957
  lsb    grid      cued         centred  mtl  mapping acc 1.000  reliance spearman 0.981 (within-rho 0.940) R2 0.970
  lsb    grid      cued         entropy  lr   mapping acc 0.963  reliance spearman 0.913 (within-rho 0.791) R2 0.800
  lsb    grid      cued         entropy  mlp  mapping acc 0.969  reliance spearman 0.969 (within-rho 0.911) R2 0.943
  lsb    grid      cued         entropy  rf   mapping acc 0.989  reliance spearman 0.978 (within-rho 0.934) R2 0.935
  lsb    grid      cued         entropy  mtl  mapping acc 0.966  reliance spearman 0.965 (within-rho 0.906) R2 0.938
  lsb    grid      cue_only     logp     lr   mapping acc 0.932  reliance spearman 0.779 (within-rho 0.750) R2 0.610
  lsb    grid      cue_only     logp     mlp  mapping acc 0.834  reliance spearman 0.768 (within-rho 0.760) R2 0.575
  lsb    grid      cue_only     centred  lr   mapping acc 0.937  reliance spearman 0.771 (within-rho 0.776) R2 0.601
  lsb    grid      cue_only     centred  mlp  mapping acc 0.873  reliance spearman 0.759 (within-rho 0.756) R2 0.570
  lsb    grid      cue_only     entropy  lr   mapping acc 0.496  reliance spearman 0.548 (within-rho 0.629) R2 0.259
  lsb    grid      cue_only     entropy  mlp  mapping acc 0.547  reliance spearman 0.636 (within-rho 0.727) R2 0.372
  lsb    grid      cue_partial  logp     lr   mapping acc 0.993  reliance spearman 0.951 (within-rho 0.895) R2 0.909
  lsb    grid      cue_partial  logp     mlp  mapping acc 0.998  reliance spearman 0.981 (within-rho 0.939) R2 0.965
  lsb    grid      cue_partial  centred  lr   mapping acc 0.996  reliance spearman 0.933 (within-rho 0.878) R2 0.873
  lsb    grid      cue_partial  centred  mlp  mapping acc 0.999  reliance spearman 0.975 (within-rho 0.928) R2 0.955
  lsb    grid      cue_partial  entropy  lr   mapping acc 0.858  reliance spearman 0.900 (within-rho 0.893) R2 0.801
  lsb    grid      cue_partial  entropy  mlp  mapping acc 0.899  reliance spearman 0.966 (within-rho 0.925) R2 0.935
  lsb    with_1.0  noise        logp     lr   mapping acc 0.799  reliance spearman 0.526 (within-rho 0.439) R2 0.183
  lsb    with_1.0  noise        centred  lr   mapping acc 0.815  reliance spearman 0.507 (within-rho 0.401) R2 0.141
  lsb    with_1.0  noise        entropy  lr   mapping acc 0.411  reliance spearman 0.481 (within-rho 0.495) R2 0.275
  lsb    with_1.0  mnist        logp     lr   mapping acc 0.576  reliance spearman 0.932 (within-rho 0.819) R2 0.876
  lsb    with_1.0  mnist        centred  lr   mapping acc 0.573  reliance spearman 0.925 (within-rho 0.817) R2 0.857
  lsb    with_1.0  mnist        entropy  lr   mapping acc 0.524  reliance spearman 0.910 (within-rho 0.853) R2 0.805
  lsb    with_1.0  smooth       logp     lr   mapping acc 0.824  reliance spearman 0.633 (within-rho 0.541) R2 0.381
  lsb    with_1.0  smooth       centred  lr   mapping acc 0.825  reliance spearman 0.617 (within-rho 0.539) R2 0.357
  lsb    with_1.0  smooth       entropy  lr   mapping acc 0.395  reliance spearman 0.476 (within-rho 0.518) R2 0.252
  lsb    with_1.0  mnist_noisy  logp     lr   mapping acc 0.976  reliance spearman 0.930 (within-rho 0.833) R2 0.860
  lsb    with_1.0  mnist_noisy  centred  lr   mapping acc 0.982  reliance spearman 0.921 (within-rho 0.822) R2 0.844
  lsb    with_1.0  mnist_noisy  entropy  lr   mapping acc 0.764  reliance spearman 0.903 (within-rho 0.838) R2 0.804
  lsb    with_1.0  rand_lsb     logp     lr   mapping acc 0.924  reliance spearman 0.944 (within-rho 0.824) R2 0.897
  lsb    with_1.0  rand_lsb     centred  lr   mapping acc 0.939  reliance spearman 0.929 (within-rho 0.824) R2 0.865
  lsb    with_1.0  rand_lsb     entropy  lr   mapping acc 0.667  reliance spearman 0.911 (within-rho 0.876) R2 0.801
  lsb    with_1.0  cued         logp     lr   mapping acc 0.999  reliance spearman 0.940 (within-rho 0.817) R2 0.889
  lsb    with_1.0  cued         centred  lr   mapping acc 0.997  reliance spearman 0.933 (within-rho 0.826) R2 0.874
  lsb    with_1.0  cued         entropy  lr   mapping acc 0.917  reliance spearman 0.878 (within-rho 0.628) R2 0.792
  lsb    with_1.0  cue_only     logp     lr   mapping acc 0.895  reliance spearman 0.788 (within-rho 0.746) R2 0.628
  lsb    with_1.0  cue_only     centred  lr   mapping acc 0.912  reliance spearman 0.771 (within-rho 0.741) R2 0.607
  lsb    with_1.0  cue_only     entropy  lr   mapping acc 0.515  reliance spearman 0.555 (within-rho 0.582) R2 0.298
  lsb    with_1.0  cue_partial  logp     lr   mapping acc 0.991  reliance spearman 0.940 (within-rho 0.837) R2 0.894
  lsb    with_1.0  cue_partial  centred  lr   mapping acc 0.992  reliance spearman 0.935 (within-rho 0.835) R2 0.879
  lsb    with_1.0  cue_partial  entropy  lr   mapping acc 0.857  reliance spearman 0.898 (within-rho 0.853) R2 0.809
# Detector — types: each probe type alone

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/types.json`; the expensive heads (rf, mtl) only run on groups marked heavy.

## colour — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.603 | 0.175 | 0.183 | -0.072 | 0.177 |
| noise | logp | mlp | 0.434 | 0.118 | 0.132 | -0.021 | 0.178 |
| noise | centred | lr | 0.644 | 0.214 | 0.194 | 0.023 | 0.172 |
| noise | centred | mlp | 0.484 | 0.161 | 0.156 | -0.022 | 0.177 |
| noise | entropy | lr | 0.295 | 0.150 | 0.165 | -0.005 | 0.174 |
| noise | entropy | mlp | 0.334 | 0.326 | 0.243 | 0.067 | 0.165 |
| mnist | logp | lr | 0.671 | 0.856 | 0.695 | 0.752 | 0.083 |
| mnist | logp | mlp | 0.772 | 0.927 | 0.785 | 0.893 | 0.052 |
| mnist | centred | lr | 0.645 | 0.823 | 0.703 | 0.655 | 0.099 |
| mnist | centred | mlp | 0.794 | 0.908 | 0.808 | 0.858 | 0.061 |
| mnist | entropy | lr | 0.484 | 0.820 | 0.766 | 0.714 | 0.090 |
| mnist | entropy | mlp | 0.597 | 0.868 | 0.741 | 0.814 | 0.069 |
| smooth | logp | lr | 0.699 | 0.262 | 0.168 | -0.043 | 0.172 |
| smooth | logp | mlp | 0.560 | 0.208 | 0.245 | 0.025 | 0.174 |
| smooth | centred | lr | 0.739 | 0.269 | 0.211 | 0.068 | 0.166 |
| smooth | centred | mlp | 0.626 | 0.205 | 0.190 | -0.002 | 0.176 |
| smooth | entropy | lr | 0.284 | 0.179 | 0.206 | 0.009 | 0.174 |
| smooth | entropy | mlp | 0.346 | 0.352 | 0.292 | 0.140 | 0.156 |
| mnist_noisy | logp | lr | 0.631 | 0.736 | 0.530 | 0.484 | 0.120 |
| mnist_noisy | logp | mlp | 0.671 | 0.800 | 0.615 | 0.666 | 0.092 |
| mnist_noisy | centred | lr | 0.628 | 0.685 | 0.465 | 0.388 | 0.131 |
| mnist_noisy | centred | mlp | 0.695 | 0.807 | 0.627 | 0.662 | 0.095 |
| mnist_noisy | entropy | lr | 0.401 | 0.577 | 0.534 | 0.414 | 0.129 |
| mnist_noisy | entropy | mlp | 0.474 | 0.746 | 0.637 | 0.624 | 0.099 |
| rand_tint | logp | lr | 0.999 | 0.918 | 0.751 | 0.853 | 0.062 |
| rand_tint | logp | mlp | 0.999 | 0.962 | 0.862 | 0.943 | 0.038 |
| rand_tint | centred | lr | 0.998 | 0.857 | 0.701 | 0.738 | 0.085 |
| rand_tint | centred | mlp | 0.999 | 0.939 | 0.831 | 0.907 | 0.048 |
| rand_tint | entropy | lr | 0.934 | 0.898 | 0.765 | 0.822 | 0.069 |
| rand_tint | entropy | mlp | 0.943 | 0.936 | 0.801 | 0.895 | 0.049 |
| cued | logp | lr | 1.000 | 0.953 | 0.815 | 0.908 | 0.050 |
| cued | logp | mlp | 1.000 | 0.985 | 0.929 | 0.976 | 0.025 |
| cued | logp | rf | 1.000 | 0.987 | 0.946 | 0.970 | 0.029 |
| cued | logp | mtl | 1.000 | 0.988 | 0.930 | 0.980 | 0.022 |
| cued | centred | lr | 1.000 | 0.900 | 0.729 | 0.786 | 0.078 |
| cued | centred | mlp | 1.000 | 0.966 | 0.871 | 0.943 | 0.038 |
| cued | centred | rf | 1.000 | 0.971 | 0.924 | 0.929 | 0.044 |
| cued | centred | mtl | 1.000 | 0.959 | 0.837 | 0.932 | 0.041 |
| cued | entropy | lr | 0.984 | 0.895 | 0.573 | 0.688 | 0.086 |
| cued | entropy | mlp | 0.984 | 0.943 | 0.743 | 0.888 | 0.049 |
| cued | entropy | rf | 0.999 | 0.958 | 0.810 | 0.837 | 0.062 |
| cued | entropy | mtl | 0.984 | 0.940 | 0.724 | 0.877 | 0.051 |
| cue_only | logp | lr | 1.000 | 0.867 | 0.716 | 0.742 | 0.086 |
| cue_only | logp | mlp | 1.000 | 0.908 | 0.774 | 0.839 | 0.063 |
| cue_only | centred | lr | 1.000 | 0.827 | 0.701 | 0.667 | 0.099 |
| cue_only | centred | mlp | 1.000 | 0.909 | 0.776 | 0.854 | 0.062 |
| cue_only | entropy | lr | 0.867 | 0.630 | 0.464 | 0.428 | 0.127 |
| cue_only | entropy | mlp | 0.938 | 0.750 | 0.544 | 0.617 | 0.102 |
| cue_partial | logp | lr | 0.968 | 0.876 | 0.735 | 0.780 | 0.077 |
| cue_partial | logp | mlp | 0.961 | 0.929 | 0.803 | 0.890 | 0.053 |
| cue_partial | centred | lr | 0.971 | 0.839 | 0.715 | 0.686 | 0.096 |
| cue_partial | centred | mlp | 0.971 | 0.917 | 0.772 | 0.874 | 0.058 |
| cue_partial | entropy | lr | 0.739 | 0.849 | 0.809 | 0.752 | 0.085 |
| cue_partial | entropy | mlp | 0.770 | 0.903 | 0.770 | 0.854 | 0.061 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.554 | 0.562 | 0.285 | 0.084 |
| noise | centred | 0.587 | 0.616 | 0.275 | 0.063 |
| noise | entropy | 0.307 | 0.366 | 0.219 | 0.046 |
| mnist | logp | 0.701 | 0.847 | 0.859 | 0.750 |
| mnist | centred | 0.685 | 0.831 | 0.854 | 0.725 |
| mnist | entropy | 0.489 | 0.516 | 0.802 | 0.644 |
| smooth | logp | 0.701 | 0.781 | 0.345 | 0.149 |
| smooth | centred | 0.741 | 0.828 | 0.338 | 0.150 |
| smooth | entropy | 0.324 | 0.403 | 0.277 | 0.091 |
| mnist_noisy | logp | 0.671 | 0.784 | 0.725 | 0.488 |
| mnist_noisy | centred | 0.660 | 0.775 | 0.680 | 0.425 |
| mnist_noisy | entropy | 0.406 | 0.419 | 0.567 | 0.379 |
| rand_tint | logp | 0.999 | 1.000 | 0.892 | 0.809 |
| rand_tint | centred | 0.999 | 1.000 | 0.870 | 0.770 |
| rand_tint | entropy | 0.909 | 0.822 | 0.875 | 0.767 |
| cued | logp | 1.000 | 1.000 | 0.657 | 0.076 |
| cued | centred | 1.000 | 1.000 | 0.869 | 0.752 |
| cued | entropy | 0.948 | 0.812 | 0.829 | 0.667 |
| cue_only | logp | 0.999 | 1.000 | 0.826 | 0.679 |
| cue_only | centred | 0.999 | 1.000 | 0.836 | 0.693 |
| cue_only | entropy | 0.836 | 0.728 | 0.666 | 0.455 |
| cue_partial | logp | 0.968 | 0.997 | 0.871 | 0.768 |
| cue_partial | centred | 0.968 | 1.000 | 0.860 | 0.731 |
| cue_partial | entropy | 0.733 | 0.744 | 0.826 | 0.693 |

## lsb — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.803 | 0.561 | 0.499 | 0.240 | 0.186 |
| noise | logp | mlp | 0.796 | 0.687 | 0.675 | 0.418 | 0.153 |
| noise | centred | lr | 0.822 | 0.568 | 0.498 | 0.245 | 0.187 |
| noise | centred | mlp | 0.806 | 0.644 | 0.603 | 0.368 | 0.163 |
| noise | entropy | lr | 0.393 | 0.494 | 0.542 | 0.274 | 0.185 |
| noise | entropy | mlp | 0.417 | 0.557 | 0.622 | 0.348 | 0.169 |
| mnist | logp | lr | 0.566 | 0.937 | 0.883 | 0.886 | 0.067 |
| mnist | logp | mlp | 0.627 | 0.970 | 0.925 | 0.945 | 0.043 |
| mnist | centred | lr | 0.569 | 0.919 | 0.861 | 0.840 | 0.080 |
| mnist | centred | mlp | 0.648 | 0.958 | 0.907 | 0.923 | 0.052 |
| mnist | entropy | lr | 0.514 | 0.904 | 0.902 | 0.791 | 0.090 |
| mnist | entropy | mlp | 0.563 | 0.956 | 0.913 | 0.912 | 0.054 |
| smooth | logp | lr | 0.822 | 0.652 | 0.588 | 0.396 | 0.161 |
| smooth | logp | mlp | 0.805 | 0.740 | 0.719 | 0.540 | 0.135 |
| smooth | centred | lr | 0.828 | 0.634 | 0.557 | 0.366 | 0.164 |
| smooth | centred | mlp | 0.814 | 0.709 | 0.667 | 0.481 | 0.144 |
| smooth | entropy | lr | 0.396 | 0.520 | 0.586 | 0.276 | 0.186 |
| smooth | entropy | mlp | 0.432 | 0.597 | 0.662 | 0.360 | 0.173 |
| mnist_noisy | logp | lr | 0.981 | 0.934 | 0.875 | 0.882 | 0.068 |
| mnist_noisy | logp | mlp | 0.974 | 0.968 | 0.927 | 0.940 | 0.043 |
| mnist_noisy | centred | lr | 0.986 | 0.911 | 0.868 | 0.815 | 0.086 |
| mnist_noisy | centred | mlp | 0.986 | 0.956 | 0.906 | 0.919 | 0.051 |
| mnist_noisy | entropy | lr | 0.776 | 0.900 | 0.881 | 0.798 | 0.088 |
| mnist_noisy | entropy | mlp | 0.854 | 0.950 | 0.904 | 0.902 | 0.058 |
| rand_lsb | logp | lr | 0.909 | 0.949 | 0.892 | 0.908 | 0.059 |
| rand_lsb | logp | mlp | 0.930 | 0.978 | 0.937 | 0.960 | 0.036 |
| rand_lsb | centred | lr | 0.932 | 0.927 | 0.874 | 0.851 | 0.077 |
| rand_lsb | centred | mlp | 0.943 | 0.965 | 0.922 | 0.939 | 0.045 |
| rand_lsb | entropy | lr | 0.653 | 0.913 | 0.910 | 0.806 | 0.086 |
| rand_lsb | entropy | mlp | 0.708 | 0.959 | 0.922 | 0.919 | 0.051 |
| cued | logp | lr | 1.000 | 0.962 | 0.889 | 0.934 | 0.052 |
| cued | logp | mlp | 1.000 | 0.993 | 0.964 | 0.989 | 0.018 |
| cued | logp | rf | 1.000 | 0.993 | 0.968 | 0.985 | 0.024 |
| cued | logp | mtl | 1.000 | 0.990 | 0.959 | 0.989 | 0.019 |
| cued | centred | lr | 1.000 | 0.946 | 0.876 | 0.895 | 0.065 |
| cued | centred | mlp | 1.000 | 0.985 | 0.943 | 0.975 | 0.029 |
| cued | centred | rf | 1.000 | 0.984 | 0.954 | 0.957 | 0.039 |
| cued | centred | mtl | 1.000 | 0.981 | 0.940 | 0.970 | 0.032 |
| cued | entropy | lr | 0.963 | 0.913 | 0.791 | 0.800 | 0.089 |
| cued | entropy | mlp | 0.969 | 0.969 | 0.911 | 0.943 | 0.042 |
| cued | entropy | rf | 0.989 | 0.978 | 0.934 | 0.935 | 0.048 |
| cued | entropy | mtl | 0.966 | 0.965 | 0.906 | 0.938 | 0.045 |
| cue_only | logp | lr | 0.932 | 0.779 | 0.750 | 0.610 | 0.120 |
| cue_only | logp | mlp | 0.834 | 0.768 | 0.760 | 0.575 | 0.125 |
| cue_only | centred | lr | 0.937 | 0.771 | 0.776 | 0.601 | 0.123 |
| cue_only | centred | mlp | 0.873 | 0.759 | 0.756 | 0.570 | 0.130 |
| cue_only | entropy | lr | 0.496 | 0.548 | 0.629 | 0.259 | 0.191 |
| cue_only | entropy | mlp | 0.547 | 0.636 | 0.727 | 0.372 | 0.163 |
| cue_partial | logp | lr | 0.993 | 0.951 | 0.895 | 0.909 | 0.060 |
| cue_partial | logp | mlp | 0.998 | 0.981 | 0.939 | 0.965 | 0.034 |
| cue_partial | centred | lr | 0.996 | 0.933 | 0.878 | 0.873 | 0.072 |
| cue_partial | centred | mlp | 0.999 | 0.975 | 0.928 | 0.955 | 0.038 |
| cue_partial | entropy | lr | 0.858 | 0.900 | 0.893 | 0.801 | 0.090 |
| cue_partial | entropy | mlp | 0.899 | 0.966 | 0.925 | 0.935 | 0.046 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.799 | 0.822 | 0.526 | 0.183 |
| noise | centred | 0.815 | 0.822 | 0.507 | 0.141 |
| noise | entropy | 0.411 | 0.516 | 0.481 | 0.275 |
| mnist | logp | 0.576 | 0.725 | 0.932 | 0.876 |
| mnist | centred | 0.573 | 0.703 | 0.925 | 0.857 |
| mnist | entropy | 0.524 | 0.653 | 0.910 | 0.805 |
| smooth | logp | 0.824 | 0.828 | 0.633 | 0.381 |
| smooth | centred | 0.825 | 0.831 | 0.617 | 0.357 |
| smooth | entropy | 0.395 | 0.459 | 0.476 | 0.252 |
| mnist_noisy | logp | 0.976 | 0.988 | 0.930 | 0.860 |
| mnist_noisy | centred | 0.982 | 1.000 | 0.921 | 0.844 |
| mnist_noisy | entropy | 0.764 | 0.722 | 0.903 | 0.804 |
| rand_lsb | logp | 0.924 | 0.981 | 0.944 | 0.897 |
| rand_lsb | centred | 0.939 | 0.997 | 0.929 | 0.865 |
| rand_lsb | entropy | 0.667 | 0.744 | 0.911 | 0.801 |
| cued | logp | 0.999 | 1.000 | 0.940 | 0.889 |
| cued | centred | 0.997 | 0.997 | 0.933 | 0.874 |
| cued | entropy | 0.917 | 0.787 | 0.878 | 0.792 |
| cue_only | logp | 0.895 | 0.909 | 0.788 | 0.628 |
| cue_only | centred | 0.912 | 0.925 | 0.771 | 0.607 |
| cue_only | entropy | 0.515 | 0.522 | 0.555 | 0.298 |
| cue_partial | logp | 0.991 | 1.000 | 0.940 | 0.894 |
| cue_partial | centred | 0.992 | 1.000 | 0.935 | 0.879 |
| cue_partial | entropy | 0.857 | 0.841 | 0.898 | 0.809 |


written to results/detector/types
```

</details>

## 2026-10-29 03:36 — Detector, tiers probe groups (k=64 per type) (job 45095)

- node: gnode071; GPUs: 0; CPUs: 38
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 6fca0a1
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/detect.py --runs artifacts/zoo --groups tiers --out results/detector/tiers --k 64 --no-probe --jobs 38`
- finished: 2026-10-29 17:33, 837 min, exit status 0

<details><summary>full output</summary>

```
== Thu Oct 29 03:36:21 AM IST 2026 on gnode071
colour: 2400 models, 2400 cached descriptors, 0 to probe
colour: holding out 480 models from locked test seeds [16, 17, 18, 19]; 1920 development models
  colour grid      tier0        logp     lr   mapping acc 0.729  reliance spearman 0.865 (within-rho 0.721) R2 0.762
  colour grid      tier0        logp     mlp  mapping acc 0.777  reliance spearman 0.891 (within-rho 0.777) R2 0.839
  colour grid      tier0        logp     rf   mapping acc 0.719  reliance spearman 0.902 (within-rho 0.837) R2 0.841
  colour grid      tier0        logp     mtl  mapping acc 0.787  reliance spearman 0.905 (within-rho 0.743) R2 0.864
  colour grid      tier0        centred  lr   mapping acc 0.697  reliance spearman 0.839 (within-rho 0.719) R2 0.692
  colour grid      tier0        centred  mlp  mapping acc 0.814  reliance spearman 0.866 (within-rho 0.742) R2 0.791
  colour grid      tier0        centred  rf   mapping acc 0.734  reliance spearman 0.911 (within-rho 0.848) R2 0.842
  colour grid      tier0        centred  mtl  mapping acc 0.796  reliance spearman 0.895 (within-rho 0.733) R2 0.839
  colour grid      tier0        entropy  lr   mapping acc 0.518  reliance spearman 0.820 (within-rho 0.779) R2 0.722
  colour grid      tier0        entropy  mlp  mapping acc 0.574  reliance spearman 0.853 (within-rho 0.733) R2 0.796
  colour grid      tier0        entropy  rf   mapping acc 0.658  reliance spearman 0.883 (within-rho 0.821) R2 0.815
  colour grid      tier0        entropy  mtl  mapping acc 0.587  reliance spearman 0.843 (within-rho 0.689) R2 0.788
  colour grid      tier1        logp     lr   mapping acc 0.999  reliance spearman 0.918 (within-rho 0.751) R2 0.853
  colour grid      tier1        logp     mlp  mapping acc 0.999  reliance spearman 0.962 (within-rho 0.862) R2 0.943
  colour grid      tier1        centred  lr   mapping acc 0.998  reliance spearman 0.857 (within-rho 0.701) R2 0.738
  colour grid      tier1        centred  mlp  mapping acc 0.999  reliance spearman 0.939 (within-rho 0.831) R2 0.907
  colour grid      tier1        entropy  lr   mapping acc 0.934  reliance spearman 0.898 (within-rho 0.765) R2 0.822
  colour grid      tier1        entropy  mlp  mapping acc 0.943  reliance spearman 0.936 (within-rho 0.801) R2 0.895
  colour grid      tier2        logp     lr   mapping acc 1.000  reliance spearman 0.958 (within-rho 0.823) R2 0.924
  colour grid      tier2        logp     mlp  mapping acc 1.000  reliance spearman 0.987 (within-rho 0.938) R2 0.978
  colour grid      tier2        centred  lr   mapping acc 1.000  reliance spearman 0.902 (within-rho 0.746) R2 0.808
  colour grid      tier2        centred  mlp  mapping acc 1.000  reliance spearman 0.961 (within-rho 0.853) R2 0.935
  colour grid      tier2        entropy  lr   mapping acc 0.995  reliance spearman 0.948 (within-rho 0.813) R2 0.888
  colour grid      tier2        entropy  mlp  mapping acc 0.991  reliance spearman 0.967 (within-rho 0.868) R2 0.944
  colour with_1.0  tier0        logp     lr   mapping acc 0.749  reliance spearman 0.860 (within-rho 0.632) R2 0.757
  colour with_1.0  tier0        centred  lr   mapping acc 0.728  reliance spearman 0.855 (within-rho 0.650) R2 0.739
  colour with_1.0  tier0        entropy  lr   mapping acc 0.533  reliance spearman 0.803 (within-rho 0.687) R2 0.662
  colour with_1.0  tier1        logp     lr   mapping acc 0.999  reliance spearman 0.892 (within-rho 0.678) R2 0.809
  colour with_1.0  tier1        centred  lr   mapping acc 0.999  reliance spearman 0.870 (within-rho 0.652) R2 0.770
  colour with_1.0  tier1        entropy  lr   mapping acc 0.909  reliance spearman 0.875 (within-rho 0.560) R2 0.767
  colour with_1.0  tier2        logp     lr   mapping acc 0.997  reliance spearman 0.903 (within-rho 0.682) R2 0.827
  colour with_1.0  tier2        centred  lr   mapping acc 1.000  reliance spearman 0.885 (within-rho 0.672) R2 0.799
  colour with_1.0  tier2        entropy  lr   mapping acc 0.976  reliance spearman 0.916 (within-rho 0.602) R2 0.847
lsb: 2400 models, 2400 cached descriptors, 0 to probe
lsb: holding out 480 models from locked test seeds [16, 17, 18, 19]; 1920 development models
  lsb    grid      tier0        logp     lr   mapping acc 0.982  reliance spearman 0.949 (within-rho 0.887) R2 0.913
  lsb    grid      tier0        logp     mlp  mapping acc 0.979  reliance spearman 0.974 (within-rho 0.938) R2 0.950
  lsb    grid      tier0        logp     rf   mapping acc 0.969  reliance spearman 0.974 (within-rho 0.951) R2 0.937
  lsb    grid      tier0        logp     mtl  mapping acc 0.979  reliance spearman 0.972 (within-rho 0.924) R2 0.947
  lsb    grid      tier0        centred  lr   mapping acc 0.988  reliance spearman 0.926 (within-rho 0.868) R2 0.855
  lsb    grid      tier0        centred  mlp  mapping acc 0.982  reliance spearman 0.964 (within-rho 0.925) R2 0.932
  lsb    grid      tier0        centred  rf   mapping acc 0.974  reliance spearman 0.971 (within-rho 0.946) R2 0.929
  lsb    grid      tier0        centred  mtl  mapping acc 0.973  reliance spearman 0.960 (within-rho 0.913) R2 0.927
  lsb    grid      tier0        entropy  lr   mapping acc 0.819  reliance spearman 0.934 (within-rho 0.903) R2 0.862
  lsb    grid      tier0        entropy  mlp  mapping acc 0.835  reliance spearman 0.960 (within-rho 0.915) R2 0.925
  lsb    grid      tier0        entropy  rf   mapping acc 0.880  reliance spearman 0.961 (within-rho 0.938) R2 0.911
  lsb    grid      tier0        entropy  mtl  mapping acc 0.834  reliance spearman 0.961 (within-rho 0.916) R2 0.929
  lsb    grid      tier1        logp     lr   mapping acc 0.909  reliance spearman 0.949 (within-rho 0.892) R2 0.908
  lsb    grid      tier1        logp     mlp  mapping acc 0.930  reliance spearman 0.978 (within-rho 0.937) R2 0.960
  lsb    grid      tier1        centred  lr   mapping acc 0.932  reliance spearman 0.927 (within-rho 0.874) R2 0.851
  lsb    grid      tier1        centred  mlp  mapping acc 0.943  reliance spearman 0.965 (within-rho 0.922) R2 0.939
  lsb    grid      tier1        entropy  lr   mapping acc 0.653  reliance spearman 0.913 (within-rho 0.910) R2 0.806
  lsb    grid      tier1        entropy  mlp  mapping acc 0.708  reliance spearman 0.959 (within-rho 0.922) R2 0.919
  lsb    grid      tier2        logp     lr   mapping acc 1.000  reliance spearman 0.965 (within-rho 0.902) R2 0.943
  lsb    grid      tier2        logp     mlp  mapping acc 1.000  reliance spearman 0.990 (within-rho 0.959) R2 0.985
  lsb    grid      tier2        centred  lr   mapping acc 1.000  reliance spearman 0.949 (within-rho 0.878) R2 0.913
  lsb    grid      tier2        centred  mlp  mapping acc 1.000  reliance spearman 0.982 (within-rho 0.945) R2 0.969
  lsb    grid      tier2        entropy  lr   mapping acc 0.980  reliance spearman 0.956 (within-rho 0.904) R2 0.913
  lsb    grid      tier2        entropy  mlp  mapping acc 0.988  reliance spearman 0.983 (within-rho 0.949) R2 0.971
  lsb    with_1.0  tier0        logp     lr   mapping acc 0.969  reliance spearman 0.947 (within-rho 0.844) R2 0.908
  lsb    with_1.0  tier0        centred  lr   mapping acc 0.984  reliance spearman 0.934 (within-rho 0.841) R2 0.873
  lsb    with_1.0  tier0        entropy  lr   mapping acc 0.813  reliance spearman 0.936 (within-rho 0.867) R2 0.863
  lsb    with_1.0  tier1        logp     lr   mapping acc 0.924  reliance spearman 0.944 (within-rho 0.824) R2 0.897
  lsb    with_1.0  tier1        centred  lr   mapping acc 0.939  reliance spearman 0.929 (within-rho 0.824) R2 0.865
  lsb    with_1.0  tier1        entropy  lr   mapping acc 0.667  reliance spearman 0.911 (within-rho 0.876) R2 0.801
  lsb    with_1.0  tier2        logp     lr   mapping acc 0.997  reliance spearman 0.945 (within-rho 0.832) R2 0.908
  lsb    with_1.0  tier2        centred  lr   mapping acc 0.999  reliance spearman 0.941 (within-rho 0.840) R2 0.896
  lsb    with_1.0  tier2        entropy  lr   mapping acc 0.971  reliance spearman 0.950 (within-rho 0.870) R2 0.911
# Detector — tiers: each tier alone: 0 no knowledge, 1 knows the cue type, 2 knows the cues

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/tiers.json`; the expensive heads (rf, mtl) only run on groups marked heavy. Headline (⭐): tier0, logp, LR.

## colour — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.729 | 0.865 | 0.721 | 0.762 | 0.081 |
| tier0 | logp | mlp | 0.777 | 0.891 | 0.777 | 0.839 | 0.063 |
| tier0 | logp | rf | 0.719 | 0.902 | 0.837 | 0.841 | 0.066 |
| tier0 | logp | mtl | 0.787 | 0.905 | 0.743 | 0.864 | 0.058 |
| tier0 | centred | lr | 0.697 | 0.839 | 0.719 | 0.692 | 0.095 |
| tier0 | centred | mlp | 0.814 | 0.866 | 0.742 | 0.791 | 0.072 |
| tier0 | centred | rf | 0.734 | 0.911 | 0.848 | 0.842 | 0.067 |
| tier0 | centred | mtl | 0.796 | 0.895 | 0.733 | 0.839 | 0.063 |
| tier0 | entropy | lr | 0.518 | 0.820 | 0.779 | 0.722 | 0.088 |
| tier0 | entropy | mlp | 0.574 | 0.853 | 0.733 | 0.796 | 0.073 |
| tier0 | entropy | rf | 0.658 | 0.883 | 0.821 | 0.815 | 0.071 |
| tier0 | entropy | mtl | 0.587 | 0.843 | 0.689 | 0.788 | 0.074 |
| tier1 | logp | lr | 0.999 | 0.918 | 0.751 | 0.853 | 0.062 |
| tier1 | logp | mlp | 0.999 | 0.962 | 0.862 | 0.943 | 0.038 |
| tier1 | centred | lr | 0.998 | 0.857 | 0.701 | 0.738 | 0.085 |
| tier1 | centred | mlp | 0.999 | 0.939 | 0.831 | 0.907 | 0.048 |
| tier1 | entropy | lr | 0.934 | 0.898 | 0.765 | 0.822 | 0.069 |
| tier1 | entropy | mlp | 0.943 | 0.936 | 0.801 | 0.895 | 0.049 |
| tier2 | logp | lr | 1.000 | 0.958 | 0.823 | 0.924 | 0.044 |
| tier2 | logp | mlp | 1.000 | 0.987 | 0.938 | 0.978 | 0.022 |
| tier2 | centred | lr | 1.000 | 0.902 | 0.746 | 0.808 | 0.072 |
| tier2 | centred | mlp | 1.000 | 0.961 | 0.853 | 0.935 | 0.041 |
| tier2 | entropy | lr | 0.995 | 0.948 | 0.813 | 0.888 | 0.053 |
| tier2 | entropy | mlp | 0.991 | 0.967 | 0.868 | 0.944 | 0.035 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.775 | 0.923 |
| lr | 0.428 | 0.736 |
| mlp | 0.863 | 0.908 |
| resnet_linear | 0.944 | 0.888 |
| svm | 0.637 | 0.797 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.672 | 0.530 |
| 0.98 | 0.722 | 0.667 |
| 0.99 | 0.725 | 0.756 |
| 0.995 | 0.787 | 0.845 |
| 0.998 | 0.741 | 0.807 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.749 | 0.887 | 0.860 | 0.757 |
| tier0 | centred | 0.728 | 0.903 | 0.855 | 0.739 |
| tier0 | entropy | 0.533 | 0.644 | 0.803 | 0.662 |
| tier1 | logp | 0.999 | 1.000 | 0.892 | 0.809 |
| tier1 | centred | 0.999 | 1.000 | 0.870 | 0.770 |
| tier1 | entropy | 0.909 | 0.822 | 0.875 | 0.767 |
| tier2 | logp | 0.997 | 0.997 | 0.903 | 0.827 |
| tier2 | centred | 1.000 | 1.000 | 0.885 | 0.799 |
| tier2 | entropy | 0.976 | 0.884 | 0.916 | 0.847 |

## lsb — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.982 | 0.949 | 0.887 | 0.913 | 0.058 |
| tier0 | logp | mlp | 0.979 | 0.974 | 0.938 | 0.950 | 0.041 |
| tier0 | logp | rf | 0.969 | 0.974 | 0.951 | 0.937 | 0.045 |
| tier0 | logp | mtl | 0.979 | 0.972 | 0.924 | 0.947 | 0.042 |
| tier0 | centred | lr | 0.988 | 0.926 | 0.868 | 0.855 | 0.075 |
| tier0 | centred | mlp | 0.982 | 0.964 | 0.925 | 0.932 | 0.049 |
| tier0 | centred | rf | 0.974 | 0.971 | 0.946 | 0.929 | 0.048 |
| tier0 | centred | mtl | 0.973 | 0.960 | 0.913 | 0.927 | 0.049 |
| tier0 | entropy | lr | 0.819 | 0.934 | 0.903 | 0.862 | 0.072 |
| tier0 | entropy | mlp | 0.835 | 0.960 | 0.915 | 0.925 | 0.051 |
| tier0 | entropy | rf | 0.880 | 0.961 | 0.938 | 0.911 | 0.056 |
| tier0 | entropy | mtl | 0.834 | 0.961 | 0.916 | 0.929 | 0.050 |
| tier1 | logp | lr | 0.909 | 0.949 | 0.892 | 0.908 | 0.059 |
| tier1 | logp | mlp | 0.930 | 0.978 | 0.937 | 0.960 | 0.036 |
| tier1 | centred | lr | 0.932 | 0.927 | 0.874 | 0.851 | 0.077 |
| tier1 | centred | mlp | 0.943 | 0.965 | 0.922 | 0.939 | 0.045 |
| tier1 | entropy | lr | 0.653 | 0.913 | 0.910 | 0.806 | 0.086 |
| tier1 | entropy | mlp | 0.708 | 0.959 | 0.922 | 0.919 | 0.051 |
| tier2 | logp | lr | 1.000 | 0.965 | 0.902 | 0.943 | 0.048 |
| tier2 | logp | mlp | 1.000 | 0.990 | 0.959 | 0.985 | 0.022 |
| tier2 | centred | lr | 1.000 | 0.949 | 0.878 | 0.913 | 0.060 |
| tier2 | centred | mlp | 1.000 | 0.982 | 0.945 | 0.969 | 0.034 |
| tier2 | entropy | lr | 0.980 | 0.956 | 0.904 | 0.913 | 0.057 |
| tier2 | entropy | mlp | 0.988 | 0.983 | 0.949 | 0.971 | 0.029 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.925 | 0.881 |
| lr | 1.000 | 0.853 |
| mlp | 0.997 | 0.938 |
| resnet_linear | 1.000 | 0.109 |
| svm | 0.988 | 0.876 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.975 | 0.868 |
| 0.98 | 0.975 | 0.937 |
| 0.99 | 0.984 | 0.948 |
| 0.995 | 0.994 | 0.904 |
| 0.998 | 0.981 | 0.777 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.969 | 0.978 | 0.947 | 0.908 |
| tier0 | centred | 0.984 | 0.991 | 0.934 | 0.873 |
| tier0 | entropy | 0.813 | 0.756 | 0.936 | 0.863 |
| tier1 | logp | 0.924 | 0.981 | 0.944 | 0.897 |
| tier1 | centred | 0.939 | 0.997 | 0.929 | 0.865 |
| tier1 | entropy | 0.667 | 0.744 | 0.911 | 0.801 |
| tier2 | logp | 0.997 | 1.000 | 0.945 | 0.908 |
| tier2 | centred | 0.999 | 1.000 | 0.941 | 0.896 |
| tier2 | entropy | 0.971 | 0.922 | 0.950 | 0.911 |

![reliance scatter](reliance_scatter.png)


written to results/detector/tiers
```

</details>

## 2026-10-29 17:33 — Detector, cumulative probe groups (k=64 per type) (job 45096)

- node: gnode071; GPUs: 0; CPUs: 38
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 5b4bc6d
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/detect.py --runs artifacts/zoo --groups cumulative --out results/detector/cumulative --k 64 --no-probe --jobs 38`
- finished: 2026-10-30 07:50, 857 min, exit status 0

<details><summary>full output</summary>

```
== Thu Oct 29 05:33:44 PM IST 2026 on gnode071
colour: 2400 models, 2400 cached descriptors, 0 to probe
colour: holding out 480 models from locked test seeds [16, 17, 18, 19]; 1920 development models
  colour grid      tier0        logp     lr   mapping acc 0.729  reliance spearman 0.865 (within-rho 0.721) R2 0.762
  colour grid      tier0        logp     mlp  mapping acc 0.777  reliance spearman 0.891 (within-rho 0.777) R2 0.839
  colour grid      tier0        centred  lr   mapping acc 0.697  reliance spearman 0.839 (within-rho 0.719) R2 0.692
  colour grid      tier0        centred  mlp  mapping acc 0.814  reliance spearman 0.866 (within-rho 0.742) R2 0.791
  colour grid      tier0        entropy  lr   mapping acc 0.518  reliance spearman 0.820 (within-rho 0.779) R2 0.722
  colour grid      tier0        entropy  mlp  mapping acc 0.574  reliance spearman 0.853 (within-rho 0.733) R2 0.796
  colour grid      tier0-1      logp     lr   mapping acc 0.999  reliance spearman 0.924 (within-rho 0.764) R2 0.872
  colour grid      tier0-1      logp     mlp  mapping acc 0.999  reliance spearman 0.958 (within-rho 0.868) R2 0.936
  colour grid      tier0-1      centred  lr   mapping acc 0.998  reliance spearman 0.868 (within-rho 0.717) R2 0.765
  colour grid      tier0-1      centred  mlp  mapping acc 1.000  reliance spearman 0.916 (within-rho 0.787) R2 0.868
  colour grid      tier0-1      entropy  lr   mapping acc 0.927  reliance spearman 0.912 (within-rho 0.777) R2 0.848
  colour grid      tier0-1      entropy  mlp  mapping acc 0.937  reliance spearman 0.934 (within-rho 0.804) R2 0.893
  colour grid      tier0-2      logp     lr   mapping acc 1.000  reliance spearman 0.956 (within-rho 0.820) R2 0.931
  colour grid      tier0-2      logp     mlp  mapping acc 1.000  reliance spearman 0.933 (within-rho 0.790) R2 0.891
  colour grid      tier0-2      centred  lr   mapping acc 1.000  reliance spearman 0.903 (within-rho 0.744) R2 0.832
  colour grid      tier0-2      centred  mlp  mapping acc 1.000  reliance spearman 0.940 (within-rho 0.789) R2 0.897
  colour grid      tier0-2      entropy  lr   mapping acc 0.994  reliance spearman 0.955 (within-rho 0.830) R2 0.906
  colour grid      tier0-2      entropy  mlp  mapping acc 0.995  reliance spearman 0.968 (within-rho 0.874) R2 0.942
  colour with_1.0  tier0        logp     lr   mapping acc 0.749  reliance spearman 0.860 (within-rho 0.632) R2 0.757
  colour with_1.0  tier0        centred  lr   mapping acc 0.728  reliance spearman 0.855 (within-rho 0.650) R2 0.739
  colour with_1.0  tier0        entropy  lr   mapping acc 0.533  reliance spearman 0.803 (within-rho 0.687) R2 0.662
  colour with_1.0  tier0-1      logp     lr   mapping acc 1.000  reliance spearman 0.890 (within-rho 0.666) R2 0.815
  colour with_1.0  tier0-1      centred  lr   mapping acc 0.999  reliance spearman 0.875 (within-rho 0.655) R2 0.778
  colour with_1.0  tier0-1      entropy  lr   mapping acc 0.912  reliance spearman 0.897 (within-rho 0.628) R2 0.800
  colour with_1.0  tier0-2      logp     lr   mapping acc 0.999  reliance spearman 0.902 (within-rho 0.686) R2 0.840
  colour with_1.0  tier0-2      centred  lr   mapping acc 1.000  reliance spearman 0.892 (within-rho 0.682) R2 0.817
  colour with_1.0  tier0-2      entropy  lr   mapping acc 0.982  reliance spearman 0.931 (within-rho 0.644) R2 0.874
lsb: 2400 models, 2400 cached descriptors, 0 to probe
lsb: holding out 480 models from locked test seeds [16, 17, 18, 19]; 1920 development models
  lsb    grid      tier0        logp     lr   mapping acc 0.982  reliance spearman 0.949 (within-rho 0.887) R2 0.913
  lsb    grid      tier0        logp     mlp  mapping acc 0.979  reliance spearman 0.974 (within-rho 0.938) R2 0.950
  lsb    grid      tier0        centred  lr   mapping acc 0.988  reliance spearman 0.926 (within-rho 0.868) R2 0.855
  lsb    grid      tier0        centred  mlp  mapping acc 0.982  reliance spearman 0.964 (within-rho 0.925) R2 0.932
  lsb    grid      tier0        entropy  lr   mapping acc 0.819  reliance spearman 0.934 (within-rho 0.903) R2 0.862
  lsb    grid      tier0        entropy  mlp  mapping acc 0.835  reliance spearman 0.960 (within-rho 0.915) R2 0.925
  lsb    grid      tier0-1      logp     lr   mapping acc 0.988  reliance spearman 0.958 (within-rho 0.894) R2 0.929
  lsb    grid      tier0-1      logp     mlp  mapping acc 0.985  reliance spearman 0.981 (within-rho 0.944) R2 0.961
  lsb    grid      tier0-1      centred  lr   mapping acc 0.993  reliance spearman 0.935 (within-rho 0.877) R2 0.874
  lsb    grid      tier0-1      centred  mlp  mapping acc 0.989  reliance spearman 0.967 (within-rho 0.932) R2 0.942
  lsb    grid      tier0-1      entropy  lr   mapping acc 0.851  reliance spearman 0.942 (within-rho 0.919) R2 0.874
  lsb    grid      tier0-1      entropy  mlp  mapping acc 0.866  reliance spearman 0.964 (within-rho 0.926) R2 0.931
  lsb    grid      tier0-2      logp     lr   mapping acc 0.999  reliance spearman 0.967 (within-rho 0.903) R2 0.948
  lsb    grid      tier0-2      logp     mlp  mapping acc 0.998  reliance spearman 0.990 (within-rho 0.960) R2 0.984
  lsb    grid      tier0-2      centred  lr   mapping acc 1.000  reliance spearman 0.952 (within-rho 0.885) R2 0.919
  lsb    grid      tier0-2      centred  mlp  mapping acc 0.999  reliance spearman 0.981 (within-rho 0.941) R2 0.965
  lsb    grid      tier0-2      entropy  lr   mapping acc 0.992  reliance spearman 0.967 (within-rho 0.922) R2 0.934
  lsb    grid      tier0-2      entropy  mlp  mapping acc 0.992  reliance spearman 0.983 (within-rho 0.953) R2 0.968
  lsb    with_1.0  tier0        logp     lr   mapping acc 0.969  reliance spearman 0.947 (within-rho 0.844) R2 0.908
  lsb    with_1.0  tier0        centred  lr   mapping acc 0.984  reliance spearman 0.934 (within-rho 0.841) R2 0.873
  lsb    with_1.0  tier0        entropy  lr   mapping acc 0.813  reliance spearman 0.936 (within-rho 0.867) R2 0.863
  lsb    with_1.0  tier0-1      logp     lr   mapping acc 0.977  reliance spearman 0.951 (within-rho 0.844) R2 0.919
  lsb    with_1.0  tier0-1      centred  lr   mapping acc 0.989  reliance spearman 0.941 (within-rho 0.841) R2 0.891
  lsb    with_1.0  tier0-1      entropy  lr   mapping acc 0.846  reliance spearman 0.943 (within-rho 0.877) R2 0.879
  lsb    with_1.0  tier0-2      logp     lr   mapping acc 0.997  reliance spearman 0.953 (within-rho 0.849) R2 0.924
  lsb    with_1.0  tier0-2      centred  lr   mapping acc 0.998  reliance spearman 0.945 (within-rho 0.845) R2 0.900
  lsb    with_1.0  tier0-2      entropy  lr   mapping acc 0.980  reliance spearman 0.961 (within-rho 0.888) R2 0.926
# Detector — cumulative: cumulative tiers: 0, 0+1, 0+1+2

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/cumulative.json`; the expensive heads (rf, mtl) only run on groups marked heavy. Headline (⭐): tier0, logp, LR.

## colour — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.729 | 0.865 | 0.721 | 0.762 | 0.081 |
| tier0 | logp | mlp | 0.777 | 0.891 | 0.777 | 0.839 | 0.063 |
| tier0 | centred | lr | 0.697 | 0.839 | 0.719 | 0.692 | 0.095 |
| tier0 | centred | mlp | 0.814 | 0.866 | 0.742 | 0.791 | 0.072 |
| tier0 | entropy | lr | 0.518 | 0.820 | 0.779 | 0.722 | 0.088 |
| tier0 | entropy | mlp | 0.574 | 0.853 | 0.733 | 0.796 | 0.073 |
| tier0-1 | logp | lr | 0.999 | 0.924 | 0.764 | 0.872 | 0.057 |
| tier0-1 | logp | mlp | 0.999 | 0.958 | 0.868 | 0.936 | 0.040 |
| tier0-1 | centred | lr | 0.998 | 0.868 | 0.717 | 0.765 | 0.079 |
| tier0-1 | centred | mlp | 1.000 | 0.916 | 0.787 | 0.868 | 0.057 |
| tier0-1 | entropy | lr | 0.927 | 0.912 | 0.777 | 0.848 | 0.063 |
| tier0-1 | entropy | mlp | 0.937 | 0.934 | 0.804 | 0.893 | 0.051 |
| tier0-2 | logp | lr | 1.000 | 0.956 | 0.820 | 0.931 | 0.041 |
| tier0-2 | logp | mlp | 1.000 | 0.933 | 0.790 | 0.891 | 0.042 |
| tier0-2 | centred | lr | 1.000 | 0.903 | 0.744 | 0.832 | 0.066 |
| tier0-2 | centred | mlp | 1.000 | 0.940 | 0.789 | 0.897 | 0.050 |
| tier0-2 | entropy | lr | 0.994 | 0.955 | 0.830 | 0.906 | 0.048 |
| tier0-2 | entropy | mlp | 0.995 | 0.968 | 0.874 | 0.942 | 0.037 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.775 | 0.923 |
| lr | 0.428 | 0.736 |
| mlp | 0.863 | 0.908 |
| resnet_linear | 0.944 | 0.888 |
| svm | 0.637 | 0.797 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.672 | 0.530 |
| 0.98 | 0.722 | 0.667 |
| 0.99 | 0.725 | 0.756 |
| 0.995 | 0.787 | 0.845 |
| 0.998 | 0.741 | 0.807 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.749 | 0.887 | 0.860 | 0.757 |
| tier0 | centred | 0.728 | 0.903 | 0.855 | 0.739 |
| tier0 | entropy | 0.533 | 0.644 | 0.803 | 0.662 |
| tier0-1 | logp | 1.000 | 1.000 | 0.890 | 0.815 |
| tier0-1 | centred | 0.999 | 1.000 | 0.875 | 0.778 |
| tier0-1 | entropy | 0.912 | 0.841 | 0.897 | 0.800 |
| tier0-2 | logp | 0.999 | 1.000 | 0.902 | 0.840 |
| tier0-2 | centred | 1.000 | 1.000 | 0.892 | 0.817 |
| tier0-2 | entropy | 0.982 | 0.912 | 0.931 | 0.874 |

## lsb — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.982 | 0.949 | 0.887 | 0.913 | 0.058 |
| tier0 | logp | mlp | 0.979 | 0.974 | 0.938 | 0.950 | 0.041 |
| tier0 | centred | lr | 0.988 | 0.926 | 0.868 | 0.855 | 0.075 |
| tier0 | centred | mlp | 0.982 | 0.964 | 0.925 | 0.932 | 0.049 |
| tier0 | entropy | lr | 0.819 | 0.934 | 0.903 | 0.862 | 0.072 |
| tier0 | entropy | mlp | 0.835 | 0.960 | 0.915 | 0.925 | 0.051 |
| tier0-1 | logp | lr | 0.988 | 0.958 | 0.894 | 0.929 | 0.052 |
| tier0-1 | logp | mlp | 0.985 | 0.981 | 0.944 | 0.961 | 0.036 |
| tier0-1 | centred | lr | 0.993 | 0.935 | 0.877 | 0.874 | 0.071 |
| tier0-1 | centred | mlp | 0.989 | 0.967 | 0.932 | 0.942 | 0.044 |
| tier0-1 | entropy | lr | 0.851 | 0.942 | 0.919 | 0.874 | 0.069 |
| tier0-1 | entropy | mlp | 0.866 | 0.964 | 0.926 | 0.931 | 0.048 |
| tier0-2 | logp | lr | 0.999 | 0.967 | 0.903 | 0.948 | 0.044 |
| tier0-2 | logp | mlp | 0.998 | 0.990 | 0.960 | 0.984 | 0.023 |
| tier0-2 | centred | lr | 1.000 | 0.952 | 0.885 | 0.919 | 0.056 |
| tier0-2 | centred | mlp | 0.999 | 0.981 | 0.941 | 0.965 | 0.035 |
| tier0-2 | entropy | lr | 0.992 | 0.967 | 0.922 | 0.934 | 0.048 |
| tier0-2 | entropy | mlp | 0.992 | 0.983 | 0.953 | 0.968 | 0.031 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.925 | 0.881 |
| lr | 1.000 | 0.853 |
| mlp | 0.997 | 0.938 |
| resnet_linear | 1.000 | 0.109 |
| svm | 0.988 | 0.876 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.975 | 0.868 |
| 0.98 | 0.975 | 0.937 |
| 0.99 | 0.984 | 0.948 |
| 0.995 | 0.994 | 0.904 |
| 0.998 | 0.981 | 0.777 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.969 | 0.978 | 0.947 | 0.908 |
| tier0 | centred | 0.984 | 0.991 | 0.934 | 0.873 |
| tier0 | entropy | 0.813 | 0.756 | 0.936 | 0.863 |
| tier0-1 | logp | 0.977 | 0.991 | 0.951 | 0.919 |
| tier0-1 | centred | 0.989 | 0.994 | 0.941 | 0.891 |
| tier0-1 | entropy | 0.846 | 0.822 | 0.943 | 0.879 |
| tier0-2 | logp | 0.997 | 1.000 | 0.953 | 0.924 |
| tier0-2 | centred | 0.998 | 1.000 | 0.945 | 0.900 |
| tier0-2 | entropy | 0.980 | 0.928 | 0.961 | 0.926 |

![reliance scatter](reliance_scatter.png)


written to results/detector/cumulative
```

</details>

## 2026-10-31 — Final-evaluation code: tests + synthetic smoke run (mac)

- command: `.venv/bin/python -m pytest -q` → `116 passed in 62.27s` (7 new in `tests/test_final.py`)
- smoke: `scripts/final_eval.py --score-test` on a synthetic colour cache (dev seeds 0–3, test
  seeds 16–17, mapping planted in tier-0 `mnist` only): 36 settings scored; tier0 logp/centred
  mapping 0.94–1.00, entropy and tiers 1–2 near chance, as planted. Nothing run on the real zoo.

## 2026-10-31 13:39 — Final evaluation, step 1: tune heads on dev seeds (tier0/logp, k=64) (job 50291)

- node: gnode090; GPUs: 0; CPUs: 38
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: aecba31
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/final_eval.py --tune-only --groups tiers --tune-group tier0 --tune-variant logp --out results/final --k 64 --jobs 38`
- finished: 2026-10-31 14:43, 63 min, exit status 0

<details><summary>full output</summary>

```
== Sat Oct 31 01:39:28 PM IST 2026 on gnode090
colour: 1600 dev models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), 400 test models
colour: tuning on tier0/logp (1280 features), leave-one-seed-out
  tuned lr : mapping {'C': 0.31622776601683794}  reliance {'alpha': 316.22776601683796}
  tuned mlp: mapping {'alpha': 0.01, 'hidden_layer_sizes': [64]}  reliance {'alpha': 10.0, 'hidden_layer_sizes': [64]}
  tuned rf : mapping {'max_features': 0.3, 'min_samples_leaf': 5}  reliance {'max_features': 0.1, 'min_samples_leaf': 1}
  tuned mtl: mapping {'hidden': 64, 'weight_decay': 0.001, 'lam': 1.0}  reliance {'hidden': 64, 'weight_decay': 0.001, 'lam': 1.0}
lsb: 1600 dev models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), 400 test models
lsb: tuning on tier0/logp (1280 features), leave-one-seed-out
  tuned lr : mapping {'C': 0.03162277660168379}  reliance {'alpha': 316.22776601683796}
  tuned mlp: mapping {'alpha': 0.01, 'hidden_layer_sizes': [64]}  reliance {'alpha': 10.0, 'hidden_layer_sizes': [64]}
  tuned rf : mapping {'max_features': 'sqrt', 'min_samples_leaf': 1}  reliance {'max_features': 0.1, 'min_samples_leaf': 1}
  tuned mtl: mapping {'hidden': 64, 'weight_decay': 0.001, 'lam': 3.0}  reliance {'hidden': 64, 'weight_decay': 0.001, 'lam': 3.0}

hyperparameters written to results/final/chosen_hparams.json (test seeds not touched)
```

</details>

## 2026-10-31 18:00 — Final evaluation, step 2: score locked test seeds 16-19 (tiers x variants x heads, k=64) (job 50767)

- node: gnode087; GPUs: 0; CPUs: 38
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 0f54d01
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/final_eval.py --score-test --hparams results/final/chosen_hparams.json --groups tiers --tune-group tier0 --tune-variant logp --out results/final --k 64 --jobs 38`
- finished: 2026-10-31 18:04, 3 min, exit status 0

<details><summary>full output</summary>

```
== Sat Oct 31 06:00:32 PM IST 2026 on gnode087
colour: 1600 dev models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), 400 test models
lsb: 1600 dev models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]), 400 test models
scoring 72 settings on the test seeds
  colour tier0  logp     lr   mapping acc 0.807  reliance spearman 0.878 (within-rho 0.681)
  colour tier0  logp     mlp  mapping acc 0.845  reliance spearman 0.905 (within-rho 0.764)
  colour tier0  logp     rf   mapping acc 0.810  reliance spearman 0.912 (within-rho 0.782)
  colour tier0  logp     mtl  mapping acc 0.858  reliance spearman 0.924 (within-rho 0.746)
  colour tier0  centred  lr   mapping acc 0.745  reliance spearman 0.850 (within-rho 0.711)
  colour tier0  centred  mlp  mapping acc 0.845  reliance spearman 0.896 (within-rho 0.730)
  colour tier0  centred  rf   mapping acc 0.797  reliance spearman 0.921 (within-rho 0.801)
  colour tier0  centred  mtl  mapping acc 0.840  reliance spearman 0.907 (within-rho 0.747)
  colour tier0  entropy  lr   mapping acc 0.517  reliance spearman 0.852 (within-rho 0.688)
  colour tier0  entropy  mlp  mapping acc 0.655  reliance spearman 0.882 (within-rho 0.701)
  colour tier0  entropy  rf   mapping acc 0.787  reliance spearman 0.892 (within-rho 0.747)
  colour tier0  entropy  mtl  mapping acc 0.677  reliance spearman 0.844 (within-rho 0.638)
  colour tier1  logp     lr   mapping acc 1.000  reliance spearman 0.935 (within-rho 0.797)
  colour tier1  logp     mlp  mapping acc 1.000  reliance spearman 0.966 (within-rho 0.885)
  colour tier1  logp     rf   mapping acc 0.998  reliance spearman 0.961 (within-rho 0.883)
  colour tier1  logp     mtl  mapping acc 1.000  reliance spearman 0.981 (within-rho 0.913)
  colour tier1  centred  lr   mapping acc 1.000  reliance spearman 0.879 (within-rho 0.769)
  colour tier1  centred  mlp  mapping acc 1.000  reliance spearman 0.941 (within-rho 0.838)
  colour tier1  centred  rf   mapping acc 0.998  reliance spearman 0.949 (within-rho 0.879)
  colour tier1  centred  mtl  mapping acc 1.000  reliance spearman 0.950 (within-rho 0.819)
  colour tier1  entropy  lr   mapping acc 0.965  reliance spearman 0.911 (within-rho 0.697)
  colour tier1  entropy  mlp  mapping acc 0.963  reliance spearman 0.928 (within-rho 0.763)
  colour tier1  entropy  rf   mapping acc 0.988  reliance spearman 0.942 (within-rho 0.844)
  colour tier1  entropy  mtl  mapping acc 0.968  reliance spearman 0.928 (within-rho 0.767)
  colour tier2  logp     lr   mapping acc 1.000  reliance spearman 0.963 (within-rho 0.854)
  colour tier2  logp     mlp  mapping acc 1.000  reliance spearman 0.987 (within-rho 0.935)
  colour tier2  logp     rf   mapping acc 1.000  reliance spearman 0.983 (within-rho 0.925)
  colour tier2  logp     mtl  mapping acc 1.000  reliance spearman 0.991 (within-rho 0.941)
  colour tier2  centred  lr   mapping acc 1.000  reliance spearman 0.918 (within-rho 0.777)
  colour tier2  centred  mlp  mapping acc 1.000  reliance spearman 0.963 (within-rho 0.872)
  colour tier2  centred  rf   mapping acc 1.000  reliance spearman 0.962 (within-rho 0.882)
  colour tier2  centred  mtl  mapping acc 1.000  reliance spearman 0.962 (within-rho 0.835)
  colour tier2  entropy  lr   mapping acc 0.998  reliance spearman 0.949 (within-rho 0.753)
  colour tier2  entropy  mlp  mapping acc 0.998  reliance spearman 0.971 (within-rho 0.878)
  colour tier2  entropy  rf   mapping acc 1.000  reliance spearman 0.958 (within-rho 0.857)
  colour tier2  entropy  mtl  mapping acc 0.995  reliance spearman 0.966 (within-rho 0.827)
  lsb    tier0  logp     lr   mapping acc 0.995  reliance spearman 0.896 (within-rho 0.797)
  lsb    tier0  logp     mlp  mapping acc 0.973  reliance spearman 0.937 (within-rho 0.855)
  lsb    tier0  logp     rf   mapping acc 0.970  reliance spearman 0.948 (within-rho 0.916)
  lsb    tier0  logp     mtl  mapping acc 0.998  reliance spearman 0.919 (within-rho 0.828)
  lsb    tier0  centred  lr   mapping acc 0.993  reliance spearman 0.889 (within-rho 0.797)
  lsb    tier0  centred  mlp  mapping acc 0.983  reliance spearman 0.923 (within-rho 0.826)
  lsb    tier0  centred  rf   mapping acc 0.975  reliance spearman 0.945 (within-rho 0.917)
  lsb    tier0  centred  mtl  mapping acc 0.993  reliance spearman 0.915 (within-rho 0.829)
  lsb    tier0  entropy  lr   mapping acc 0.745  reliance spearman 0.885 (within-rho 0.895)
  lsb    tier0  entropy  mlp  mapping acc 0.787  reliance spearman 0.892 (within-rho 0.888)
  lsb    tier0  entropy  rf   mapping acc 0.805  reliance spearman 0.922 (within-rho 0.895)
  lsb    tier0  entropy  mtl  mapping acc 0.750  reliance spearman 0.911 (within-rho 0.856)
  lsb    tier1  logp     lr   mapping acc 0.920  reliance spearman 0.904 (within-rho 0.813)
  lsb    tier1  logp     mlp  mapping acc 0.938  reliance spearman 0.948 (within-rho 0.881)
  lsb    tier1  logp     rf   mapping acc 0.785  reliance spearman 0.948 (within-rho 0.916)
  lsb    tier1  logp     mtl  mapping acc 0.958  reliance spearman 0.929 (within-rho 0.831)
  lsb    tier1  centred  lr   mapping acc 0.940  reliance spearman 0.861 (within-rho 0.778)
  lsb    tier1  centred  mlp  mapping acc 0.945  reliance spearman 0.913 (within-rho 0.837)
  lsb    tier1  centred  rf   mapping acc 0.823  reliance spearman 0.943 (within-rho 0.920)
  lsb    tier1  centred  mtl  mapping acc 0.963  reliance spearman 0.877 (within-rho 0.807)
  lsb    tier1  entropy  lr   mapping acc 0.557  reliance spearman 0.853 (within-rho 0.871)
  lsb    tier1  entropy  mlp  mapping acc 0.635  reliance spearman 0.889 (within-rho 0.869)
  lsb    tier1  entropy  rf   mapping acc 0.693  reliance spearman 0.907 (within-rho 0.884)
  lsb    tier1  entropy  mtl  mapping acc 0.655  reliance spearman 0.913 (within-rho 0.861)
  lsb    tier2  logp     lr   mapping acc 1.000  reliance spearman 0.912 (within-rho 0.804)
  lsb    tier2  logp     mlp  mapping acc 1.000  reliance spearman 0.968 (within-rho 0.897)
  lsb    tier2  logp     rf   mapping acc 1.000  reliance spearman 0.981 (within-rho 0.941)
  lsb    tier2  logp     mtl  mapping acc 1.000  reliance spearman 0.953 (within-rho 0.871)
  lsb    tier2  centred  lr   mapping acc 1.000  reliance spearman 0.896 (within-rho 0.782)
  lsb    tier2  centred  mlp  mapping acc 1.000  reliance spearman 0.957 (within-rho 0.874)
  lsb    tier2  centred  rf   mapping acc 1.000  reliance spearman 0.959 (within-rho 0.924)
  lsb    tier2  centred  mtl  mapping acc 1.000  reliance spearman 0.925 (within-rho 0.819)
  lsb    tier2  entropy  lr   mapping acc 0.925  reliance spearman 0.930 (within-rho 0.868)
  lsb    tier2  entropy  mlp  mapping acc 0.940  reliance spearman 0.947 (within-rho 0.898)
  lsb    tier2  entropy  rf   mapping acc 0.948  reliance spearman 0.955 (within-rho 0.917)
  lsb    tier2  entropy  mtl  mapping acc 0.930  reliance spearman 0.960 (within-rho 0.897)
# Final evaluation — locked test seeds [16, 17, 18, 19]

Hyperparameters per head chosen by leave-one-seed-out CV on dev seeds 0–15 with tier0 probes / logp descriptor, then fixed; every setting is refitted on all dev models and scored once on the test models (main ρ grid, ρ = 1.0 excluded). Mapping chance = 0.25. Reliance = acc A − acc B; *within-ρ* = mean Spearman inside each ρ level. Run 2026-10-31 18:04.

## colour (1600 dev → 400 test models)

Chosen hyperparameters:

| Head | Mapping | Reliance |
|---|---|---|
| lr | {'C': 0.31622776601683794} | {'alpha': 316.22776601683796} |
| mlp | {'alpha': 0.01, 'hidden_layer_sizes': [64]} | {'alpha': 10.0, 'hidden_layer_sizes': [64]} |
| rf | {'max_features': 0.3, 'min_samples_leaf': 5} | {'max_features': 0.1, 'min_samples_leaf': 1} |
| mtl | {'hidden': 64, 'weight_decay': 0.001, 'lam': 1.0} | {'hidden': 64, 'weight_decay': 0.001, 'lam': 1.0} |

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 | logp | lr | 0.807 | 0.878 | 0.681 | 0.741 | 0.088 |
| tier0 | logp | mlp | 0.845 | 0.905 | 0.764 | 0.839 | 0.065 |
| tier0 | logp | rf | 0.810 | 0.912 | 0.782 | 0.838 | 0.066 |
| tier0 | logp | mtl | 0.858 | 0.924 | 0.746 | 0.867 | 0.060 |
| tier0 | centred | lr | 0.745 | 0.850 | 0.711 | 0.667 | 0.102 |
| tier0 | centred | mlp | 0.845 | 0.896 | 0.730 | 0.818 | 0.072 |
| tier0 | centred | rf | 0.797 | 0.921 | 0.801 | 0.847 | 0.066 |
| tier0 | centred | mtl | 0.840 | 0.907 | 0.747 | 0.836 | 0.066 |
| tier0 | entropy | lr | 0.517 | 0.852 | 0.688 | 0.731 | 0.088 |
| tier0 | entropy | mlp | 0.655 | 0.882 | 0.701 | 0.805 | 0.074 |
| tier0 | entropy | rf | 0.787 | 0.892 | 0.747 | 0.809 | 0.073 |
| tier0 | entropy | mtl | 0.677 | 0.844 | 0.638 | 0.746 | 0.081 |
| tier1 | logp | lr | 1.000 | 0.935 | 0.797 | 0.842 | 0.067 |
| tier1 | logp | mlp | 1.000 | 0.966 | 0.885 | 0.940 | 0.041 |
| tier1 | logp | rf | 0.998 | 0.961 | 0.883 | 0.913 | 0.049 |
| tier1 | logp | mtl | 1.000 | 0.981 | 0.913 | 0.965 | 0.031 |
| tier1 | centred | lr | 1.000 | 0.879 | 0.769 | 0.717 | 0.092 |
| tier1 | centred | mlp | 1.000 | 0.941 | 0.838 | 0.890 | 0.054 |
| tier1 | centred | rf | 0.998 | 0.949 | 0.879 | 0.892 | 0.055 |
| tier1 | centred | mtl | 1.000 | 0.950 | 0.819 | 0.909 | 0.051 |
| tier1 | entropy | lr | 0.965 | 0.911 | 0.697 | 0.805 | 0.074 |
| tier1 | entropy | mlp | 0.963 | 0.928 | 0.763 | 0.860 | 0.062 |
| tier1 | entropy | rf | 0.988 | 0.942 | 0.844 | 0.860 | 0.064 |
| tier1 | entropy | mtl | 0.968 | 0.928 | 0.767 | 0.871 | 0.058 |
| tier2 | logp | lr | 1.000 | 0.963 | 0.854 | 0.931 | 0.044 |
| tier2 | logp | mlp | 1.000 | 0.987 | 0.935 | 0.979 | 0.024 |
| tier2 | logp | rf | 1.000 | 0.983 | 0.925 | 0.956 | 0.036 |
| tier2 | logp | mtl | 1.000 | 0.991 | 0.941 | 0.986 | 0.019 |
| tier2 | centred | lr | 1.000 | 0.918 | 0.777 | 0.830 | 0.071 |
| tier2 | centred | mlp | 1.000 | 0.963 | 0.872 | 0.936 | 0.042 |
| tier2 | centred | rf | 1.000 | 0.962 | 0.882 | 0.914 | 0.049 |
| tier2 | centred | mtl | 1.000 | 0.962 | 0.835 | 0.934 | 0.041 |
| tier2 | entropy | lr | 0.998 | 0.949 | 0.753 | 0.889 | 0.054 |
| tier2 | entropy | mlp | 0.998 | 0.971 | 0.878 | 0.942 | 0.038 |
| tier2 | entropy | rf | 1.000 | 0.958 | 0.857 | 0.901 | 0.052 |
| tier2 | entropy | mtl | 0.995 | 0.966 | 0.827 | 0.942 | 0.039 |

### colour — by target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| tier0 | lr | 0.875 / 0.929 | 0.525 / 0.750 | 0.875 / 0.946 | 0.938 / 0.843 | 0.825 / 0.967 |
| tier0 | mlp | 0.887 / 0.951 | 0.600 / 0.768 | 0.863 / 0.951 | 0.988 / 0.868 | 0.887 / 0.955 |
| tier0 | rf | 0.887 / 0.918 | 0.450 / 0.747 | 0.887 / 0.946 | 1.000 / 0.878 | 0.825 / 0.958 |
| tier0 | mtl | 0.887 / 0.921 | 0.600 / 0.868 | 0.938 / 0.940 | 0.975 / 0.866 | 0.887 / 0.972 |
| tier1 | lr | 1.000 / 0.947 | 1.000 / 0.862 | 1.000 / 0.955 | 1.000 / 0.941 | 1.000 / 0.987 |
| tier1 | mlp | 1.000 / 0.965 | 1.000 / 0.906 | 1.000 / 0.983 | 1.000 / 0.965 | 1.000 / 0.989 |
| tier1 | rf | 1.000 / 0.967 | 0.988 / 0.831 | 1.000 / 0.980 | 1.000 / 0.966 | 1.000 / 0.977 |
| tier1 | mtl | 1.000 / 0.980 | 1.000 / 0.948 | 1.000 / 0.986 | 1.000 / 0.974 | 1.000 / 0.988 |
| tier2 | lr | 1.000 / 0.960 | 1.000 / 0.923 | 1.000 / 0.964 | 1.000 / 0.959 | 1.000 / 0.991 |
| tier2 | mlp | 1.000 / 0.981 | 1.000 / 0.975 | 1.000 / 0.991 | 1.000 / 0.980 | 1.000 / 0.991 |
| tier2 | rf | 1.000 / 0.975 | 1.000 / 0.947 | 1.000 / 0.982 | 1.000 / 0.983 | 1.000 / 0.986 |
| tier2 | mtl | 1.000 / 0.976 | 1.000 / 0.984 | 1.000 / 0.985 | 1.000 / 0.980 | 1.000 / 0.996 |

## lsb (1600 dev → 400 test models)

Chosen hyperparameters:

| Head | Mapping | Reliance |
|---|---|---|
| lr | {'C': 0.03162277660168379} | {'alpha': 316.22776601683796} |
| mlp | {'alpha': 0.01, 'hidden_layer_sizes': [64]} | {'alpha': 10.0, 'hidden_layer_sizes': [64]} |
| rf | {'max_features': 'sqrt', 'min_samples_leaf': 1} | {'max_features': 0.1, 'min_samples_leaf': 1} |
| mtl | {'hidden': 64, 'weight_decay': 0.001, 'lam': 3.0} | {'hidden': 64, 'weight_decay': 0.001, 'lam': 3.0} |

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 | logp | lr | 0.995 | 0.896 | 0.797 | 0.820 | 0.077 |
| tier0 | logp | mlp | 0.973 | 0.937 | 0.855 | 0.901 | 0.049 |
| tier0 | logp | rf | 0.970 | 0.948 | 0.916 | 0.898 | 0.055 |
| tier0 | logp | mtl | 0.998 | 0.919 | 0.828 | 0.857 | 0.056 |
| tier0 | centred | lr | 0.993 | 0.889 | 0.797 | 0.796 | 0.082 |
| tier0 | centred | mlp | 0.983 | 0.923 | 0.826 | 0.857 | 0.064 |
| tier0 | centred | rf | 0.975 | 0.945 | 0.917 | 0.888 | 0.058 |
| tier0 | centred | mtl | 0.993 | 0.915 | 0.829 | 0.853 | 0.063 |
| tier0 | entropy | lr | 0.745 | 0.885 | 0.895 | 0.756 | 0.091 |
| tier0 | entropy | mlp | 0.787 | 0.892 | 0.888 | 0.765 | 0.082 |
| tier0 | entropy | rf | 0.805 | 0.922 | 0.895 | 0.854 | 0.067 |
| tier0 | entropy | mtl | 0.750 | 0.911 | 0.856 | 0.827 | 0.070 |
| tier1 | logp | lr | 0.920 | 0.904 | 0.813 | 0.846 | 0.072 |
| tier1 | logp | mlp | 0.938 | 0.948 | 0.881 | 0.914 | 0.049 |
| tier1 | logp | rf | 0.785 | 0.948 | 0.916 | 0.902 | 0.056 |
| tier1 | logp | mtl | 0.958 | 0.929 | 0.831 | 0.877 | 0.056 |
| tier1 | centred | lr | 0.940 | 0.861 | 0.778 | 0.747 | 0.090 |
| tier1 | centred | mlp | 0.945 | 0.913 | 0.837 | 0.838 | 0.064 |
| tier1 | centred | rf | 0.823 | 0.943 | 0.920 | 0.892 | 0.058 |
| tier1 | centred | mtl | 0.963 | 0.877 | 0.807 | 0.765 | 0.072 |
| tier1 | entropy | lr | 0.557 | 0.853 | 0.871 | 0.666 | 0.109 |
| tier1 | entropy | mlp | 0.635 | 0.889 | 0.869 | 0.742 | 0.084 |
| tier1 | entropy | rf | 0.693 | 0.907 | 0.884 | 0.820 | 0.071 |
| tier1 | entropy | mtl | 0.655 | 0.913 | 0.861 | 0.814 | 0.070 |
| tier2 | logp | lr | 1.000 | 0.912 | 0.804 | 0.867 | 0.064 |
| tier2 | logp | mlp | 1.000 | 0.968 | 0.897 | 0.952 | 0.031 |
| tier2 | logp | rf | 1.000 | 0.981 | 0.941 | 0.970 | 0.030 |
| tier2 | logp | mtl | 1.000 | 0.953 | 0.871 | 0.920 | 0.037 |
| tier2 | centred | lr | 1.000 | 0.896 | 0.782 | 0.844 | 0.070 |
| tier2 | centred | mlp | 1.000 | 0.957 | 0.874 | 0.934 | 0.041 |
| tier2 | centred | rf | 1.000 | 0.959 | 0.924 | 0.918 | 0.048 |
| tier2 | centred | mtl | 1.000 | 0.925 | 0.819 | 0.883 | 0.052 |
| tier2 | entropy | lr | 0.925 | 0.930 | 0.868 | 0.867 | 0.069 |
| tier2 | entropy | mlp | 0.940 | 0.947 | 0.898 | 0.909 | 0.048 |
| tier2 | entropy | rf | 0.948 | 0.955 | 0.917 | 0.916 | 0.050 |
| tier2 | entropy | mtl | 0.930 | 0.960 | 0.897 | 0.928 | 0.042 |

### lsb — by target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| tier0 | lr | 0.988 / 0.911 | 0.988 / 0.807 | 1.000 / 0.828 | 1.000 / -0.413 | 1.000 / 0.550 |
| tier0 | mlp | 1.000 / 0.947 | 1.000 / 0.910 | 1.000 / 0.846 | 1.000 / 0.355 | 0.863 / 0.782 |
| tier0 | rf | 0.875 / 0.911 | 1.000 / 0.855 | 0.988 / 0.886 | 1.000 / 0.781 | 0.988 / 0.946 |
| tier0 | mtl | 0.988 / 0.948 | 1.000 / 0.881 | 1.000 / 0.771 | 1.000 / 0.434 | 1.000 / 0.970 |
| tier1 | lr | 0.787 / 0.896 | 0.925 / 0.800 | 0.912 / 0.825 | 0.975 / -0.225 | 1.000 / 0.792 |
| tier1 | mlp | 0.838 / 0.931 | 0.963 / 0.862 | 0.887 / 0.892 | 1.000 / 0.454 | 1.000 / 0.888 |
| tier1 | rf | 0.487 / 0.919 | 0.887 / 0.878 | 0.550 / 0.895 | 1.000 / 0.527 | 1.000 / 0.958 |
| tier1 | mtl | 0.863 / 0.889 | 0.988 / 0.774 | 0.938 / 0.807 | 1.000 / 0.361 | 1.000 / 0.961 |
| tier2 | lr | 1.000 / 0.940 | 1.000 / 0.869 | 1.000 / 0.786 | 1.000 / -0.259 | 1.000 / 0.892 |
| tier2 | mlp | 1.000 / 0.980 | 1.000 / 0.936 | 1.000 / 0.925 | 1.000 / 0.511 | 1.000 / 0.942 |
| tier2 | rf | 1.000 / 0.968 | 1.000 / 0.949 | 1.000 / 0.969 | 1.000 / 0.721 | 1.000 / 0.972 |
| tier2 | mtl | 1.000 / 0.982 | 1.000 / 0.909 | 1.000 / 0.852 | 1.000 / 0.615 | 1.000 / 0.981 |


written to results/final
```

</details>

## 2026-10-31 — Final report: bootstrap CIs + figures (mac)

- command: `.venv/bin/python scripts/final_report.py` (reads `results/final/predictions_*.csv` only;
  no refit, test seeds not re-scored) → 24 s
- output: `colour: 36 settings, 400 test models, 2000 replicates`, `lsb: 36 settings, 400 test models,
  2000 replicates`; `results/final/bootstrap_scores.csv`, `bootstrap_diffs.csv`, `figures/{tiers,
  reliance_scatter,by_target}.png`. Point estimates checked equal to `results.json` (0 mismatches).
- tests: `.venv/bin/python -m pytest -q` → `120 passed`
- summary written: `results/final/RESULTS.md`

## 2026-11-15 — Learned probes: smoke test (mac, CPU)

- commands: `scripts/zoo.py --seeds 0 1 16 --families lsb --kinds mlp --rhos 0.95 --inline` (12 MLPs in $TMPDIR),
  then `scripts/learn_probes.py --family lsb --variant {generator,direct} --k 16 --train-seeds 0 1 --val-seeds 16
  --epochs 30 --patience 30 --batch-models 4 --lr 3e-3`; earlier `eval_learned.py` on a 4+4 model zoo (runs OK).
- generator: loss 2.68 → 0.08; validation mapping 0.50 → 1.00 (4 models); best epoch 21.
- direct: loss 2.67 → 0.05; validation mapping 0.50 → 1.00; best epoch 3.
- Pipeline check only: 8 training / 4 validation models, not a result.
- `uv run pytest -q`: 132 passed.

## 2026-11-15 20:46 IST — Cloud Run GPU check (execution learn-probes-wgl4b, asia-south2)

- command: `gcloud run jobs execute learn-probes --region asia-south2 --tasks 1 --update-env-vars GPU_ONLY=1 --wait`
- image: built from `Dockerfile` (torch 2.8.0+cu128, Ada pins), job deployed with `gcloud beta run jobs deploy` (GPU tasks > 1 h need beta)
- result: **GPU CHECK: OK** — NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, capability (12, 0), driver 580.126.20 (CUDA 13.0); cuInit 0; torch matmul on cuda ok; bucket `smai-probes-idk` mounted at /mnt/gcs and writable (empty: zoo not uploaded yet).
- setup fixes needed first: `roles/run.builder` for the default compute service account (source build 403), `roles/storage.objectAdmin` on the bucket.
## 2026-11-15 16:52 — Learned probes: colour / generator / k=64 (job 81808)

- node: gnode069; GPUs: 0; CPUs: 10
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: dc7286d
- command: `/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/learn_probes.py --family colour --variant generator --k 64 --epochs 1 --limit 200 --out results/learned/colour_generator_k64 && /home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/eval_learned.py --run results/learned/colour_generator_k64 --force`

## 2026-11-15 22:56 — Learned probes, whole node: colour:generator colour:direct lsb:generator lsb:direct / k=64 (job 82277)

- node: gnode090; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 651c154
- command: `slurm/learn_probes_node.sbatch`
- finished: 2026-11-15 23:10, 14 min, exit status 0

<details><summary>full output</summary>

```
== GPU diagnostics: gnode090, job 82277, Sun Nov 15 10:56:02 PM IST 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-15b85cd7-fe27-f011-7abf-6d53e71660f6
1, 00000000:03:00.0, GPU-f5a5b47f-d451-eda7-e672-e0e08178c7ff
2, 00000000:82:00.0, GPU-690ecb12-57fb-f166-6516-dc3c387bbcc7
3, 00000000:83:00.0, GPU-aad7c930-6294-79a0-2e96-7ed54bf3007e
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.211.01  Tue Nov 25 16:36:36 UTC 2025
nvidia_uvm           1757184  8
nvidia_drm            110592  0
nvidia_modeset       1540096  1 nvidia_drm
nvidia              90501120  78 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Nov  6 16:47 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Nov  6 16:47 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Nov  6 16:47 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Nov  6 16:47 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Nov  6 16:47 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Nov  6 16:47 /dev/nvidia-modeset
crw-rw-rw- 1 root root 510,   0 Nov  6 16:47 /dev/nvidia-uvm
crw-rw-rw- 1 root root 510,   1 Nov  6 16:47 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 235, 1 Nov  6 16:47 nvidia-cap1
cr--r--r-- 1 root root 235, 2 Nov  6 16:47 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7FSZQ3P00/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (4121.8)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-8022.2)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-72622.4)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (45171.7)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-4430.0)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode090
== 22:56:20 start colour_generator on GPU 0 -> results/learned/colour_generator_k64_limit200 (log logs/slurm/learn-82277-colour_generator.txt)
== 22:56:20 start colour_direct on GPU 1 -> results/learned/colour_direct_k64_limit200 (log logs/slurm/learn-82277-colour_direct.txt)
== 22:56:20 start lsb_generator on GPU 2 -> results/learned/lsb_generator_k64_limit200 (log logs/slurm/learn-82277-lsb_generator.txt)
== 22:56:20 start lsb_direct on GPU 3 -> results/learned/lsb_direct_k64_limit200 (log logs/slurm/learn-82277-lsb_direct.txt)
== 23:04:20 lsb_generator finished on GPU 2, exit 0
   last lines of logs/slurm/learn-82277-lsb_generator.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_limit200/eval_s16-19
== 23:04:20 lsb_direct finished on GPU 3, exit 0
   last lines of logs/slurm/learn-82277-lsb_direct.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_direct_k64_limit200/eval_s16-19
== 23:10:40 colour_direct finished on GPU 1, exit 0
   last lines of logs/slurm/learn-82277-colour_direct.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_direct_k64_limit200/eval_s16-19
== 23:10:40 colour_generator finished on GPU 0, exit 0
   last lines of logs/slurm/learn-82277-colour_generator.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_limit200/eval_s16-19
== all runs done; failed: []
```

</details>

## 2026-11-16 10:05 — Learned probes, whole node: configs/learned_runs/all.txt (job 84094)

- node: gnode069; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 3 NVIDIA GeForce RTX 2080 Ti 1 Unable to determine the device handle for GPU0: 0000:02:00.0: Unknown Error
- git commit: 9100fd7
- command: `slurm/learn_probes_node.sbatch`
- finished: 2026-11-16 10:05, 0 min, exit status 3

<details><summary>full output</summary>

```
== GPU diagnostics: gnode069, job 84094, Mon Nov 16 10:05:14 AM IST 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-203-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
Unable to determine the device handle for GPU0: 0000:02:00.0: Unknown Error
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
1, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 1 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 1 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 1 MiB, 11264 MiB
Unable to determine the device handle for GPU0: 0000:02:00.0: Unknown Error
1, 00000000:03:00.0, GPU-bac5b13c-bc93-26d1-f1ae-fc965a992926
2, 00000000:82:00.0, GPU-e945ef83-45f1-966a-9f34-46fc508a55ba
3, 00000000:83:00.0, GPU-a3f1d6a8-c747-fda6-bd49-666676e5bd90
Unable to determine the device handle for GPU0: 0000:02:00.0: Unknown Error
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.211.01  Tue Nov 25 16:36:36 UTC 2025
nvidia_uvm           1757184  0
nvidia_drm            110592  0
nvidia_modeset       1540096  1 nvidia_drm
nvidia              90501120  32 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Nov  6 13:41 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Nov  6 13:41 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Nov  6 13:41 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Nov  6 13:41 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Nov  6 13:41 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Nov  6 13:41 /dev/nvidia-modeset
crw-rw-rw- 1 root root 510,   0 Nov  6 13:41 /dev/nvidia-uvm
crw-rw-rw- 1 root root 510,   1 Nov  6 13:41 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 236, 1 Nov  6 13:42 nvidia-cap1
cr--r--r-- 1 root root 236, 2 Nov  6 13:42 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7HA7NJS00/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=DENIED(5) nvidia-uvm-tools=DENIED(5) nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 999 (CUDA_ERROR_UNKNOWN)
  -> unknown error (driver/GPU state on this node, or device files blocked)
torch 2.5.1+cu118 built for CUDA 11.8
torch.cuda.init() failed: RuntimeError: CUDA unknown error - this may be due to an incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero.
GPU CHECK: FAILED
== end of GPU diagnostics (status 3)
(whole-job check status 3 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=DENIED(5) nvidia-uvm-tools=DENIED(5) nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 999 (CUDA_ERROR_UNKNOWN)
  -> unknown error (driver/GPU state on this node, or device files blocked)
torch 2.5.1+cu118 built for CUDA 11.8
torch.cuda.init() failed: RuntimeError: CUDA unknown error - this may be due to an incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero.
GPU CHECK: FAILED
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=DENIED(5) nvidia-uvm-tools=DENIED(5) nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 999 (CUDA_ERROR_UNKNOWN)
  -> unknown error (driver/GPU state on this node, or device files blocked)
torch 2.5.1+cu118 built for CUDA 11.8
torch.cuda.init() failed: RuntimeError: CUDA unknown error - this may be due to an incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero.
GPU CHECK: FAILED
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=DENIED(5) nvidia-uvm-tools=DENIED(5) nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 999 (CUDA_ERROR_UNKNOWN)
  -> unknown error (driver/GPU state on this node, or device files blocked)
torch 2.5.1+cu118 built for CUDA 11.8
torch.cuda.init() failed: RuntimeError: CUDA unknown error - this may be due to an incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero.
GPU CHECK: FAILED
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=DENIED(5) nvidia-uvm-tools=DENIED(5) nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 999 (CUDA_ERROR_UNKNOWN)
  -> unknown error (driver/GPU state on this node, or device files blocked)
torch 2.5.1+cu118 built for CUDA 11.8
torch.cuda.init() failed: RuntimeError: CUDA unknown error - this may be due to an incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero.
GPU CHECK: FAILED
== working GPUs: [] of [0 1 2 3] on gnode069
no usable GPU on gnode069
```

</details>

## 2026-11-16 10:10 — Learned probes, whole node: configs/learned_runs/all.txt (job 84109)

- node: gnode070; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 9100fd7
- command: `slurm/learn_probes_node.sbatch`
- finished: 2026-11-16 13:04, 173 min, exit status 0

<details><summary>full output</summary>

```
== GPU diagnostics: gnode070, job 84109, Mon Nov 16 10:10:46 AM IST 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-194-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-7a73332f-c6ba-8fb9-03ec-aeab6f80d666
1, 00000000:03:00.0, GPU-e356fcd4-1d44-a564-e38c-d5c80c7a1b2e
2, 00000000:82:00.0, GPU-3547344e-4365-fe14-1565-3384aa0fa72a
3, 00000000:83:00.0, GPU-5d97153c-baaa-6e31-90f3-1dd2a2dda19d
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX x86_64 Kernel Module  595.91.07  Wed Jul 29 02:50:21 UTC 2026
nvidia_uvm           1708032  8
nvidia_drm            110592  0
nvidia_modeset       1523712  1 nvidia_drm
nvidia              98840576  80 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Oct  1 11:14 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Oct  1 11:14 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Oct  1 11:14 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Oct  1 11:14 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Oct  1 11:14 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Oct  1 11:14 /dev/nvidia-modeset
crw-rw-rw- 1 root root 510,   0 Oct  1 11:14 /dev/nvidia-uvm
crw-rw-rw- 1 root root 510,   1 Oct  1 11:14 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 235, 1 Oct  1 11:14 nvidia-cap1
cr--r--r-- 1 root root 235, 2 Oct  1 11:14 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7HAHSFN00/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (25440.5)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (53999.9)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (51693.3)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-26528.9)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (24823.4)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode070
== 24 run(s) to do on 4 GPU(s)
== 10:11:06 start colour_generator_k64 on GPU 0 -> results/learned/colour_generator_k64 (log logs/slurm/learn-84109-colour_generator_k64.txt)
== 10:11:06 start colour_direct_k64 on GPU 1 -> results/learned/colour_direct_k64 (log logs/slurm/learn-84109-colour_direct_k64.txt)
== 10:11:06 start lsb_generator_k64 on GPU 2 -> results/learned/lsb_generator_k64 (log logs/slurm/learn-84109-lsb_generator_k64.txt)
== 10:11:06 start lsb_direct_k64 on GPU 3 -> results/learned/lsb_direct_k64 (log logs/slurm/learn-84109-lsb_direct_k64.txt)
== 10:27:06 lsb_generator_k64 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84109-lsb_generator_k64.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64/eval_s16-19
== 10:27:06 start colour_generator_k64_seed1 on GPU 2 -> results/learned/colour_generator_k64_seed1 (extra: --seed 1) (log logs/slurm/learn-84109-colour_generator_k64_seed1.txt)
== 10:38:06 lsb_direct_k64 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84109-lsb_direct_k64.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_direct_k64/eval_s16-19
== 10:38:06 start colour_direct_k64_seed1 on GPU 3 -> results/learned/colour_direct_k64_seed1 (extra: --seed 1) (log logs/slurm/learn-84109-colour_direct_k64_seed1.txt)
== 10:42:06 colour_generator_k64 finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84109-colour_generator_k64.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64/eval_s16-19
== 10:42:06 start lsb_generator_k64_seed1 on GPU 0 -> results/learned/lsb_generator_k64_seed1 (extra: --seed 1) (log logs/slurm/learn-84109-lsb_generator_k64_seed1.txt)
== 10:45:06 colour_direct_k64 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84109-colour_direct_k64.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_direct_k64/eval_s16-19
== 10:45:06 start lsb_direct_k64_seed1 on GPU 1 -> results/learned/lsb_direct_k64_seed1 (extra: --seed 1) (log logs/slurm/learn-84109-lsb_direct_k64_seed1.txt)
== 10:57:06 lsb_generator_k64_seed1 finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84109-lsb_generator_k64_seed1.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_seed1/eval_s16-19
== 10:57:06 start colour_generator_k64_seed2 on GPU 0 -> results/learned/colour_generator_k64_seed2 (extra: --seed 2) (log logs/slurm/learn-84109-colour_generator_k64_seed2.txt)
== 10:59:06 colour_generator_k64_seed1 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84109-colour_generator_k64_seed1.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_seed1/eval_s16-19
== 10:59:06 start colour_direct_k64_seed2 on GPU 2 -> results/learned/colour_direct_k64_seed2 (extra: --seed 2) (log logs/slurm/learn-84109-colour_direct_k64_seed2.txt)
== 11:01:46 colour_direct_k64_seed1 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84109-colour_direct_k64_seed1.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_direct_k64_seed1/eval_s16-19
== 11:01:46 start lsb_generator_k64_seed2 on GPU 3 -> results/learned/lsb_generator_k64_seed2 (extra: --seed 2) (log logs/slurm/learn-84109-lsb_generator_k64_seed2.txt)
== 11:10:46 lsb_direct_k64_seed1 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84109-lsb_direct_k64_seed1.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_direct_k64_seed1/eval_s16-19
== 11:10:46 start lsb_direct_k64_seed2 on GPU 1 -> results/learned/lsb_direct_k64_seed2 (extra: --seed 2) (log logs/slurm/learn-84109-lsb_direct_k64_seed2.txt)
== 11:24:46 lsb_generator_k64_seed2 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84109-lsb_generator_k64_seed2.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_seed2/eval_s16-19
== 11:24:46 start colour_generator_k64_noquant on GPU 3 -> results/learned/colour_generator_k64_noquant (extra: --quantise none) (log logs/slurm/learn-84109-colour_generator_k64_noquant.txt)
== 11:28:26 colour_generator_k64_seed2 finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84109-colour_generator_k64_seed2.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_seed2/eval_s16-19
== 11:28:26 start colour_direct_k64_noquant on GPU 0 -> results/learned/colour_direct_k64_noquant (extra: --quantise none) (log logs/slurm/learn-84109-colour_direct_k64_noquant.txt)
== 11:31:06 colour_direct_k64_seed2 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84109-colour_direct_k64_seed2.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_direct_k64_seed2/eval_s16-19
== 11:31:06 start lsb_generator_k64_noquant on GPU 2 -> results/learned/lsb_generator_k64_noquant (extra: --quantise none) (log logs/slurm/learn-84109-lsb_generator_k64_noquant.txt)
== 11:36:46 lsb_direct_k64_seed2 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84109-lsb_direct_k64_seed2.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_direct_k64_seed2/eval_s16-19
== 11:36:46 start lsb_direct_k64_noquant on GPU 1 -> results/learned/lsb_direct_k64_noquant (extra: --quantise none) (log logs/slurm/learn-84109-lsb_direct_k64_noquant.txt)
== 11:55:07 lsb_direct_k64_noquant finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84109-lsb_direct_k64_noquant.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_direct_k64_noquant/eval_s16-19
== 11:55:07 start colour_generator_k16 on GPU 1 -> results/learned/colour_generator_k16 (log logs/slurm/learn-84109-colour_generator_k16.txt)
== 11:56:07 lsb_generator_k64_noquant finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84109-lsb_generator_k64_noquant.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_noquant/eval_s16-19
== 11:56:07 colour_generator_k64_noquant finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84109-colour_generator_k64_noquant.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_noquant/eval_s16-19
== 11:56:07 start colour_direct_k16 on GPU 2 -> results/learned/colour_direct_k16 (log logs/slurm/learn-84109-colour_direct_k16.txt)
== 11:56:07 start lsb_generator_k16 on GPU 3 -> results/learned/lsb_generator_k16 (log logs/slurm/learn-84109-lsb_generator_k16.txt)
== 12:00:47 colour_direct_k64_noquant finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84109-colour_direct_k64_noquant.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_direct_k64_noquant/eval_s16-19
== 12:00:47 start lsb_direct_k16 on GPU 0 -> results/learned/lsb_direct_k16 (log logs/slurm/learn-84109-lsb_direct_k16.txt)
== 12:06:47 colour_direct_k16 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84109-colour_direct_k16.txt:
     | random_mnist_noisy | rf | 0.675 / 0.879 | 0.300 / 0.732 | 0.713 / 0.787 | 0.988 / 0.842 | 0.487 / 0.950 |
     | random_mnist_noisy | mtl | 0.700 / 0.863 | 0.325 / 0.801 | 0.738 / 0.798 | 0.975 / 0.831 | 0.275 / 0.941 |
     
     written to results/learned/colour_direct_k16/eval_s16-19
== 12:06:47 start colour_generator_k128 on GPU 2 -> results/learned/colour_generator_k128 (log logs/slurm/learn-84109-colour_generator_k128.txt)
== 12:07:27 lsb_generator_k16 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84109-lsb_generator_k16.txt:
     | random_mnist_noisy | rf | 0.600 / 0.876 | 1.000 / 0.776 | 0.938 / 0.776 | 0.975 / 0.734 | 0.963 / 0.924 |
     | random_mnist_noisy | mtl | 0.800 / 0.840 | 1.000 / 0.724 | 1.000 / 0.676 | 1.000 / 0.367 | 0.912 / 0.903 |
     
     written to results/learned/lsb_generator_k16/eval_s16-19
== 12:07:27 start colour_direct_k128 on GPU 3 -> results/learned/colour_direct_k128 (log logs/slurm/learn-84109-colour_direct_k128.txt)
== 12:08:47 colour_generator_k16 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84109-colour_generator_k16.txt:
     | random_mnist_noisy | rf | 0.675 / 0.879 | 0.300 / 0.732 | 0.713 / 0.787 | 0.988 / 0.842 | 0.487 / 0.950 |
     | random_mnist_noisy | mtl | 0.700 / 0.863 | 0.325 / 0.801 | 0.738 / 0.798 | 0.975 / 0.831 | 0.275 / 0.941 |
     
     written to results/learned/colour_generator_k16/eval_s16-19
== 12:08:47 start lsb_generator_k128 on GPU 1 -> results/learned/lsb_generator_k128 (log logs/slurm/learn-84109-lsb_generator_k128.txt)
== 12:16:07 lsb_direct_k16 finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84109-lsb_direct_k16.txt:
     | random_mnist_noisy | rf | 0.600 / 0.876 | 1.000 / 0.776 | 0.938 / 0.776 | 0.975 / 0.734 | 0.963 / 0.924 |
     | random_mnist_noisy | mtl | 0.800 / 0.840 | 1.000 / 0.724 | 1.000 / 0.676 | 1.000 / 0.367 | 0.912 / 0.903 |
     
     written to results/learned/lsb_direct_k16/eval_s16-19
== 12:16:07 start lsb_direct_k128 on GPU 0 -> results/learned/lsb_direct_k128 (log logs/slurm/learn-84109-lsb_direct_k128.txt)
== 12:51:07 lsb_generator_k128 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84109-lsb_generator_k128.txt:
     | random_mnist_noisy | rf | 0.762 / 0.918 | 1.000 / 0.870 | 1.000 / 0.904 | 1.000 / 0.788 | 1.000 / 0.962 |
     | random_mnist_noisy | mtl | 0.975 / 0.923 | 1.000 / 0.907 | 1.000 / 0.819 | 1.000 / 0.518 | 1.000 / 0.970 |
     
     written to results/learned/lsb_generator_k128/eval_s16-19
== 12:52:07 lsb_direct_k128 finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84109-lsb_direct_k128.txt:
     | random_mnist_noisy | rf | 0.762 / 0.918 | 1.000 / 0.870 | 1.000 / 0.904 | 1.000 / 0.788 | 1.000 / 0.962 |
     | random_mnist_noisy | mtl | 0.975 / 0.923 | 1.000 / 0.907 | 1.000 / 0.819 | 1.000 / 0.518 | 1.000 / 0.970 |
     
     written to results/learned/lsb_direct_k128/eval_s16-19
== 12:55:27 colour_generator_k128 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84109-colour_generator_k128.txt:
     | random_mnist_noisy | rf | 0.750 / 0.915 | 0.325 / 0.759 | 0.750 / 0.902 | 1.000 / 0.859 | 0.588 / 0.943 |
     | random_mnist_noisy | mtl | 0.863 / 0.916 | 0.438 / 0.864 | 0.900 / 0.828 | 0.988 / 0.853 | 0.600 / 0.951 |
     
     written to results/learned/colour_generator_k128/eval_s16-19
== 13:04:07 colour_direct_k128 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84109-colour_direct_k128.txt:
     | random_mnist_noisy | rf | 0.750 / 0.915 | 0.325 / 0.759 | 0.750 / 0.902 | 1.000 / 0.859 | 0.588 / 0.943 |
     | random_mnist_noisy | mtl | 0.863 / 0.916 | 0.438 / 0.864 | 0.900 / 0.828 | 0.988 / 0.853 | 0.600 / 0.951 |
     
     written to results/learned/colour_direct_k128/eval_s16-19
== all runs done; failed: []
```

</details>

## 2026-11-16 09:58 — Learned probes, whole node: configs/learned_runs/probegen.txt (job 84823)

- node: gnode088; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: cec6c1a
- command: `slurm/learn_probes_node.sbatch`
- finished: 2026-11-16 11:05, 66 min, exit status 0

<details><summary>full output</summary>

```
== GPU diagnostics: gnode088, job 84823, Mon Nov 16 09:58:48 AM UTC 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-194-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-ce668e5e-b27c-9167-4041-fc49f7ebc6d2
1, 00000000:03:00.0, GPU-e16c6222-f212-9fe7-e3a9-5400b9d8d5a8
2, 00000000:82:00.0, GPU-c8a87eda-94cb-e238-5190-0da860949e98
3, 00000000:83:00.0, GPU-3d04259b-2baf-9ee0-8e86-927d94a56ffc
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.91.07  Release Build  (dvs-builder@U22-I3-B08-02-2)  Wed Jul 29 03:01:16 UTC 2026
nvidia_uvm           1728512  16
nvidia_drm            114688  0
nvidia_modeset       1736704  1 nvidia_drm
nvidia              14684160  80 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Oct  1 12:42 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Oct  1 12:42 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Oct  1 12:42 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Oct  1 12:42 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Oct  1 12:42 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Oct  1 12:42 /dev/nvidia-modeset
crw-rw-rw- 1 root root 508,   0 Oct  1 12:42 /dev/nvidia-uvm
crw-rw-rw- 1 root root 508,   1 Oct  1 12:42 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 511, 1 Oct  1 12:44 nvidia-cap1
cr--r--r-- 1 root root 511, 2 Oct  1 12:44 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7HWQP4K00/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (39070.3)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (27813.2)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (23763.0)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (44072.7)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-21276.3)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode088
== 10 run(s) to do on 4 GPU(s)
== 09:59:11 start colour_probegen_k64_paper on GPU 0 -> results/learned/colour_probegen_k64_paper (extra: --head-layers 5 --hidden 256) (log logs/slurm/learn-84823-colour_probegen_k64_paper.txt)
== 09:59:11 start lsb_probegen_k64_paper on GPU 1 -> results/learned/lsb_probegen_k64_paper (extra: --head-layers 5 --hidden 256) (log logs/slurm/learn-84823-lsb_probegen_k64_paper.txt)
== 09:59:11 start colour_probegen_k64_paper_seed1 on GPU 2 -> results/learned/colour_probegen_k64_paper_seed1 (extra: --head-layers 5 --hidden 256 --seed 1) (log logs/slurm/learn-84823-colour_probegen_k64_paper_seed1.txt)
== 09:59:11 start lsb_probegen_k64_paper_seed1 on GPU 3 -> results/learned/lsb_probegen_k64_paper_seed1 (extra: --head-layers 5 --hidden 256 --seed 1) (log logs/slurm/learn-84823-lsb_probegen_k64_paper_seed1.txt)
== 10:18:51 colour_probegen_k64_paper finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84823-colour_probegen_k64_paper.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_probegen_k64_paper/eval_s16-19
== 10:18:51 start colour_probegen_k64_paper_seed2 on GPU 0 -> results/learned/colour_probegen_k64_paper_seed2 (extra: --head-layers 5 --hidden 256 --seed 2) (log logs/slurm/learn-84823-colour_probegen_k64_paper_seed2.txt)
== 10:19:51 colour_probegen_k64_paper_seed1 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84823-colour_probegen_k64_paper_seed1.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_probegen_k64_paper_seed1/eval_s16-19
== 10:19:51 start lsb_probegen_k64_paper_seed2 on GPU 2 -> results/learned/lsb_probegen_k64_paper_seed2 (extra: --head-layers 5 --hidden 256 --seed 2) (log logs/slurm/learn-84823-lsb_probegen_k64_paper_seed2.txt)
== 10:26:11 lsb_probegen_k64_paper_seed1 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84823-lsb_probegen_k64_paper_seed1.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_probegen_k64_paper_seed1/eval_s16-19
== 10:26:11 start colour_probegen_k64 on GPU 3 -> results/learned/colour_probegen_k64 (log logs/slurm/learn-84823-colour_probegen_k64.txt)
== 10:27:51 lsb_probegen_k64_paper finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84823-lsb_probegen_k64_paper.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_probegen_k64_paper/eval_s16-19
== 10:27:51 start lsb_probegen_k64 on GPU 1 -> results/learned/lsb_probegen_k64 (log logs/slurm/learn-84823-lsb_probegen_k64.txt)
== 10:40:51 colour_probegen_k64_paper_seed2 finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84823-colour_probegen_k64_paper_seed2.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_probegen_k64_paper_seed2/eval_s16-19
== 10:40:51 start colour_generator_k64_paperhead on GPU 0 -> results/learned/colour_generator_k64_paperhead (extra: --head-layers 5 --hidden 256) (log logs/slurm/learn-84823-colour_generator_k64_paperhead.txt)
== 10:42:11 lsb_probegen_k64_paper_seed2 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84823-lsb_probegen_k64_paper_seed2.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_probegen_k64_paper_seed2/eval_s16-19
== 10:42:11 start lsb_generator_k64_paperhead on GPU 2 -> results/learned/lsb_generator_k64_paperhead (extra: --head-layers 5 --hidden 256) (log logs/slurm/learn-84823-lsb_generator_k64_paperhead.txt)
== 10:53:31 lsb_probegen_k64 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-84823-lsb_probegen_k64.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_probegen_k64/eval_s16-19
== 10:58:11 colour_probegen_k64 finished on GPU 3, exit 0
   last lines of logs/slurm/learn-84823-colour_probegen_k64.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_probegen_k64/eval_s16-19
== 10:58:51 colour_generator_k64_paperhead finished on GPU 0, exit 0
   last lines of logs/slurm/learn-84823-colour_generator_k64_paperhead.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_paperhead/eval_s16-19
== 11:05:11 lsb_generator_k64_paperhead finished on GPU 2, exit 0
   last lines of logs/slurm/learn-84823-lsb_generator_k64_paperhead.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_paperhead/eval_s16-19
== all runs done; failed: []
```

</details>

## 2026-11-16 18:24 — Learned probes, whole node: configs/learned_runs/probegen_retry.txt (job 85500)

- node: gnode090; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 06b20ff
- command: `slurm/learn_probes_node.sbatch`
- finished: 2026-11-16 18:58, 33 min, exit status 0

<details><summary>full output</summary>

```
== GPU diagnostics: gnode090, job 85500, Mon Nov 16 06:24:53 PM IST 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-203-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-15b85cd7-fe27-f011-7abf-6d53e71660f6
1, 00000000:03:00.0, GPU-f5a5b47f-d451-eda7-e672-e0e08178c7ff
2, 00000000:82:00.0, GPU-690ecb12-57fb-f166-6516-dc3c387bbcc7
3, 00000000:83:00.0, GPU-aad7c930-6294-79a0-2e96-7ed54bf3007e
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.211.01  Tue Nov 25 16:36:36 UTC 2025
nvidia_uvm           1757184  8
nvidia_drm            110592  0
nvidia_modeset       1540096  1 nvidia_drm
nvidia              90501120  78 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Nov  6 16:47 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Nov  6 16:47 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Nov  6 16:47 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Nov  6 16:47 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Nov  6 16:47 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Nov  6 16:47 /dev/nvidia-modeset
crw-rw-rw- 1 root root 510,   0 Nov  6 16:47 /dev/nvidia-uvm
crw-rw-rw- 1 root root 510,   1 Nov  6 16:47 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 235, 1 Nov  6 16:47 nvidia-cap1
cr--r--r-- 1 root root 235, 2 Nov  6 16:47 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7J6TG2C00/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (16368.3)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (9676.2)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (69040.2)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-26223.4)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (76566.9)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode090
== 4 run(s) to do on 4 GPU(s)
== 18:25:09 start colour_probegen_k64_paper_nostop on GPU 0 -> results/learned/colour_probegen_k64_paper_nostop (extra: --head-layers 5 --hidden 256 --patience 50) (log logs/slurm/learn-85500-colour_probegen_k64_paper_nostop.txt)
== 18:25:09 start colour_probegen_k64_paper_nostop_nowd on GPU 1 -> results/learned/colour_probegen_k64_paper_nostop_nowd (extra: --head-layers 5 --hidden 256 --patience 50 --weight-decay 0) (log logs/slurm/learn-85500-colour_probegen_k64_paper_nostop_nowd.txt)
== 18:25:09 start colour_generator_k64_paperhead_nostop on GPU 2 -> results/learned/colour_generator_k64_paperhead_nostop (extra: --head-layers 5 --hidden 256 --patience 50) (log logs/slurm/learn-85500-colour_generator_k64_paperhead_nostop.txt)
== 18:25:09 start colour_generator_k64_paperhead_nostop_nowd on GPU 3 -> results/learned/colour_generator_k64_paperhead_nostop_nowd (extra: --head-layers 5 --hidden 256 --patience 50 --weight-decay 0) (log logs/slurm/learn-85500-colour_generator_k64_paperhead_nostop_nowd.txt)
== 18:57:29 colour_generator_k64_paperhead_nostop finished on GPU 2, exit 0
   last lines of logs/slurm/learn-85500-colour_generator_k64_paperhead_nostop.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_paperhead_nostop/eval_s16-19
== 18:57:29 colour_generator_k64_paperhead_nostop_nowd finished on GPU 3, exit 0
   last lines of logs/slurm/learn-85500-colour_generator_k64_paperhead_nostop_nowd.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_generator_k64_paperhead_nostop_nowd/eval_s16-19
== 18:58:29 colour_probegen_k64_paper_nostop_nowd finished on GPU 1, exit 0
   last lines of logs/slurm/learn-85500-colour_probegen_k64_paper_nostop_nowd.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_probegen_k64_paper_nostop_nowd/eval_s16-19
== 18:58:29 colour_probegen_k64_paper_nostop finished on GPU 0, exit 0
   last lines of logs/slurm/learn-85500-colour_probegen_k64_paper_nostop.txt:
     | random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
     | random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
     
     written to results/learned/colour_probegen_k64_paper_nostop/eval_s16-19
== all runs done; failed: []
```

</details>

## 2026-11-16 19:05 — CIFAR-10 smoke test (mac, CPU, by hand)

Data: first built from the Hugging Face cache of `uoft-cs/cifar10` (from Assignment 4), reordered to
the official batch order. Later the same day the official archive was downloaded from a Hugging Face
mirror (Toronto served ~10 KB/s) and accepted on its MD5 (c58f30108f718f92721af3b95e74349a = official):
all raw RGB images and labels are identical to the reordered cache. `cifar.npz` was then rebuilt from
the archive with integer grayscale (the first float-matmul version rounded 2,699 of 39.2 M train pixels
differently, by 1 grey level, depending on memory layout; fixed + tested). Checks below re-run on the
rebuilt file: ALL CHECKS PASSED. The smoke-test numbers are from the first build (≤ 1 grey level off
on 0.007 % of pixels).
`SP_DATASET=cifar .venv/bin/python scripts/check_data.py --out artifacts/previews_cifar` → ALL CHECKS PASSED
(train 45,000 / val 5,000 / test 10,000; match rates 0.99 / 0.20 / 0.00; LSB max |x − clean| = 1).
Then `run_one` with the zoo's real hyperparameters:

| model (ρ = 0.99, mapping 0, seed 0) | acc A | acc B | reliance | epochs | time (Mac CPU) |
|---|---|---|---|---|---|
| colour cnn | 0.990 | 0.200 | 0.789 | 4 | 41 s |
| colour mlp | 0.990 | 0.200 | 0.789 | 4 | 4 s |
| lsb cnn | 0.810 | 0.690 | 0.120 | 15 (cap) | 204 s |
| lsb mlp | 0.915 | 0.311 | 0.604 | 15 (cap) | 10 s |

## 2026-11-16 13:56 — Test zoo 2 (artifacts/zoo_test2), seeds 20 21 22 23 (job 85720)

- node: gnode088; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: 2738fc8
- command: `slurm/zoo_test2.sbatch`
- finished: 2026-11-16 14:59, 63 min, exit status 0

<details><summary>full output</summary>

```
== GPU diagnostics: gnode088, job 85720, Mon Nov 16 01:56:13 PM UTC 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-194-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 595.91.07, Default, Disabled, 1 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-ce668e5e-b27c-9167-4041-fc49f7ebc6d2
1, 00000000:03:00.0, GPU-e16c6222-f212-9fe7-e3a9-5400b9d8d5a8
2, 00000000:82:00.0, GPU-c8a87eda-94cb-e238-5190-0da860949e98
3, 00000000:83:00.0, GPU-3d04259b-2baf-9ee0-8e86-927d94a56ffc
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX Open Kernel Module for x86_64  595.91.07  Release Build  (dvs-builder@U22-I3-B08-02-2)  Wed Jul 29 03:01:16 UTC 2026
nvidia_uvm           1728512  16
nvidia_drm            114688  0
nvidia_modeset       1736704  1 nvidia_drm
nvidia              14684160  80 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Oct  1 12:42 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Oct  1 12:42 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Oct  1 12:42 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Oct  1 12:42 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Oct  1 12:42 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Oct  1 12:42 /dev/nvidia-modeset
crw-rw-rw- 1 root root 508,   0 Oct  1 12:42 /dev/nvidia-uvm
crw-rw-rw- 1 root root 508,   1 Oct  1 12:42 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 511, 1 Oct  1 12:44 nvidia-cap1
cr--r--r-- 1 root root 511, 2 Oct  1 12:44 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7JAAVVN00/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (63234.4)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (12861.3)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (34224.6)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (44928.4)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 13.2
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (31141.4)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode088
== Mon Nov 16 01:56:27 PM UTC 2026 on gnode088, CUDA_VISIBLE_DEVICES=0,1,2,3, features in /ssd_scratch/kaushik.yadala/shortcut_probe/features
== command: /home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/.venv/bin/python scripts/zoo.py --seeds 20 21 22 23 --gpus 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8 --threads 2 --features /ssd_scratch/kaushik.yadala/shortcut_probe/features --out artifacts/zoo_test2
ada5:/home2/kaushik.yadala   50G   46G  4.1G  92% /home2/kaushik.yadala
zoo: 960 specs (seeds [20, 21, 22, 23], rho (0.95, 0.98, 0.99, 0.995, 0.998, 1.0)), 0 done, 960 to run (576 GPU / 384 CPU); by kind {'cnn': 192, 'mlp': 192, 'resnet_linear': 192, 'lr': 192, 'svm': 192}
rough estimate: 0.6 h
960 to run (576 GPU, 384 CPU), 0 already done; by kind {'cnn': 192, 'mlp': 192, 'resnet_linear': 192, 'lr': 192, 'svm': 192}
precomputing fixed-extractor features ...
  features hog_ppc4_o12_b4 / colour / train: done
  features hog_ppc4_o12_b4 / colour / val: done
  features hog_ppc4_o12_b4 / colour / test_a: done
  features hog_ppc4_o12_b8 / colour / train: done
  features hog_ppc4_o12_b8 / colour / val: done
  features hog_ppc4_o12_b8 / colour / test_a: done
  features hog_ppc4_o9_b8 / colour / train: done
  features hog_ppc4_o9_b8 / colour / val: done
  features hog_ppc4_o9_b8 / colour / test_a: done
  features hog_ppc7_o12_b8 / colour / train: done
  features hog_ppc7_o12_b8 / colour / val: done
  features hog_ppc7_o12_b8 / colour / test_a: done
  features hog_ppc7_o9_b8 / colour / train: done
  features hog_ppc7_o9_b8 / colour / val: done
  features hog_ppc7_o9_b8 / colour / test_a: done
  features resnet18_imagenet_112 / colour / train: done
  features resnet18_imagenet_112 / colour / val: done
  features resnet18_imagenet_112 / colour / test_a: done
  features resnet18_imagenet_112 / lsb / train: done
  features resnet18_imagenet_112 / lsb / val: done
  features resnet18_imagenet_112 / lsb / test_a: done
  features resnet18_imagenet_224 / colour / train: done
  features resnet18_imagenet_224 / colour / val: done
  features resnet18_imagenet_224 / colour / test_a: done
  features resnet18_imagenet_224 / lsb / train: done
  features resnet18_imagenet_224 / lsb / val: done
  features resnet18_imagenet_224 / lsb / test_a: done
[cuda:3] ok     colour_cnn_m0_r0.98_s21                          22.1s  acc_a 0.995 acc_b 0.855 reliance +0.140
[cuda:2] ok     colour_cnn_m0_r0.98_s22                          23.3s  acc_a 0.992 acc_b 0.770 reliance +0.222
[cuda:0] ok     colour_cnn_m0_r0.98_s20                          31.4s  acc_a 0.995 acc_b 0.880 reliance +0.115
[cuda:1] ok     colour_cnn_m0_r0.95_s23                          37.3s  acc_a 0.993 acc_b 0.945 reliance +0.048
[cuda:0] ok     colour_cnn_m0_r0.95_s21                          39.2s  acc_a 0.995 acc_b 0.941 reliance +0.054
[cuda:2] ok     colour_cnn_m0_r0.98_s23                          40.4s  acc_a 0.995 acc_b 0.880 reliance +0.115
[cuda:3] ok     colour_cnn_m0_r0.95_s22                          47.4s  acc_a 0.994 acc_b 0.937 reliance +0.057
[cpu] ok     colour_lr_m0_r0.98_s20                           47.6s  acc_a 0.990 acc_b 0.775 reliance +0.216
[cuda:1] ok     colour_cnn_m0_r0.95_s20                          51.3s  acc_a 0.994 acc_b 0.954 reliance +0.040
[cpu] ok     colour_lr_m0_r0.95_s20                           52.4s  acc_a 0.985 acc_b 0.857 reliance +0.128
[cuda:2] ok     colour_cnn_m0_r0.99_s21                          32.7s  acc_a 0.996 acc_b 0.769 reliance +0.227
[cuda:2] ok     colour_cnn_m0_r0.995_s21                         18.1s  acc_a 0.997 acc_b 0.456 reliance +0.541
[cuda:2] ok     colour_cnn_m0_r0.998_s21                          7.1s  acc_a 0.998 acc_b 0.221 reliance +0.777
[cuda:3] ok     colour_cnn_m0_r0.99_s20                          45.6s  acc_a 0.997 acc_b 0.790 reliance +0.207
[cuda:1] ok     colour_cnn_m0_r0.99_s23                          32.9s  acc_a 0.996 acc_b 0.817 reliance +0.180
[cpu] ok     colour_lr_m0_r0.99_s20                           24.3s  acc_a 0.994 acc_b 0.689 reliance +0.305
[cuda:0] ok     colour_cnn_m0_r0.995_s20                         36.9s  acc_a 0.997 acc_b 0.667 reliance +0.330
[cuda:1] ok     colour_cnn_m0_r0.995_s23                         24.8s  acc_a 0.997 acc_b 0.727 reliance +0.271
[cpu] ok     colour_lr_m0_r0.95_s21                           76.8s  acc_a 0.989 acc_b 0.904 reliance +0.085
[cuda:3] ok     colour_cnn_m0_r0.998_s23                         12.2s  acc_a 0.998 acc_b 0.217 reliance +0.781
[cuda:0] ok     colour_cnn_m0_r0.99_s22                          49.0s  acc_a 0.998 acc_b 0.838 reliance +0.159
[cuda:3] ok     colour_cnn_m0_r0.995_s22                         34.2s  acc_a 0.998 acc_b 0.707 reliance +0.291
[cuda:1] ok     colour_cnn_m0_r1_s20                             13.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m0_r1_s21                              9.1s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_lr_m0_r0.98_s22                           90.1s  acc_a 0.993 acc_b 0.844 reliance +0.150
[cpu] ok     colour_lr_m0_r0.95_s23                           94.0s  acc_a 0.991 acc_b 0.899 reliance +0.092
[cpu] ok     colour_lr_m0_r0.98_s21                           94.0s  acc_a 0.993 acc_b 0.861 reliance +0.132
[cuda:1] ok     colour_cnn_m0_r1_s22                             18.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.95_s22                           94.7s  acc_a 0.988 acc_b 0.896 reliance +0.092
[cuda:2] ok     colour_cnn_m0_r0.998_s20                         38.7s  acc_a 0.998 acc_b 0.426 reliance +0.572
[cuda:2] ok     colour_cnn_m0_r0.998_s22                         32.1s  acc_a 0.998 acc_b 0.400 reliance +0.599
[cuda:3] ok     colour_cnn_m0_r1_s23                             28.3s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m1_r0.95_s21                          28.9s  acc_a 0.994 acc_b 0.927 reliance +0.067
[cpu] ok     colour_lr_m0_r0.99_s21                           58.6s  acc_a 0.996 acc_b 0.777 reliance +0.219
[cpu] ok     colour_lr_m0_r0.98_s23                          111.4s  acc_a 0.994 acc_b 0.847 reliance +0.147
[cuda:2] ok     colour_cnn_m1_r0.98_s21                          28.0s  acc_a 0.995 acc_b 0.857 reliance +0.138
[cuda:1] ok     colour_cnn_m1_r0.95_s22                          40.5s  acc_a 0.994 acc_b 0.948 reliance +0.047
[cuda:0] ok     colour_cnn_m1_r0.95_s23                          46.4s  acc_a 0.993 acc_b 0.936 reliance +0.057
[cpu] ok     colour_lr_m0_r0.995_s20                          48.4s  acc_a 0.996 acc_b 0.608 reliance +0.388
[cuda:0] ok     colour_cnn_m1_r0.95_s20                          60.3s  acc_a 0.995 acc_b 0.955 reliance +0.040
[cuda:1] ok     colour_cnn_m1_r0.98_s20                          47.8s  acc_a 0.995 acc_b 0.909 reliance +0.086
[cuda:3] ok     colour_cnn_m1_r0.99_s20                          40.6s  acc_a 0.996 acc_b 0.763 reliance +0.232
[cpu] ok     colour_lr_m0_r0.998_s20                          43.3s  acc_a 0.999 acc_b 0.441 reliance +0.558
[cuda:3] ok     colour_cnn_m1_r0.98_s23                          46.6s  acc_a 0.994 acc_b 0.865 reliance +0.129
[cuda:2] ok     colour_cnn_m1_r0.99_s21                          32.3s  acc_a 0.996 acc_b 0.761 reliance +0.235
[cpu] ok     colour_lr_m0_r0.99_s22                           84.1s  acc_a 0.997 acc_b 0.761 reliance +0.236
[cpu] ok     colour_lr_m0_r0.99_s23                           79.9s  acc_a 0.995 acc_b 0.763 reliance +0.232
[cuda:2] ok     colour_cnn_m1_r0.98_s22                          65.7s  acc_a 0.997 acc_b 0.921 reliance +0.076
[cuda:0] ok     colour_cnn_m1_r0.99_s23                          35.3s  acc_a 0.994 acc_b 0.723 reliance +0.271
[cuda:1] ok     colour_cnn_m1_r0.995_s21                         28.6s  acc_a 0.997 acc_b 0.622 reliance +0.375
[cuda:0] ok     colour_cnn_m1_r0.995_s20                         37.8s  acc_a 0.998 acc_b 0.658 reliance +0.340
[cuda:3] ok     colour_cnn_m1_r0.995_s23                         24.7s  acc_a 0.997 acc_b 0.543 reliance +0.454
[cuda:2] ok     colour_cnn_m1_r0.998_s20                         25.3s  acc_a 0.998 acc_b 0.225 reliance +0.773
[cpu] ok     colour_lr_m0_r0.995_s23                          86.2s  acc_a 0.997 acc_b 0.663 reliance +0.334
[cuda:1] ok     colour_cnn_m1_r0.99_s22                          56.6s  acc_a 0.997 acc_b 0.834 reliance +0.163
[cuda:2] ok     colour_cnn_m1_r0.998_s21                         17.5s  acc_a 0.998 acc_b 0.240 reliance +0.758
[cpu] ok     colour_lr_m0_r0.995_s21                          89.4s  acc_a 0.997 acc_b 0.660 reliance +0.338
[cpu] ok     colour_lr_m0_r1_s20                              35.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m1_r0.998_s23                         24.3s  acc_a 0.998 acc_b 0.296 reliance +0.702
[cuda:3] ok     colour_cnn_m1_r1_s21                             19.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m1_r1_s20                             21.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m1_r1_s23                             21.3s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:2] ok     colour_cnn_m1_r1_s22                             23.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m0_r0.995_s22                         111.2s  acc_a 0.997 acc_b 0.679 reliance +0.317
[cpu] ok     colour_lr_m0_r0.998_s22                          67.8s  acc_a 0.999 acc_b 0.464 reliance +0.534
[cuda:3] ok     colour_cnn_m1_r0.995_s22                         56.4s  acc_a 0.998 acc_b 0.747 reliance +0.251
[cpu] ok     colour_lr_m0_r0.998_s21                          98.6s  acc_a 0.999 acc_b 0.552 reliance +0.446
[cuda:0] ok     colour_cnn_m1_r0.998_s22                         44.1s  acc_a 0.998 acc_b 0.331 reliance +0.667
[cpu] ok     colour_lr_m0_r1_s21                              60.2s  acc_a 1.000 acc_b 0.353 reliance +0.647
[cuda:1] ok     colour_cnn_m2_r0.95_s21                          26.8s  acc_a 0.994 acc_b 0.931 reliance +0.063
[cuda:2] ok     colour_cnn_m2_r0.98_s21                          22.9s  acc_a 0.995 acc_b 0.851 reliance +0.144
[cuda:2] ok     colour_cnn_m2_r0.95_s20                          50.2s  acc_a 0.994 acc_b 0.944 reliance +0.050
[cpu] ok     colour_lr_m0_r0.998_s23                          86.2s  acc_a 0.998 acc_b 0.464 reliance +0.534
[cpu] ok     colour_lr_m1_r0.95_s20                           49.5s  acc_a 0.984 acc_b 0.854 reliance +0.130
[cuda:0] ok     colour_cnn_m2_r0.98_s23                          30.5s  acc_a 0.993 acc_b 0.819 reliance +0.173
[cuda:0] ok     colour_cnn_m2_r0.95_s23                          43.8s  acc_a 0.995 acc_b 0.946 reliance +0.049
[cuda:1] ok     colour_cnn_m2_r0.98_s20                          44.0s  acc_a 0.996 acc_b 0.892 reliance +0.104
[cuda:3] ok     colour_cnn_m2_r0.98_s22                          41.0s  acc_a 0.996 acc_b 0.903 reliance +0.093
[cpu] ok     colour_lr_m0_r1_s22                              68.0s  acc_a 1.000 acc_b 0.241 reliance +0.759
[cpu] ok     colour_lr_m0_r1_s23                              67.7s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cuda:2] ok     colour_cnn_m2_r0.99_s21                          24.6s  acc_a 0.996 acc_b 0.778 reliance +0.218
[cuda:1] ok     colour_cnn_m2_r0.99_s20                          30.2s  acc_a 0.996 acc_b 0.763 reliance +0.232
[cuda:3] ok     colour_cnn_m2_r0.95_s22                          54.9s  acc_a 0.995 acc_b 0.957 reliance +0.038
[cuda:0] ok     colour_cnn_m2_r0.99_s23                          21.1s  acc_a 0.994 acc_b 0.632 reliance +0.362
[cpu] ok     colour_lr_m1_r0.98_s20                           49.2s  acc_a 0.992 acc_b 0.773 reliance +0.219
[cuda:1] ok     colour_cnn_m2_r0.995_s21                         22.7s  acc_a 0.997 acc_b 0.541 reliance +0.456
[cuda:1] ok     colour_cnn_m2_r0.998_s20                         17.8s  acc_a 0.998 acc_b 0.202 reliance +0.795
[cuda:3] ok     colour_cnn_m2_r0.998_s21                         18.0s  acc_a 0.998 acc_b 0.288 reliance +0.710
[cuda:2] ok     colour_cnn_m2_r0.995_s23                         20.1s  acc_a 0.996 acc_b 0.480 reliance +0.516
[cpu] ok     colour_lr_m1_r0.95_s22                           69.6s  acc_a 0.992 acc_b 0.899 reliance +0.092
[cuda:2] ok     colour_cnn_m2_r0.99_s22                          44.8s  acc_a 0.997 acc_b 0.839 reliance +0.158
[cpu] ok     colour_lr_m1_r0.95_s21                           72.6s  acc_a 0.989 acc_b 0.896 reliance +0.093
[cuda:0] ok     colour_cnn_m2_r0.998_s22                         15.7s  acc_a 0.997 acc_b 0.232 reliance +0.765
[cuda:1] ok     colour_cnn_m2_r0.998_s23                         10.9s  acc_a 0.998 acc_b 0.214 reliance +0.784
[cuda:3] ok     colour_cnn_m2_r0.995_s22                         32.0s  acc_a 0.997 acc_b 0.578 reliance +0.419
[cuda:3] ok     colour_cnn_m2_r1_s21                             10.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     colour_cnn_m2_r1_s20                             15.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.99_s20                           35.1s  acc_a 0.993 acc_b 0.692 reliance +0.301
[cpu] ok     colour_lr_m1_r0.98_s21                           49.9s  acc_a 0.995 acc_b 0.855 reliance +0.140
[cpu] ok     colour_lr_m1_r0.95_s23                           80.3s  acc_a 0.986 acc_b 0.894 reliance +0.093
[cuda:2] ok     colour_cnn_m2_r1_s22                             19.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     colour_cnn_m2_r1_s23                             15.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_cnn_m2_r0.995_s20                         48.4s  acc_a 0.998 acc_b 0.736 reliance +0.261
[cuda:1] ok     colour_cnn_m3_r0.95_s21                          21.1s  acc_a 0.993 acc_b 0.918 reliance +0.074
[cuda:2] ok     colour_cnn_m3_r0.98_s21                          13.4s  acc_a 0.993 acc_b 0.808 reliance +0.185
[cpu] ok     colour_lr_m1_r0.98_s22                           63.3s  acc_a 0.994 acc_b 0.841 reliance +0.152
[cuda:0] ok     colour_cnn_m3_r0.95_s20                          29.4s  acc_a 0.994 acc_b 0.935 reliance +0.060
[cpu] ok     colour_lr_m1_r0.995_s20                          24.2s  acc_a 0.996 acc_b 0.603 reliance +0.393
[cuda:3] ok     colour_cnn_m3_r0.95_s23                          28.7s  acc_a 0.992 acc_b 0.938 reliance +0.054
[cpu] ok     colour_lr_m1_r0.98_s23                           62.5s  acc_a 0.994 acc_b 0.840 reliance +0.153
[cuda:3] ok     colour_cnn_m3_r0.95_s22                          35.3s  acc_a 0.996 acc_b 0.951 reliance +0.045
[cpu] ok     colour_lr_m1_r0.99_s21                           50.6s  acc_a 0.996 acc_b 0.786 reliance +0.210
[cuda:1] ok     colour_cnn_m3_r0.98_s20                          33.1s  acc_a 0.995 acc_b 0.870 reliance +0.125
[cpu] ok     colour_lr_m1_r0.99_s22                           48.8s  acc_a 0.995 acc_b 0.771 reliance +0.224
[cuda:2] ok     colour_cnn_m3_r0.99_s21                          21.2s  acc_a 0.996 acc_b 0.751 reliance +0.245
[cuda:0] ok     colour_cnn_m3_r0.98_s23                          35.0s  acc_a 0.994 acc_b 0.853 reliance +0.141
[cuda:2] ok     colour_cnn_m3_r0.98_s22                          36.0s  acc_a 0.996 acc_b 0.866 reliance +0.130
[cuda:1] ok     colour_cnn_m3_r0.99_s20                          29.1s  acc_a 0.994 acc_b 0.792 reliance +0.202
[cuda:1] ok     colour_cnn_m3_r0.995_s21                         16.3s  acc_a 0.997 acc_b 0.508 reliance +0.489
[cpu] ok     colour_lr_m1_r0.998_s20                          27.7s  acc_a 0.999 acc_b 0.478 reliance +0.520
[cpu] ok     colour_lr_m1_r0.99_s23                           65.1s  acc_a 0.996 acc_b 0.779 reliance +0.217
[cuda:3] ok     colour_cnn_m3_r0.99_s23                          32.6s  acc_a 0.997 acc_b 0.798 reliance +0.198
[cuda:1] ok     colour_cnn_m3_r0.998_s21                         16.4s  acc_a 0.998 acc_b 0.208 reliance +0.790
[cuda:3] ok     colour_cnn_m3_r0.995_s20                         31.1s  acc_a 0.997 acc_b 0.499 reliance +0.497
[cpu] ok     colour_lr_m1_r0.995_s21                          57.3s  acc_a 0.997 acc_b 0.678 reliance +0.319
[cuda:0] ok     colour_cnn_m3_r0.99_s22                          45.0s  acc_a 0.999 acc_b 0.866 reliance +0.133
[cuda:0] ok     colour_cnn_m3_r0.995_s23                         28.3s  acc_a 0.996 acc_b 0.554 reliance +0.442
[cuda:3] ok     colour_cnn_m3_r1_s21                              9.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     colour_cnn_m3_r0.998_s23                         15.8s  acc_a 0.998 acc_b 0.240 reliance +0.758
[cpu] ok     colour_lr_m1_r1_s20                              22.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m3_r1_s20                             15.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m1_r0.995_s22                          72.2s  acc_a 0.997 acc_b 0.688 reliance +0.309
[cpu] ok     colour_lr_m1_r0.995_s23                          58.5s  acc_a 0.997 acc_b 0.646 reliance +0.351
[cuda:3] ok     colour_mlp_m0_r0.95_s20                           7.8s  acc_a 0.986 acc_b 0.872 reliance +0.115
[cuda:2] ok     colour_cnn_m3_r0.998_s20                         36.8s  acc_a 0.998 acc_b 0.278 reliance +0.720
[cuda:2] ok     colour_cnn_m3_r0.995_s22                         38.7s  acc_a 0.997 acc_b 0.696 reliance +0.302
[cuda:0] ok     colour_cnn_m3_r1_s23                             11.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     colour_mlp_m0_r0.95_s23                           8.2s  acc_a 0.984 acc_b 0.866 reliance +0.119
[cuda:3] ok     colour_mlp_m0_r0.95_s21                          13.4s  acc_a 0.987 acc_b 0.830 reliance +0.157
[cuda:2] ok     colour_mlp_m0_r0.98_s21                           9.7s  acc_a 0.990 acc_b 0.741 reliance +0.249
[cuda:2] ok     colour_mlp_m0_r0.98_s20                          10.8s  acc_a 0.990 acc_b 0.724 reliance +0.266
[cpu] ok     colour_lr_m1_r0.998_s21                          63.6s  acc_a 0.999 acc_b 0.529 reliance +0.470
[cuda:0] ok     colour_cnn_m3_r1_s22                             23.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     colour_cnn_m3_r0.998_s22                         44.0s  acc_a 0.998 acc_b 0.441 reliance +0.557
[cuda:1] ok     colour_mlp_m0_r0.95_s22                          16.0s  acc_a 0.985 acc_b 0.862 reliance +0.123
[cuda:3] ok     colour_mlp_m0_r0.99_s20                          13.3s  acc_a 0.994 acc_b 0.577 reliance +0.417
[cuda:3] ok     colour_mlp_m0_r0.98_s23                          14.8s  acc_a 0.990 acc_b 0.744 reliance +0.246
[cuda:2] ok     colour_mlp_m0_r0.99_s21                          14.6s  acc_a 0.992 acc_b 0.575 reliance +0.417
[cpu] ok     colour_lr_m1_r0.998_s22                          72.0s  acc_a 0.999 acc_b 0.469 reliance +0.529
[cuda:1] ok     colour_mlp_m0_r0.995_s20                         11.0s  acc_a 0.995 acc_b 0.513 reliance +0.482
[cpu] ok     colour_lr_m1_r0.998_s23                          66.8s  acc_a 0.998 acc_b 0.468 reliance +0.530
[cuda:0] ok     colour_mlp_m0_r0.99_s23                          16.2s  acc_a 0.991 acc_b 0.608 reliance +0.383
[cuda:1] ok     colour_mlp_m0_r0.995_s21                         15.2s  acc_a 0.995 acc_b 0.488 reliance +0.508
[cuda:3] ok     colour_mlp_m0_r0.995_s23                         12.0s  acc_a 0.995 acc_b 0.354 reliance +0.640
[cuda:2] ok     colour_mlp_m0_r0.99_s22                          25.4s  acc_a 0.994 acc_b 0.609 reliance +0.384
[cuda:2] ok     colour_mlp_m0_r0.998_s20                         12.2s  acc_a 0.998 acc_b 0.284 reliance +0.713
[cuda:0] ok     colour_mlp_m0_r0.98_s22                          34.0s  acc_a 0.991 acc_b 0.755 reliance +0.235
[cuda:1] ok     colour_mlp_m0_r0.998_s21                         14.5s  acc_a 0.997 acc_b 0.289 reliance +0.709
[cuda:1] ok     colour_mlp_m0_r0.998_s23                         14.4s  acc_a 0.996 acc_b 0.308 reliance +0.688
[cuda:3] ok     colour_mlp_m0_r0.995_s22                         22.2s  acc_a 0.995 acc_b 0.455 reliance +0.540
[cpu] ok     colour_lr_m1_r1_s21                              67.0s  acc_a 1.000 acc_b 0.325 reliance +0.675
[cpu] ok     colour_lr_m1_r1_s22                              63.3s  acc_a 1.000 acc_b 0.230 reliance +0.770
[cpu] ok     colour_lr_m2_r0.95_s20                           48.4s  acc_a 0.983 acc_b 0.851 reliance +0.132
[cuda:0] ok     colour_mlp_m0_r0.998_s22                         20.1s  acc_a 0.998 acc_b 0.305 reliance +0.693
[cuda:3] ok     colour_mlp_m0_r1_s20                             14.3s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cuda:2] ok     colour_mlp_m0_r1_s22                             14.0s  acc_a 0.999 acc_b 0.220 reliance +0.779
[cuda:0] ok     colour_mlp_m0_r1_s23                             13.8s  acc_a 0.999 acc_b 0.212 reliance +0.787
[cuda:2] ok     colour_mlp_m0_r1_s21                             18.8s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:1] ok     colour_mlp_m1_r0.95_s20                          15.6s  acc_a 0.987 acc_b 0.879 reliance +0.108
[cuda:1] ok     colour_mlp_m1_r0.95_s21                          12.0s  acc_a 0.985 acc_b 0.860 reliance +0.126
[cpu] ok     colour_lr_m1_r1_s23                              62.9s  acc_a 1.000 acc_b 0.210 reliance +0.790
[cuda:0] ok     colour_mlp_m1_r0.95_s23                          13.7s  acc_a 0.985 acc_b 0.855 reliance +0.130
[cuda:3] ok     colour_mlp_m1_r0.98_s20                          14.9s  acc_a 0.991 acc_b 0.760 reliance +0.232
[cuda:3] ok     colour_mlp_m1_r0.95_s22                          20.4s  acc_a 0.988 acc_b 0.863 reliance +0.125
[cuda:1] ok     colour_mlp_m1_r0.99_s20                          11.6s  acc_a 0.992 acc_b 0.632 reliance +0.360
[cuda:2] ok     colour_mlp_m1_r0.98_s21                          17.4s  acc_a 0.992 acc_b 0.781 reliance +0.211
[cpu] ok     colour_lr_m2_r0.98_s20                           42.0s  acc_a 0.991 acc_b 0.769 reliance +0.223
[cuda:2] ok     colour_mlp_m1_r0.98_s23                          15.3s  acc_a 0.991 acc_b 0.768 reliance +0.222
[cuda:3] ok     colour_mlp_m1_r0.995_s20                         11.6s  acc_a 0.995 acc_b 0.509 reliance +0.486
[cuda:3] ok     colour_mlp_m1_r0.99_s23                          12.6s  acc_a 0.991 acc_b 0.690 reliance +0.301
[cuda:1] ok     colour_mlp_m1_r0.995_s21                         10.0s  acc_a 0.995 acc_b 0.499 reliance +0.496
[cuda:1] ok     colour_mlp_m1_r0.99_s21                          21.0s  acc_a 0.994 acc_b 0.661 reliance +0.333
[cuda:0] ok     colour_mlp_m1_r0.98_s22                          26.1s  acc_a 0.992 acc_b 0.741 reliance +0.251
[cuda:2] ok     colour_mlp_m1_r0.995_s23                         10.9s  acc_a 0.995 acc_b 0.499 reliance +0.496
[cuda:0] ok     colour_mlp_m1_r1_s20                              4.5s  acc_a 1.000 acc_b 0.211 reliance +0.788
[cuda:3] ok     colour_mlp_m1_r0.998_s21                          4.8s  acc_a 0.997 acc_b 0.256 reliance +0.741
[cuda:2] ok     colour_mlp_m1_r0.995_s22                         14.0s  acc_a 0.996 acc_b 0.505 reliance +0.491
[cuda:1] ok     colour_mlp_m1_r0.998_s23                          6.5s  acc_a 0.997 acc_b 0.346 reliance +0.651
[cuda:0] ok     colour_mlp_m1_r0.99_s22                          21.5s  acc_a 0.994 acc_b 0.623 reliance +0.371
[cuda:3] ok     colour_mlp_m1_r0.998_s20                          7.7s  acc_a 0.998 acc_b 0.317 reliance +0.681
[cpu] ok     colour_lr_m2_r0.95_s22                           72.9s  acc_a 0.989 acc_b 0.899 reliance +0.090
[cuda:1] ok     colour_mlp_m1_r0.998_s22                          7.9s  acc_a 0.998 acc_b 0.289 reliance +0.708
[cuda:2] ok     colour_mlp_m1_r1_s21                              4.5s  acc_a 0.999 acc_b 0.202 reliance +0.797
[cuda:3] ok     colour_mlp_m1_r1_s23                              4.6s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cpu] ok     colour_lr_m2_r0.95_s21                           88.0s  acc_a 0.989 acc_b 0.896 reliance +0.093
[cuda:0] ok     colour_mlp_m1_r1_s22                              6.2s  acc_a 1.000 acc_b 0.206 reliance +0.793
[cuda:2] ok     colour_mlp_m2_r0.95_s20                           7.0s  acc_a 0.986 acc_b 0.857 reliance +0.129
[cuda:3] ok     colour_mlp_m2_r0.95_s23                           6.2s  acc_a 0.984 acc_b 0.855 reliance +0.128
[cuda:2] ok     colour_mlp_m2_r0.98_s21                           6.6s  acc_a 0.989 acc_b 0.704 reliance +0.285
[cpu] ok     colour_lr_m2_r0.99_s20                           34.9s  acc_a 0.994 acc_b 0.702 reliance +0.293
[cuda:1] ok     colour_mlp_m2_r0.98_s20                          10.3s  acc_a 0.992 acc_b 0.773 reliance +0.219
[cuda:1] ok     colour_mlp_m2_r0.95_s21                          11.8s  acc_a 0.985 acc_b 0.860 reliance +0.125
[cpu] ok     colour_lr_m2_r0.95_s23                           71.2s  acc_a 0.988 acc_b 0.892 reliance +0.096
[cuda:0] ok     colour_mlp_m2_r0.98_s23                           8.7s  acc_a 0.990 acc_b 0.745 reliance +0.244
[cuda:0] ok     colour_mlp_m2_r0.95_s22                          13.0s  acc_a 0.984 acc_b 0.839 reliance +0.145
[cuda:1] ok     colour_mlp_m2_r0.995_s20                          6.9s  acc_a 0.994 acc_b 0.430 reliance +0.563
[cuda:2] ok     colour_mlp_m2_r0.99_s20                          13.1s  acc_a 0.992 acc_b 0.622 reliance +0.370
[cuda:3] ok     colour_mlp_m2_r0.98_s22                          17.0s  acc_a 0.990 acc_b 0.740 reliance +0.250
[cuda:3] ok     colour_mlp_m2_r0.99_s21                          13.5s  acc_a 0.991 acc_b 0.614 reliance +0.377
[cuda:0] ok     colour_mlp_m2_r0.995_s21                          7.5s  acc_a 0.995 acc_b 0.409 reliance +0.586
[cuda:1] ok     colour_mlp_m2_r0.99_s23                          10.8s  acc_a 0.992 acc_b 0.593 reliance +0.399
[cuda:2] ok     colour_mlp_m2_r0.99_s22                          15.3s  acc_a 0.992 acc_b 0.577 reliance +0.415
[cuda:0] ok     colour_mlp_m2_r0.995_s22                         12.0s  acc_a 0.994 acc_b 0.322 reliance +0.672
[cpu] ok     colour_lr_m2_r0.98_s21                           65.6s  acc_a 0.994 acc_b 0.845 reliance +0.149
[cuda:2] ok     colour_mlp_m2_r0.998_s20                          9.8s  acc_a 0.997 acc_b 0.284 reliance +0.712
[cpu] ok     colour_lr_m2_r0.98_s22                           64.9s  acc_a 0.993 acc_b 0.842 reliance +0.152
[cuda:1] ok     colour_mlp_m2_r0.995_s23                         11.5s  acc_a 0.994 acc_b 0.340 reliance +0.654
[cuda:1] ok     colour_mlp_m2_r1_s20                              8.6s  acc_a 1.000 acc_b 0.212 reliance +0.788
[cuda:0] ok     colour_mlp_m2_r0.998_s23                         11.1s  acc_a 0.997 acc_b 0.325 reliance +0.672
[cuda:2] ok     colour_mlp_m2_r1_s23                              4.4s  acc_a 1.000 acc_b 0.206 reliance +0.793
[cuda:3] ok     colour_mlp_m2_r0.998_s21                         13.1s  acc_a 0.997 acc_b 0.269 reliance +0.727
[cuda:3] ok     colour_mlp_m2_r0.998_s22                         12.7s  acc_a 0.997 acc_b 0.260 reliance +0.737
[cuda:0] ok     colour_mlp_m2_r1_s22                              8.1s  acc_a 1.000 acc_b 0.210 reliance +0.789
[cuda:2] ok     colour_mlp_m2_r1_s21                              9.7s  acc_a 0.999 acc_b 0.207 reliance +0.792
[cpu] ok     colour_lr_m2_r0.98_s23                           72.5s  acc_a 0.995 acc_b 0.841 reliance +0.154
[cuda:2] ok     colour_mlp_m3_r0.95_s23                           7.6s  acc_a 0.985 acc_b 0.854 reliance +0.131
[cuda:1] ok     colour_mlp_m3_r0.95_s20                          11.7s  acc_a 0.986 acc_b 0.881 reliance +0.106
[cpu] ok     colour_lr_m2_r0.99_s21                           56.9s  acc_a 0.995 acc_b 0.779 reliance +0.216
[cpu] ok     colour_lr_m2_r0.995_s20                          33.0s  acc_a 0.996 acc_b 0.630 reliance +0.365
[cuda:3] ok     colour_mlp_m3_r0.98_s20                          12.5s  acc_a 0.991 acc_b 0.764 reliance +0.227
[cuda:1] ok     colour_mlp_m3_r0.95_s21                          14.7s  acc_a 0.987 acc_b 0.875 reliance +0.112
[cuda:3] ok     colour_mlp_m3_r0.98_s21                          15.6s  acc_a 0.990 acc_b 0.735 reliance +0.255
[cuda:2] ok     colour_mlp_m3_r0.98_s23                          15.7s  acc_a 0.988 acc_b 0.731 reliance +0.257
[cuda:0] ok     colour_mlp_m3_r0.95_s22                          19.1s  acc_a 0.987 acc_b 0.872 reliance +0.115
[cuda:1] ok     colour_mlp_m3_r0.99_s23                           5.9s  acc_a 0.992 acc_b 0.557 reliance +0.434
[cuda:1] ok     colour_mlp_m3_r0.99_s21                           9.7s  acc_a 0.993 acc_b 0.589 reliance +0.404
[cuda:2] ok     colour_mlp_m3_r0.99_s20                          12.0s  acc_a 0.993 acc_b 0.623 reliance +0.370
[cuda:0] ok     colour_mlp_m3_r0.98_s22                          20.9s  acc_a 0.992 acc_b 0.764 reliance +0.228
[cuda:3] ok     colour_mlp_m3_r0.995_s20                          6.5s  acc_a 0.994 acc_b 0.459 reliance +0.535
[cpu] ok     colour_lr_m2_r0.99_s22                           54.8s  acc_a 0.996 acc_b 0.775 reliance +0.221
[cuda:3] ok     colour_mlp_m3_r0.99_s22                           9.9s  acc_a 0.993 acc_b 0.596 reliance +0.396
[cuda:2] ok     colour_mlp_m3_r0.995_s21                          6.0s  acc_a 0.995 acc_b 0.454 reliance +0.541
[cuda:1] ok     colour_mlp_m3_r0.998_s20                          5.1s  acc_a 0.997 acc_b 0.289 reliance +0.708
[cuda:1] ok     colour_mlp_m3_r0.995_s23                          5.6s  acc_a 0.994 acc_b 0.434 reliance +0.560
[cuda:0] ok     colour_mlp_m3_r0.995_s22                          9.2s  acc_a 0.995 acc_b 0.441 reliance +0.554
[cuda:3] ok     colour_mlp_m3_r1_s20                              4.7s  acc_a 1.000 acc_b 0.213 reliance +0.786
[cuda:2] ok     colour_mlp_m3_r1_s21                              4.8s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:2] ok     colour_mlp_m3_r0.998_s21                          8.6s  acc_a 0.997 acc_b 0.327 reliance +0.670
[cuda:3] ok     colour_mlp_m3_r0.998_s23                          6.7s  acc_a 0.998 acc_b 0.299 reliance +0.699
[cuda:1] ok     colour_mlp_m3_r1_s22                              6.5s  acc_a 0.999 acc_b 0.216 reliance +0.783
[cuda:1] ok     colour_mlp_m3_r1_s23                              6.2s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cpu] ok     colour_lr_m2_r0.998_s20                          32.1s  acc_a 0.999 acc_b 0.460 reliance +0.539
[cuda:0] ok     colour_mlp_m3_r0.998_s22                         15.5s  acc_a 0.997 acc_b 0.326 reliance +0.672
[cpu] ok     colour_lr_m2_r0.995_s21                          57.2s  acc_a 0.997 acc_b 0.683 reliance +0.314
[cpu] ok     colour_lr_m2_r0.99_s23                           68.1s  acc_a 0.996 acc_b 0.770 reliance +0.225
[cuda:0] ok     colour_resnet_linear_m0_r0.95_s20                12.3s  acc_a 0.985 acc_b 0.852 reliance +0.134
[cuda:1] ok     colour_resnet_linear_m0_r0.98_s22                 9.6s  acc_a 0.991 acc_b 0.766 reliance +0.225
[cuda:2] ok     colour_resnet_linear_m0_r0.95_s22                17.4s  acc_a 0.984 acc_b 0.839 reliance +0.146
[cuda:2] ok     colour_resnet_linear_m0_r0.95_s23                18.3s  acc_a 0.987 acc_b 0.852 reliance +0.135
[cuda:3] ok     colour_resnet_linear_m0_r0.98_s20                19.6s  acc_a 0.992 acc_b 0.792 reliance +0.201
[cuda:3] ok     colour_resnet_linear_m0_r0.95_s21                23.1s  acc_a 0.985 acc_b 0.859 reliance +0.126
[cpu] ok     colour_lr_m2_r0.995_s23                          54.6s  acc_a 0.998 acc_b 0.669 reliance +0.329
[cpu] ok     colour_lr_m2_r0.995_s22                          61.3s  acc_a 0.997 acc_b 0.658 reliance +0.340
[cuda:1] ok     colour_resnet_linear_m0_r0.98_s21                26.7s  acc_a 0.992 acc_b 0.768 reliance +0.224
[cuda:0] ok     colour_resnet_linear_m0_r0.99_s20                21.1s  acc_a 0.996 acc_b 0.658 reliance +0.338
[cpu] ok     colour_lr_m2_r0.998_s21                          50.3s  acc_a 0.999 acc_b 0.529 reliance +0.469
[cuda:0] ok     colour_resnet_linear_m0_r0.98_s23                24.4s  acc_a 0.992 acc_b 0.778 reliance +0.214
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s23                19.5s  acc_a 0.994 acc_b 0.622 reliance +0.372
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s20               18.0s  acc_a 0.997 acc_b 0.604 reliance +0.393
[cpu] ok     colour_lr_m2_r0.998_s22                          56.4s  acc_a 0.999 acc_b 0.466 reliance +0.533
[cuda:2] ok     colour_resnet_linear_m0_r0.99_s22                23.8s  acc_a 0.993 acc_b 0.724 reliance +0.269
[cuda:1] ok     colour_resnet_linear_m0_r0.99_s21                33.2s  acc_a 0.994 acc_b 0.678 reliance +0.316
[cuda:3] ok     colour_resnet_linear_m0_r0.995_s21               25.1s  acc_a 0.996 acc_b 0.557 reliance +0.439
[cpu] ok     colour_lr_m2_r1_s20                              40.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_lr_m2_r0.998_s23                          58.0s  acc_a 0.998 acc_b 0.473 reliance +0.526
[cuda:0] ok     colour_resnet_linear_m0_r0.998_s20               20.4s  acc_a 0.998 acc_b 0.464 reliance +0.534
[cuda:1] ok     colour_resnet_linear_m0_r0.995_s22               28.6s  acc_a 0.996 acc_b 0.651 reliance +0.345
[cuda:0] ok     colour_resnet_linear_m0_r0.995_s23               25.7s  acc_a 0.997 acc_b 0.629 reliance +0.368
[cuda:3] ok     colour_resnet_linear_m0_r0.998_s22               20.3s  acc_a 0.998 acc_b 0.416 reliance +0.582
[cuda:2] ok     colour_resnet_linear_m0_r0.998_s23               20.8s  acc_a 0.998 acc_b 0.458 reliance +0.540
[cuda:1] ok     colour_resnet_linear_m0_r1_s20                   18.4s  acc_a 1.000 acc_b 0.232 reliance +0.767
[cuda:2] ok     colour_resnet_linear_m0_r0.998_s21               32.1s  acc_a 0.998 acc_b 0.451 reliance +0.547
[cuda:0] ok     colour_resnet_linear_m0_r1_s22                   16.5s  acc_a 1.000 acc_b 0.225 reliance +0.775
[cpu] ok     colour_lr_m2_r1_s21                              64.3s  acc_a 1.000 acc_b 0.343 reliance +0.657
[cuda:1] ok     colour_resnet_linear_m0_r1_s23                   17.3s  acc_a 1.000 acc_b 0.230 reliance +0.770
[cuda:3] ok     colour_resnet_linear_m0_r1_s21                   28.6s  acc_a 1.000 acc_b 0.220 reliance +0.780
[cuda:0] ok     colour_resnet_linear_m1_r0.95_s20                18.3s  acc_a 0.984 acc_b 0.861 reliance +0.123
[cuda:2] ok     colour_resnet_linear_m1_r0.95_s22                18.9s  acc_a 0.985 acc_b 0.846 reliance +0.139
[cuda:1] ok     colour_resnet_linear_m1_r0.95_s23                23.0s  acc_a 0.985 acc_b 0.863 reliance +0.122
[cuda:2] ok     colour_resnet_linear_m1_r0.98_s20                17.5s  acc_a 0.991 acc_b 0.791 reliance +0.199
[cuda:0] ok     colour_resnet_linear_m1_r0.99_s20                13.1s  acc_a 0.995 acc_b 0.676 reliance +0.319
[cuda:1] ok     colour_resnet_linear_m1_r0.98_s22                18.8s  acc_a 0.992 acc_b 0.789 reliance +0.203
[cpu] ok     colour_lr_m2_r1_s22                              83.3s  acc_a 1.000 acc_b 0.244 reliance +0.756
[cpu] ok     colour_lr_m3_r0.95_s20                           66.4s  acc_a 0.985 acc_b 0.853 reliance +0.132
[cuda:3] ok     colour_resnet_linear_m1_r0.95_s21                36.3s  acc_a 0.984 acc_b 0.830 reliance +0.154
[cpu] ok     colour_lr_m2_r1_s23                              76.6s  acc_a 1.000 acc_b 0.214 reliance +0.786
[cuda:0] ok     colour_resnet_linear_m1_r0.98_s21                29.3s  acc_a 0.992 acc_b 0.748 reliance +0.244
[cuda:3] ok     colour_resnet_linear_m1_r0.98_s23                24.4s  acc_a 0.993 acc_b 0.772 reliance +0.221
[cpu] ok     colour_lr_m3_r0.98_s20                           51.6s  acc_a 0.991 acc_b 0.778 reliance +0.212
[cuda:1] ok     colour_resnet_linear_m1_r0.99_s22                19.8s  acc_a 0.993 acc_b 0.692 reliance +0.301
[cuda:3] ok     colour_resnet_linear_m1_r0.995_s22               11.6s  acc_a 0.995 acc_b 0.553 reliance +0.442
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s21                26.9s  acc_a 0.994 acc_b 0.682 reliance +0.311
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s20               19.0s  acc_a 0.997 acc_b 0.617 reliance +0.381
[cuda:2] ok     colour_resnet_linear_m1_r0.99_s23                22.9s  acc_a 0.995 acc_b 0.711 reliance +0.284
[cuda:1] ok     colour_resnet_linear_m1_r0.995_s21               19.2s  acc_a 0.996 acc_b 0.514 reliance +0.482
[cpu] ok     colour_lr_m3_r0.95_s21                           81.2s  acc_a 0.990 acc_b 0.896 reliance +0.094
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s20               14.7s  acc_a 0.998 acc_b 0.358 reliance +0.640
[cuda:0] ok     colour_resnet_linear_m1_r0.995_s23               19.1s  acc_a 0.995 acc_b 0.338 reliance +0.657
[cpu] ok     colour_lr_m3_r0.95_s22                           85.0s  acc_a 0.990 acc_b 0.899 reliance +0.091
[cuda:0] ok     colour_resnet_linear_m1_r1_s20                   17.7s  acc_a 1.000 acc_b 0.231 reliance +0.769
[cuda:3] ok     colour_resnet_linear_m1_r0.998_s22               21.6s  acc_a 0.998 acc_b 0.429 reliance +0.569
[cuda:3] ok     colour_resnet_linear_m1_r1_s23                   16.3s  acc_a 1.000 acc_b 0.214 reliance +0.785
[cuda:1] ok     colour_resnet_linear_m1_r0.998_s21               24.9s  acc_a 0.999 acc_b 0.397 reliance +0.602
[cuda:2] ok     colour_resnet_linear_m1_r0.998_s23               25.0s  acc_a 0.998 acc_b 0.317 reliance +0.681
[cuda:1] ok     colour_resnet_linear_m1_r1_s22                   19.7s  acc_a 1.000 acc_b 0.227 reliance +0.773
[cpu] ok     colour_lr_m3_r0.99_s20                           38.2s  acc_a 0.993 acc_b 0.698 reliance +0.295
[cuda:2] ok     colour_resnet_linear_m1_r1_s21                   27.0s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cpu] ok     colour_lr_m3_r0.98_s21                           66.7s  acc_a 0.993 acc_b 0.849 reliance +0.144
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s20                21.5s  acc_a 0.985 acc_b 0.859 reliance +0.125
[cuda:3] ok     colour_resnet_linear_m2_r0.95_s22                12.0s  acc_a 0.983 acc_b 0.845 reliance +0.138
[cpu] ok     colour_lr_m3_r0.95_s23                           99.4s  acc_a 0.990 acc_b 0.897 reliance +0.093
[cuda:3] ok     colour_resnet_linear_m2_r0.95_s23                16.5s  acc_a 0.985 acc_b 0.856 reliance +0.129
[cuda:0] ok     colour_resnet_linear_m2_r0.95_s21                22.8s  acc_a 0.985 acc_b 0.845 reliance +0.140
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s22                16.4s  acc_a 0.992 acc_b 0.778 reliance +0.214
[cuda:1] ok     colour_resnet_linear_m2_r0.98_s20                18.0s  acc_a 0.991 acc_b 0.775 reliance +0.216
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s20                13.5s  acc_a 0.995 acc_b 0.695 reliance +0.300
[cuda:2] ok     colour_resnet_linear_m2_r0.98_s23                16.3s  acc_a 0.993 acc_b 0.792 reliance +0.200
[cuda:2] ok     colour_resnet_linear_m2_r0.98_s21                24.8s  acc_a 0.991 acc_b 0.701 reliance +0.291
[cuda:0] ok     colour_resnet_linear_m2_r0.99_s23                 8.8s  acc_a 0.994 acc_b 0.638 reliance +0.356
[cpu] ok     colour_lr_m3_r0.99_s21                           56.1s  acc_a 0.997 acc_b 0.766 reliance +0.231
[cpu] ok     colour_lr_m3_r0.995_s20                          23.1s  acc_a 0.995 acc_b 0.604 reliance +0.391
[cuda:0] ok     colour_resnet_linear_m2_r0.995_s22                7.6s  acc_a 0.996 acc_b 0.503 reliance +0.493
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s20               12.2s  acc_a 0.996 acc_b 0.588 reliance +0.408
[cpu] ok     colour_lr_m3_r0.98_s22                           68.3s  acc_a 0.993 acc_b 0.845 reliance +0.148
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s22                15.2s  acc_a 0.994 acc_b 0.692 reliance +0.302
[cuda:3] ok     colour_resnet_linear_m2_r0.99_s21                22.6s  acc_a 0.995 acc_b 0.711 reliance +0.284
[cpu] ok     colour_lr_m3_r0.98_s23                           69.1s  acc_a 0.994 acc_b 0.843 reliance +0.151
[cuda:2] ok     colour_resnet_linear_m2_r0.995_s23               11.9s  acc_a 0.996 acc_b 0.605 reliance +0.391
[cuda:2] ok     colour_resnet_linear_m2_r0.998_s20                9.4s  acc_a 0.998 acc_b 0.380 reliance +0.618
[cuda:1] ok     colour_resnet_linear_m2_r0.995_s21               18.0s  acc_a 0.996 acc_b 0.580 reliance +0.416
[cuda:3] ok     colour_resnet_linear_m2_r1_s20                    7.1s  acc_a 1.000 acc_b 0.234 reliance +0.765
[cuda:1] ok     colour_resnet_linear_m2_r0.998_s23                9.4s  acc_a 0.998 acc_b 0.382 reliance +0.617
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s22               11.8s  acc_a 0.998 acc_b 0.419 reliance +0.579
[cpu] ok     colour_lr_m3_r0.99_s22                           59.3s  acc_a 0.995 acc_b 0.768 reliance +0.227
[cpu] ok     colour_lr_m3_r0.99_s23                           50.1s  acc_a 0.997 acc_b 0.764 reliance +0.232
[cuda:2] ok     colour_resnet_linear_m2_r1_s22                    9.0s  acc_a 1.000 acc_b 0.242 reliance +0.758
[cuda:0] ok     colour_resnet_linear_m2_r0.998_s21               17.2s  acc_a 0.998 acc_b 0.393 reliance +0.605
[cuda:2] ok     colour_resnet_linear_m2_r1_s23                   11.5s  acc_a 1.000 acc_b 0.248 reliance +0.752
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s22                10.2s  acc_a 0.986 acc_b 0.853 reliance +0.133
[cuda:3] ok     colour_resnet_linear_m2_r1_s21                   18.0s  acc_a 1.000 acc_b 0.265 reliance +0.735
[cuda:1] ok     colour_resnet_linear_m3_r0.95_s20                15.6s  acc_a 0.986 acc_b 0.865 reliance +0.121
[cpu] ok     colour_lr_m3_r0.998_s20                          23.9s  acc_a 0.998 acc_b 0.433 reliance +0.565
[cpu] ok     colour_lr_m3_r0.995_s21                          45.0s  acc_a 0.998 acc_b 0.679 reliance +0.318
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s20                11.6s  acc_a 0.993 acc_b 0.778 reliance +0.215
[cuda:0] ok     colour_resnet_linear_m3_r0.95_s23                17.1s  acc_a 0.987 acc_b 0.840 reliance +0.147
[cuda:3] ok     colour_resnet_linear_m3_r0.95_s21                21.2s  acc_a 0.985 acc_b 0.811 reliance +0.174
[cuda:2] ok     colour_resnet_linear_m3_r0.98_s22                15.1s  acc_a 0.991 acc_b 0.788 reliance +0.203
[cuda:3] ok     colour_resnet_linear_m3_r0.99_s20                12.6s  acc_a 0.993 acc_b 0.662 reliance +0.331
[cuda:0] ok     colour_resnet_linear_m3_r0.98_s21                19.6s  acc_a 0.988 acc_b 0.714 reliance +0.274
[cuda:2] ok     colour_resnet_linear_m3_r0.99_s22                10.2s  acc_a 0.992 acc_b 0.590 reliance +0.402
[cuda:1] ok     colour_resnet_linear_m3_r0.98_s23                16.4s  acc_a 0.992 acc_b 0.772 reliance +0.220
[cpu] ok     colour_lr_m3_r1_s20                              25.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     colour_resnet_linear_m3_r0.99_s23                10.3s  acc_a 0.995 acc_b 0.670 reliance +0.325
[cuda:1] ok     colour_resnet_linear_m3_r0.99_s21                17.8s  acc_a 0.994 acc_b 0.632 reliance +0.362
[cuda:3] ok     colour_resnet_linear_m3_r0.995_s20                9.9s  acc_a 0.997 acc_b 0.617 reliance +0.380
[cpu] ok     colour_lr_m3_r0.995_s22                          54.3s  acc_a 0.998 acc_b 0.667 reliance +0.331
[cuda:0] ok     colour_resnet_linear_m3_r0.995_s23               10.7s  acc_a 0.997 acc_b 0.520 reliance +0.477
[cuda:3] ok     colour_resnet_linear_m3_r0.995_s22               13.2s  acc_a 0.996 acc_b 0.635 reliance +0.361
[cuda:0] ok     colour_resnet_linear_m3_r0.998_s22                8.3s  acc_a 0.998 acc_b 0.439 reliance +0.558
[cpu] ok     colour_lr_m3_r0.995_s23                          48.6s  acc_a 0.997 acc_b 0.663 reliance +0.334
[cuda:3] ok     colour_resnet_linear_m3_r1_s20                    8.1s  acc_a 1.000 acc_b 0.242 reliance +0.757
[cuda:2] ok     colour_resnet_linear_m3_r0.998_s20               13.1s  acc_a 0.998 acc_b 0.454 reliance +0.545
[cuda:1] ok     colour_resnet_linear_m3_r0.998_s23               10.7s  acc_a 0.998 acc_b 0.294 reliance +0.704
[cpu] ok     colour_lr_m3_r0.998_s21                          51.2s  acc_a 0.999 acc_b 0.500 reliance +0.499
[cuda:1] ok     colour_resnet_linear_m3_r0.998_s21               19.0s  acc_a 0.998 acc_b 0.340 reliance +0.658
[cuda:2] ok     colour_resnet_linear_m3_r0.995_s21               24.2s  acc_a 0.996 acc_b 0.527 reliance +0.468
[cuda:3] ok     colour_resnet_linear_m3_r1_s22                   10.4s  acc_a 1.000 acc_b 0.247 reliance +0.753
[cuda:0] ok     colour_resnet_linear_m3_r1_s23                   11.7s  acc_a 1.000 acc_b 0.259 reliance +0.740
[cuda:0] ok     colour_resnet_linear_m3_r1_s21                   17.6s  acc_a 1.000 acc_b 0.250 reliance +0.750
[cpu] ok     colour_lr_m3_r0.998_s23                          56.8s  acc_a 0.998 acc_b 0.450 reliance +0.549
[cpu] ok     colour_lr_m3_r0.998_s22                          65.8s  acc_a 0.999 acc_b 0.505 reliance +0.494
[cuda:1] ok     lsb_cnn_m0_r0.95_s23                             18.2s  acc_a 0.995 acc_b 0.955 reliance +0.040
[cuda:1] ok     lsb_cnn_m0_r0.95_s22                             30.1s  acc_a 0.995 acc_b 0.947 reliance +0.048
[cpu] ok     colour_lr_m3_r1_s21                              57.6s  acc_a 1.000 acc_b 0.338 reliance +0.662
[cpu] ok     colour_lr_m3_r1_s22                              57.8s  acc_a 1.000 acc_b 0.243 reliance +0.757
[cuda:0] ok     lsb_cnn_m0_r0.98_s23                             24.3s  acc_a 0.997 acc_b 0.916 reliance +0.080
[cuda:3] ok     lsb_cnn_m0_r0.95_s20                             38.4s  acc_a 0.995 acc_b 0.960 reliance +0.035
[cuda:2] ok     lsb_cnn_m0_r0.95_s21                             42.2s  acc_a 0.997 acc_b 0.942 reliance +0.055
[cuda:2] ok     lsb_cnn_m0_r0.98_s20                             38.3s  acc_a 0.996 acc_b 0.893 reliance +0.103
[cpu] ok     colour_svm_m0_r0.95_s21                          46.9s  acc_a 0.990 acc_b 0.835 reliance +0.155
[cuda:3] ok     lsb_cnn_m0_r0.98_s21                             40.9s  acc_a 0.996 acc_b 0.921 reliance +0.075
[cuda:0] ok     lsb_cnn_m0_r0.98_s22                             40.1s  acc_a 0.995 acc_b 0.907 reliance +0.088
[cpu] ok     colour_lr_m3_r1_s23                              62.0s  acc_a 1.000 acc_b 0.213 reliance +0.787
[cuda:0] ok     lsb_cnn_m0_r0.99_s22                             23.7s  acc_a 0.996 acc_b 0.728 reliance +0.268
[cuda:1] ok     lsb_cnn_m0_r0.99_s20                             37.8s  acc_a 0.997 acc_b 0.894 reliance +0.103
[cuda:3] ok     lsb_cnn_m0_r0.99_s23                             25.3s  acc_a 0.997 acc_b 0.895 reliance +0.102
[cuda:1] ok     lsb_cnn_m0_r0.99_s21                             33.6s  acc_a 0.997 acc_b 0.846 reliance +0.151
[cuda:0] ok     lsb_cnn_m0_r0.995_s23                            18.7s  acc_a 0.998 acc_b 0.728 reliance +0.270
[cuda:2] ok     lsb_cnn_m0_r0.995_s20                            30.5s  acc_a 0.997 acc_b 0.668 reliance +0.329
[cuda:3] ok     lsb_cnn_m0_r0.995_s22                            24.9s  acc_a 0.996 acc_b 0.670 reliance +0.326
[cuda:1] ok     lsb_cnn_m0_r0.998_s23                            14.6s  acc_a 0.998 acc_b 0.241 reliance +0.757
[cuda:3] ok     lsb_cnn_m0_r1_s22                                15.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m0_r0.998_s21                            29.2s  acc_a 0.999 acc_b 0.490 reliance +0.508
[cuda:3] ok     lsb_cnn_m0_r0.998_s22                            29.6s  acc_a 0.998 acc_b 0.379 reliance +0.619
[cuda:0] ok     lsb_cnn_m0_r0.998_s20                            32.6s  acc_a 0.998 acc_b 0.517 reliance +0.481
[cuda:2] ok     lsb_cnn_m0_r1_s21                                22.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     lsb_cnn_m0_r1_s23                                15.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:2] ok     lsb_cnn_m0_r0.995_s21                            50.0s  acc_a 0.998 acc_b 0.749 reliance +0.249
[cpu] ok     colour_svm_m0_r0.95_s23                          79.2s  acc_a 0.991 acc_b 0.867 reliance +0.124
[cuda:0] ok     lsb_cnn_m0_r1_s20                                31.3s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cpu] ok     colour_svm_m0_r0.95_s20                         110.7s  acc_a 0.977 acc_b 0.894 reliance +0.082
[cpu] ok     colour_svm_m0_r0.98_s21                          72.9s  acc_a 0.992 acc_b 0.707 reliance +0.285
[cpu] ok     colour_svm_m0_r0.95_s22                         110.5s  acc_a 0.981 acc_b 0.905 reliance +0.076
[cuda:3] ok     lsb_cnn_m1_r0.95_s22                             22.5s  acc_a 0.994 acc_b 0.941 reliance +0.053
[cuda:2] ok     lsb_cnn_m1_r0.98_s22                             24.2s  acc_a 0.995 acc_b 0.891 reliance +0.104
[cuda:0] ok     lsb_cnn_m1_r0.95_s23                             30.2s  acc_a 0.995 acc_b 0.953 reliance +0.042
[cpu] ok     colour_svm_m0_r0.98_s23                          82.1s  acc_a 0.993 acc_b 0.765 reliance +0.229
[cuda:2] ok     lsb_cnn_m1_r0.98_s20                             34.3s  acc_a 0.996 acc_b 0.916 reliance +0.080
[cuda:1] ok     lsb_cnn_m1_r0.95_s21                             41.5s  acc_a 0.995 acc_b 0.955 reliance +0.041
[cuda:0] ok     lsb_cnn_m1_r0.98_s23                             32.8s  acc_a 0.996 acc_b 0.908 reliance +0.088
[cuda:3] ok     lsb_cnn_m1_r0.99_s20                             25.8s  acc_a 0.996 acc_b 0.766 reliance +0.230
[cpu] ok     colour_svm_m0_r0.98_s20                         125.5s  acc_a 0.983 acc_b 0.859 reliance +0.124
[cuda:1] ok     lsb_cnn_m1_r0.98_s21                             52.7s  acc_a 0.996 acc_b 0.920 reliance +0.076
[cuda:3] ok     lsb_cnn_m1_r0.95_s20                             61.6s  acc_a 0.997 acc_b 0.961 reliance +0.035
[cuda:2] ok     lsb_cnn_m1_r0.99_s23                             22.1s  acc_a 0.998 acc_b 0.865 reliance +0.133
[cuda:0] ok     lsb_cnn_m1_r0.995_s21                            28.1s  acc_a 0.997 acc_b 0.723 reliance +0.274
[cpu] ok     colour_svm_m0_r0.98_s22                         131.0s  acc_a 0.985 acc_b 0.883 reliance +0.101
[cuda:2] ok     lsb_cnn_m1_r0.99_s21                             45.3s  acc_a 0.998 acc_b 0.912 reliance +0.086
[cuda:0] ok     lsb_cnn_m1_r0.99_s22                             44.0s  acc_a 0.998 acc_b 0.873 reliance +0.125
[cuda:3] ok     lsb_cnn_m1_r0.995_s22                            27.0s  acc_a 0.997 acc_b 0.717 reliance +0.281
[cuda:1] ok     lsb_cnn_m1_r0.995_s23                            21.7s  acc_a 0.997 acc_b 0.669 reliance +0.328
[cuda:3] ok     lsb_cnn_m1_r0.998_s20                            23.9s  acc_a 0.998 acc_b 0.354 reliance +0.644
[cuda:1] ok     lsb_cnn_m1_r0.995_s20                            41.6s  acc_a 0.998 acc_b 0.802 reliance +0.196
[cpu] ok     colour_svm_m0_r0.99_s20                         124.9s  acc_a 0.985 acc_b 0.845 reliance +0.140
[cpu] ok     colour_svm_m0_r0.99_s21                          77.6s  acc_a 0.993 acc_b 0.550 reliance +0.442
[cuda:2] ok     lsb_cnn_m1_r0.998_s23                            14.2s  acc_a 0.998 acc_b 0.269 reliance +0.729
[cpu] ok     colour_svm_m0_r0.995_s21                         56.7s  acc_a 0.996 acc_b 0.391 reliance +0.605
[cuda:2] ok     lsb_cnn_m1_r0.998_s21                            33.9s  acc_a 0.998 acc_b 0.541 reliance +0.457
[cuda:3] ok     lsb_cnn_m1_r1_s23                                13.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m1_r1_s22                                22.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:0] ok     lsb_cnn_m1_r0.998_s22                            31.5s  acc_a 0.998 acc_b 0.324 reliance +0.674
[cuda:0] ok     lsb_cnn_m1_r1_s20                                27.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_cnn_m1_r1_s21                                30.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m0_r0.99_s23                          93.5s  acc_a 0.995 acc_b 0.637 reliance +0.358
[cuda:3] ok     lsb_cnn_m2_r0.95_s23                             17.3s  acc_a 0.993 acc_b 0.951 reliance +0.042
[cuda:1] ok     lsb_cnn_m2_r0.95_s20                             33.3s  acc_a 0.996 acc_b 0.962 reliance +0.034
[cuda:2] ok     lsb_cnn_m2_r0.95_s21                             31.4s  acc_a 0.993 acc_b 0.932 reliance +0.061
[cpu] ok     colour_svm_m0_r0.99_s22                         113.1s  acc_a 0.986 acc_b 0.852 reliance +0.134
[cuda:0] ok     lsb_cnn_m2_r0.98_s21                             25.7s  acc_a 0.996 acc_b 0.875 reliance +0.121
[cuda:3] ok     lsb_cnn_m2_r0.98_s23                             21.2s  acc_a 0.997 acc_b 0.928 reliance +0.070
[cpu] ok     colour_svm_m0_r0.995_s20                        106.4s  acc_a 0.986 acc_b 0.830 reliance +0.156
[cuda:0] ok     lsb_cnn_m2_r0.98_s22                             31.9s  acc_a 0.995 acc_b 0.879 reliance +0.116
[cuda:2] ok     lsb_cnn_m2_r0.95_s22                             42.4s  acc_a 0.994 acc_b 0.950 reliance +0.043
[cuda:0] ok     lsb_cnn_m2_r0.99_s23                             15.1s  acc_a 0.996 acc_b 0.779 reliance +0.217
[cpu] ok     colour_svm_m0_r0.998_s21                         58.9s  acc_a 0.998 acc_b 0.249 reliance +0.749
[cuda:1] ok     lsb_cnn_m2_r0.98_s20                             48.9s  acc_a 0.997 acc_b 0.918 reliance +0.079
[cuda:3] ok     lsb_cnn_m2_r0.99_s20                             41.7s  acc_a 0.997 acc_b 0.822 reliance +0.174
[cpu] ok     colour_svm_m0_r0.995_s23                         84.4s  acc_a 0.996 acc_b 0.523 reliance +0.473
[cpu] ok     colour_svm_m0_r0.995_s22                        106.1s  acc_a 0.987 acc_b 0.822 reliance +0.165
[cuda:2] ok     lsb_cnn_m2_r0.995_s22                            23.7s  acc_a 0.997 acc_b 0.653 reliance +0.343
[cuda:2] ok     lsb_cnn_m2_r0.99_s22                             41.9s  acc_a 0.997 acc_b 0.828 reliance +0.169
[cuda:0] ok     lsb_cnn_m2_r0.995_s21                            32.3s  acc_a 0.997 acc_b 0.635 reliance +0.362
[cuda:0] ok     lsb_cnn_m2_r0.995_s23                            29.2s  acc_a 0.998 acc_b 0.769 reliance +0.229
[cuda:3] ok     lsb_cnn_m2_r0.995_s20                            45.0s  acc_a 0.997 acc_b 0.713 reliance +0.284
[cuda:1] ok     lsb_cnn_m2_r0.998_s20                            23.4s  acc_a 0.998 acc_b 0.340 reliance +0.658
[cuda:2] ok     lsb_cnn_m2_r0.998_s22                            17.1s  acc_a 0.997 acc_b 0.317 reliance +0.680
[cuda:2] ok     lsb_cnn_m2_r0.998_s23                            22.4s  acc_a 0.998 acc_b 0.573 reliance +0.424
[cpu] ok     colour_svm_m0_r0.998_s20                        100.4s  acc_a 0.986 acc_b 0.812 reliance +0.174
[cuda:1] ok     lsb_cnn_m2_r0.99_s21                             69.7s  acc_a 0.997 acc_b 0.890 reliance +0.107
[cuda:1] ok     lsb_cnn_m2_r1_s23                                13.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_cnn_m2_r0.998_s21                            35.5s  acc_a 0.999 acc_b 0.590 reliance +0.409
[cpu] ok     colour_svm_m0_r0.998_s23                         84.2s  acc_a 0.998 acc_b 0.370 reliance +0.627
[cuda:0] ok     lsb_cnn_m2_r1_s21                                21.1s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:0] ok     lsb_cnn_m2_r1_s20                                26.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:3] ok     lsb_cnn_m2_r1_s22                                25.4s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cuda:1] ok     lsb_cnn_m3_r0.95_s23                             16.5s  acc_a 0.993 acc_b 0.950 reliance +0.044
[cpu] ok     colour_svm_m0_r1_s21                             75.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m0_r0.998_s22                        123.6s  acc_a 0.987 acc_b 0.808 reliance +0.180
[cuda:2] ok     lsb_cnn_m3_r0.95_s20                             45.2s  acc_a 0.996 acc_b 0.959 reliance +0.037
[cuda:3] ok     lsb_cnn_m3_r0.98_s20                             32.6s  acc_a 0.997 acc_b 0.891 reliance +0.106
[cuda:0] ok     lsb_cnn_m3_r0.98_s22                             29.3s  acc_a 0.993 acc_b 0.864 reliance +0.129
[cuda:3] ok     lsb_cnn_m3_r0.98_s23                             27.0s  acc_a 0.994 acc_b 0.938 reliance +0.056
[cuda:1] ok     lsb_cnn_m3_r0.99_s20                             25.0s  acc_a 0.996 acc_b 0.828 reliance +0.167
[cpu] ok     colour_svm_m0_r1_s20                            109.3s  acc_a 0.987 acc_b 0.803 reliance +0.184
[cuda:0] ok     lsb_cnn_m3_r0.98_s21                             44.4s  acc_a 0.996 acc_b 0.922 reliance +0.073
[cuda:1] ok     lsb_cnn_m3_r0.95_s22                             52.5s  acc_a 0.996 acc_b 0.963 reliance +0.034
[cpu] ok     colour_svm_m0_r1_s23                             82.3s  acc_a 0.999 acc_b 0.275 reliance +0.725
[cuda:0] ok     lsb_cnn_m3_r0.99_s23                             15.4s  acc_a 0.995 acc_b 0.777 reliance +0.218
[cuda:2] ok     lsb_cnn_m3_r0.95_s21                             58.4s  acc_a 0.996 acc_b 0.967 reliance +0.029
[cuda:3] ok     lsb_cnn_m3_r0.99_s22                             27.7s  acc_a 0.997 acc_b 0.825 reliance +0.172
[cuda:1] ok     lsb_cnn_m3_r0.995_s23                            21.0s  acc_a 0.997 acc_b 0.637 reliance +0.360
[cuda:0] ok     lsb_cnn_m3_r0.998_s20                            21.4s  acc_a 0.998 acc_b 0.254 reliance +0.744
[cuda:1] ok     lsb_cnn_m3_r0.995_s21                            35.4s  acc_a 0.998 acc_b 0.815 reliance +0.183
[cpu] ok     colour_svm_m1_r0.95_s21                          78.0s  acc_a 0.990 acc_b 0.845 reliance +0.145
[cpu] ok     colour_svm_m0_r1_s22                            122.0s  acc_a 0.988 acc_b 0.776 reliance +0.212
[cpu] ok     colour_svm_m1_r0.95_s20                         107.1s  acc_a 0.978 acc_b 0.892 reliance +0.086
[cuda:2] ok     lsb_cnn_m3_r0.99_s21                             50.9s  acc_a 0.998 acc_b 0.867 reliance +0.130
[cuda:3] ok     lsb_cnn_m3_r0.998_s22                            24.2s  acc_a 0.998 acc_b 0.358 reliance +0.641
[cuda:0] ok     lsb_cnn_m3_r0.995_s22                            38.1s  acc_a 0.998 acc_b 0.747 reliance +0.251
[cuda:2] ok     lsb_cnn_m3_r0.998_s21                            37.1s  acc_a 0.998 acc_b 0.520 reliance +0.479
[cuda:3] ok     lsb_cnn_m3_r0.995_s20                            58.4s  acc_a 0.998 acc_b 0.812 reliance +0.186
[cuda:1] ok     lsb_cnn_m3_r0.998_s23                            26.7s  acc_a 0.999 acc_b 0.502 reliance +0.497
[cuda:2] ok     lsb_cnn_m3_r1_s22                                13.6s  acc_a 1.000 acc_b 0.200 reliance +0.799
[cuda:0] ok     lsb_cnn_m3_r1_s20                                26.8s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:1] ok     lsb_cnn_m3_r1_s21                                24.4s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cuda:0] ok     lsb_mlp_m0_r0.95_s20                             16.0s  acc_a 0.987 acc_b 0.887 reliance +0.100
[cuda:3] ok     lsb_cnn_m3_r1_s23                                16.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     colour_svm_m1_r0.95_s23                          88.5s  acc_a 0.989 acc_b 0.869 reliance +0.120
[cuda:2] ok     lsb_mlp_m0_r0.98_s20                             13.8s  acc_a 0.991 acc_b 0.786 reliance +0.205
[cuda:1] ok     lsb_mlp_m0_r0.95_s23                             17.4s  acc_a 0.989 acc_b 0.879 reliance +0.110
[cuda:2] ok     lsb_mlp_m0_r0.95_s21                             24.9s  acc_a 0.989 acc_b 0.898 reliance +0.091
[cuda:3] ok     lsb_mlp_m0_r0.95_s22                             20.8s  acc_a 0.987 acc_b 0.867 reliance +0.120
[cuda:1] ok     lsb_mlp_m0_r0.98_s22                             16.6s  acc_a 0.990 acc_b 0.737 reliance +0.254
[cuda:0] ok     lsb_mlp_m0_r0.98_s21                             18.1s  acc_a 0.993 acc_b 0.783 reliance +0.209
[cuda:3] ok     lsb_mlp_m0_r0.99_s20                             15.8s  acc_a 0.995 acc_b 0.689 reliance +0.306
[cuda:0] ok     lsb_mlp_m0_r0.98_s23                             18.9s  acc_a 0.991 acc_b 0.769 reliance +0.222
[cuda:3] ok     lsb_mlp_m0_r0.995_s20                             8.2s  acc_a 0.996 acc_b 0.491 reliance +0.505
[cpu] ok     colour_svm_m1_r0.98_s21                          79.9s  acc_a 0.992 acc_b 0.705 reliance +0.288
[cpu] ok     colour_svm_m1_r0.98_s20                          98.1s  acc_a 0.983 acc_b 0.862 reliance +0.121
[cuda:1] ok     lsb_mlp_m0_r0.995_s21                            11.8s  acc_a 0.995 acc_b 0.415 reliance +0.580
[cpu] ok     colour_svm_m1_r0.95_s22                         128.5s  acc_a 0.982 acc_b 0.911 reliance +0.071
[cuda:2] ok     lsb_mlp_m0_r0.99_s21                             19.1s  acc_a 0.993 acc_b 0.665 reliance +0.327
[cuda:0] ok     lsb_mlp_m0_r0.998_s20                            10.7s  acc_a 0.997 acc_b 0.359 reliance +0.638
[cuda:2] ok     lsb_mlp_m0_r0.99_s23                             18.8s  acc_a 0.994 acc_b 0.676 reliance +0.318
[cuda:0] ok     lsb_mlp_m0_r1_s20                                 7.8s  acc_a 1.000 acc_b 0.214 reliance +0.785
[cuda:3] ok     lsb_mlp_m0_r0.995_s23                            24.0s  acc_a 0.996 acc_b 0.539 reliance +0.456
[cuda:3] ok     lsb_mlp_m0_r0.998_s21                            19.9s  acc_a 0.997 acc_b 0.345 reliance +0.652
[cuda:1] ok     lsb_mlp_m0_r0.99_s22                             29.7s  acc_a 0.993 acc_b 0.642 reliance +0.351
[cuda:0] ok     lsb_mlp_m0_r0.995_s22                            28.6s  acc_a 0.996 acc_b 0.530 reliance +0.466
[cuda:2] ok     lsb_mlp_m0_r0.998_s23                            15.9s  acc_a 0.998 acc_b 0.349 reliance +0.649
[cpu] ok     colour_svm_m1_r0.98_s22                          98.0s  acc_a 0.985 acc_b 0.883 reliance +0.102
[cuda:3] ok     lsb_mlp_m1_r0.95_s20                             11.1s  acc_a 0.985 acc_b 0.869 reliance +0.116
[cuda:1] ok     lsb_mlp_m0_r0.998_s22                            28.6s  acc_a 0.998 acc_b 0.367 reliance +0.631
[cuda:2] ok     lsb_mlp_m0_r1_s21                                23.4s  acc_a 1.000 acc_b 0.203 reliance +0.797
[cpu] ok     colour_svm_m1_r0.99_s21                          79.2s  acc_a 0.994 acc_b 0.561 reliance +0.434
[cuda:3] ok     lsb_mlp_m0_r1_s23                                15.7s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:3] ok     lsb_mlp_m1_r0.98_s20                              7.1s  acc_a 0.991 acc_b 0.722 reliance +0.269
[cuda:0] ok     lsb_mlp_m0_r1_s22                                22.4s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:2] ok     lsb_mlp_m1_r0.95_s23                             16.4s  acc_a 0.987 acc_b 0.880 reliance +0.106
[cpu] ok     colour_svm_m1_r0.98_s23                          89.4s  acc_a 0.993 acc_b 0.761 reliance +0.232
[cuda:1] ok     lsb_mlp_m1_r0.95_s21                             26.7s  acc_a 0.988 acc_b 0.878 reliance +0.110
[cuda:3] ok     lsb_mlp_m1_r0.98_s23                             13.3s  acc_a 0.992 acc_b 0.780 reliance +0.211
[cuda:0] ok     lsb_mlp_m1_r0.95_s22                             27.9s  acc_a 0.986 acc_b 0.893 reliance +0.093
[cuda:3] ok     lsb_mlp_m1_r0.99_s20                             15.1s  acc_a 0.994 acc_b 0.670 reliance +0.325
[cuda:2] ok     lsb_mlp_m1_r0.99_s22                             13.4s  acc_a 0.994 acc_b 0.671 reliance +0.323
[cuda:1] ok     lsb_mlp_m1_r0.98_s21                             25.6s  acc_a 0.993 acc_b 0.803 reliance +0.190
[cuda:3] ok     lsb_mlp_m1_r0.995_s20                            10.2s  acc_a 0.996 acc_b 0.460 reliance +0.536
[cuda:1] ok     lsb_mlp_m1_r0.99_s23                             10.5s  acc_a 0.993 acc_b 0.635 reliance +0.358
[cpu] ok     colour_svm_m1_r0.99_s20                         105.3s  acc_a 0.985 acc_b 0.849 reliance +0.136
[cuda:0] ok     lsb_mlp_m1_r0.99_s21                             24.5s  acc_a 0.994 acc_b 0.663 reliance +0.331
[cuda:1] ok     lsb_mlp_m1_r0.998_s20                             9.1s  acc_a 0.997 acc_b 0.357 reliance +0.641
[cpu] ok     colour_svm_m1_r0.995_s21                         60.2s  acc_a 0.996 acc_b 0.383 reliance +0.613
[cuda:0] ok     lsb_mlp_m1_r0.995_s21                            17.9s  acc_a 0.995 acc_b 0.550 reliance +0.445
[cuda:2] ok     lsb_mlp_m1_r0.98_s22                             34.2s  acc_a 0.992 acc_b 0.791 reliance +0.201
[cuda:2] ok     lsb_mlp_m1_r0.995_s23                            16.7s  acc_a 0.995 acc_b 0.514 reliance +0.481
[cuda:3] ok     lsb_mlp_m1_r0.998_s21                            15.1s  acc_a 0.997 acc_b 0.283 reliance +0.714
[cuda:1] ok     lsb_mlp_m1_r1_s20                                 7.2s  acc_a 0.999 acc_b 0.231 reliance +0.768
[cuda:3] ok     lsb_mlp_m1_r0.995_s22                            21.0s  acc_a 0.995 acc_b 0.524 reliance +0.471
[cuda:1] ok     lsb_mlp_m1_r0.998_s22                            15.9s  acc_a 0.998 acc_b 0.321 reliance +0.677
[cuda:0] ok     lsb_mlp_m1_r0.998_s23                            12.3s  acc_a 0.998 acc_b 0.335 reliance +0.663
[cuda:2] ok     lsb_mlp_m1_r1_s23                                10.9s  acc_a 0.999 acc_b 0.206 reliance +0.793
[cpu] ok     colour_svm_m1_r0.99_s22                         102.6s  acc_a 0.986 acc_b 0.859 reliance +0.127
[cuda:0] ok     lsb_mlp_m1_r1_s21                                17.2s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:2] ok     lsb_mlp_m1_r1_s22                                18.4s  acc_a 0.999 acc_b 0.207 reliance +0.792
[cuda:0] ok     lsb_mlp_m2_r0.98_s20                             12.2s  acc_a 0.992 acc_b 0.787 reliance +0.205
[cuda:3] ok     lsb_mlp_m2_r0.95_s20                             17.4s  acc_a 0.988 acc_b 0.879 reliance +0.108
[cuda:1] ok     lsb_mlp_m2_r0.95_s23                             18.5s  acc_a 0.988 acc_b 0.896 reliance +0.092
[cpu] ok     colour_svm_m1_r0.99_s23                          96.8s  acc_a 0.994 acc_b 0.655 reliance +0.339
[cuda:0] ok     lsb_mlp_m2_r0.99_s20                             11.0s  acc_a 0.994 acc_b 0.675 reliance +0.319
[cuda:1] ok     lsb_mlp_m2_r0.95_s21                             24.8s  acc_a 0.988 acc_b 0.880 reliance +0.108
[cuda:2] ok     lsb_mlp_m2_r0.98_s21                             20.1s  acc_a 0.992 acc_b 0.817 reliance +0.174
[cpu] ok     colour_svm_m1_r0.995_s20                         99.4s  acc_a 0.986 acc_b 0.840 reliance +0.147
[cuda:0] ok     lsb_mlp_m2_r0.98_s22                             24.5s  acc_a 0.992 acc_b 0.767 reliance +0.225
[cuda:2] ok     lsb_mlp_m2_r0.98_s23                             23.1s  acc_a 0.992 acc_b 0.764 reliance +0.227
[cuda:1] ok     lsb_mlp_m2_r0.995_s20                            13.5s  acc_a 0.996 acc_b 0.539 reliance +0.457
[cuda:2] ok     lsb_mlp_m2_r0.995_s21                            14.2s  acc_a 0.996 acc_b 0.510 reliance +0.486
[cuda:3] ok     lsb_mlp_m2_r0.95_s22                             41.2s  acc_a 0.990 acc_b 0.907 reliance +0.083
[cuda:2] ok     lsb_mlp_m2_r0.995_s23                             7.7s  acc_a 0.995 acc_b 0.390 reliance +0.605
[cpu] ok     colour_svm_m1_r0.998_s21                         59.7s  acc_a 0.998 acc_b 0.238 reliance +0.760
[cuda:0] ok     lsb_mlp_m2_r0.99_s23                             21.8s  acc_a 0.994 acc_b 0.677 reliance +0.316
[cpu] ok     colour_svm_m1_r0.995_s23                         87.9s  acc_a 0.995 acc_b 0.510 reliance +0.485
[cuda:1] ok     lsb_mlp_m2_r0.99_s22                             29.9s  acc_a 0.994 acc_b 0.695 reliance +0.299
[cuda:3] ok     lsb_mlp_m2_r0.99_s21                             33.4s  acc_a 0.995 acc_b 0.713 reliance +0.282
[cuda:1] ok     lsb_mlp_m2_r0.998_s20                            12.2s  acc_a 0.998 acc_b 0.355 reliance +0.643
[cuda:2] ok     lsb_mlp_m2_r0.998_s21                            12.8s  acc_a 0.997 acc_b 0.355 reliance +0.642
[cpu] ok     colour_svm_m1_r0.995_s22                        103.8s  acc_a 0.987 acc_b 0.839 reliance +0.148
[cuda:3] ok     lsb_mlp_m2_r0.998_s22                            14.7s  acc_a 0.997 acc_b 0.338 reliance +0.659
[cuda:2] ok     lsb_mlp_m2_r0.998_s23                            13.6s  acc_a 0.997 acc_b 0.311 reliance +0.685
[cuda:0] ok     lsb_mlp_m2_r1_s20                                12.9s  acc_a 1.000 acc_b 0.216 reliance +0.784
[cuda:0] ok     lsb_mlp_m2_r0.995_s22                            26.4s  acc_a 0.995 acc_b 0.491 reliance +0.504
[cuda:2] ok     lsb_mlp_m3_r0.95_s20                             10.5s  acc_a 0.987 acc_b 0.875 reliance +0.111
[cuda:1] ok     lsb_mlp_m2_r1_s23                                14.7s  acc_a 1.000 acc_b 0.204 reliance +0.795
[cuda:1] ok     lsb_mlp_m2_r1_s21                                18.1s  acc_a 1.000 acc_b 0.203 reliance +0.796
[cpu] ok     colour_svm_m1_r0.998_s20                        102.4s  acc_a 0.987 acc_b 0.826 reliance +0.160
[cuda:3] ok     lsb_mlp_m2_r1_s22                                19.6s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:0] ok     lsb_mlp_m3_r0.98_s20                             14.0s  acc_a 0.992 acc_b 0.801 reliance +0.191
[cuda:0] ok     lsb_mlp_m3_r0.95_s23                             21.3s  acc_a 0.988 acc_b 0.883 reliance +0.105
[cuda:3] ok     lsb_mlp_m3_r0.99_s20                             11.1s  acc_a 0.992 acc_b 0.636 reliance +0.357
[cuda:2] ok     lsb_mlp_m3_r0.98_s21                             17.3s  acc_a 0.992 acc_b 0.765 reliance +0.226
[cpu] ok     colour_svm_m1_r1_s21                             55.4s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:3] ok     lsb_mlp_m3_r0.95_s21                             26.9s  acc_a 0.988 acc_b 0.891 reliance +0.097
[cuda:2] ok     lsb_mlp_m3_r0.95_s22                             28.1s  acc_a 0.985 acc_b 0.873 reliance +0.113
[cuda:0] ok     lsb_mlp_m3_r0.99_s21                             14.8s  acc_a 0.994 acc_b 0.612 reliance +0.382
[cuda:2] ok     lsb_mlp_m3_r0.995_s20                            10.0s  acc_a 0.996 acc_b 0.530 reliance +0.466
[cuda:3] ok     lsb_mlp_m3_r0.99_s23                             11.2s  acc_a 0.993 acc_b 0.482 reliance +0.510
[cuda:1] ok     lsb_mlp_m3_r0.98_s23                             26.0s  acc_a 0.992 acc_b 0.776 reliance +0.216
[cpu] ok     colour_svm_m1_r0.998_s23                         83.7s  acc_a 0.997 acc_b 0.380 reliance +0.617
[cuda:1] ok     lsb_mlp_m3_r0.98_s22                             28.3s  acc_a 0.993 acc_b 0.823 reliance +0.170
[cuda:2] ok     lsb_mlp_m3_r0.995_s22                            14.3s  acc_a 0.995 acc_b 0.507 reliance +0.489
[cuda:3] ok     lsb_mlp_m3_r0.995_s21                            19.3s  acc_a 0.996 acc_b 0.513 reliance +0.483
[cuda:0] ok     lsb_mlp_m3_r0.995_s23                            15.0s  acc_a 0.995 acc_b 0.470 reliance +0.525
[cuda:2] ok     lsb_mlp_m3_r0.998_s20                            14.3s  acc_a 0.998 acc_b 0.369 reliance +0.628
[cpu] ok     colour_svm_m1_r0.998_s22                        112.8s  acc_a 0.988 acc_b 0.819 reliance +0.169
[cuda:2] ok     lsb_mlp_m3_r1_s20                                 9.7s  acc_a 0.999 acc_b 0.233 reliance +0.767
[cuda:0] ok     lsb_mlp_m3_r0.99_s22                             28.7s  acc_a 0.995 acc_b 0.683 reliance +0.311
[cuda:3] ok     lsb_mlp_m3_r0.998_s21                            20.4s  acc_a 0.997 acc_b 0.358 reliance +0.639
[cuda:1] ok     lsb_mlp_m3_r0.998_s22                            22.4s  acc_a 0.998 acc_b 0.335 reliance +0.663
[cuda:3] ok     lsb_mlp_m3_r1_s21                                15.5s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cuda:1] ok     lsb_mlp_m3_r0.998_s23                            27.7s  acc_a 0.998 acc_b 0.367 reliance +0.631
[cuda:2] ok     lsb_mlp_m3_r1_s23                                16.4s  acc_a 1.000 acc_b 0.204 reliance +0.796
[cpu] ok     colour_svm_m1_r1_s23                             79.5s  acc_a 0.999 acc_b 0.267 reliance +0.732
[cuda:2] ok     lsb_resnet_linear_m0_r0.95_s20                   20.3s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m0_r0.95_s22                   17.3s  acc_a 0.963 acc_b 0.957 reliance +0.005
[cpu] ok     colour_svm_m1_r1_s20                            106.5s  acc_a 0.987 acc_b 0.820 reliance +0.167
[cuda:0] ok     lsb_resnet_linear_m0_r0.95_s21                   21.5s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m2_r0.95_s21                          62.3s  acc_a 0.987 acc_b 0.840 reliance +0.147
[cuda:0] ok     lsb_mlp_m3_r1_s22                                28.5s  acc_a 1.000 acc_b 0.205 reliance +0.795
[cuda:3] ok     lsb_resnet_linear_m0_r0.98_s20                   18.2s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.98_s21                   15.6s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s21                    9.6s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s22                   18.0s  acc_a 0.962 acc_b 0.959 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m0_r0.99_s20                   11.1s  acc_a 0.964 acc_b 0.960 reliance +0.004
[cpu] ok     colour_svm_m1_r1_s22                             97.0s  acc_a 0.988 acc_b 0.796 reliance +0.192
[cuda:1] ok     lsb_resnet_linear_m0_r0.995_s20                  14.7s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m0_r0.95_s23                   36.7s  acc_a 0.969 acc_b 0.944 reliance +0.025
[cuda:0] ok     lsb_resnet_linear_m0_r0.995_s21                  12.6s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m0_r0.99_s22                   19.3s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m0_r0.995_s22                  13.5s  acc_a 0.963 acc_b 0.957 reliance +0.006
[cpu] ok     colour_svm_m2_r0.95_s20                         100.1s  acc_a 0.979 acc_b 0.887 reliance +0.091
[cuda:3] ok     lsb_resnet_linear_m0_r0.99_s23                   24.2s  acc_a 0.970 acc_b 0.939 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s20                   9.6s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m0_r0.98_s23                   32.3s  acc_a 0.971 acc_b 0.940 reliance +0.030
[cuda:2] ok     lsb_resnet_linear_m0_r1_s20                      10.4s  acc_a 0.963 acc_b 0.960 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m0_r0.998_s22                  12.3s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m0_r0.995_s23                  31.5s  acc_a 0.971 acc_b 0.939 reliance +0.031
[cuda:1] ok     lsb_resnet_linear_m0_r0.998_s21                  20.6s  acc_a 0.963 acc_b 0.958 reliance +0.006
[cuda:1] ok     lsb_resnet_linear_m0_r1_s22                      12.4s  acc_a 0.963 acc_b 0.957 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m0_r1_s21                      14.0s  acc_a 0.964 acc_b 0.958 reliance +0.006
[cpu] ok     colour_svm_m2_r0.95_s23                          83.3s  acc_a 0.991 acc_b 0.862 reliance +0.128
[cuda:2] ok     lsb_resnet_linear_m1_r0.95_s20                   14.4s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     colour_svm_m2_r0.95_s22                          97.3s  acc_a 0.980 acc_b 0.910 reliance +0.070
[cuda:0] ok     lsb_resnet_linear_m1_r0.95_s21                   18.0s  acc_a 0.960 acc_b 0.957 reliance +0.003
[cpu] ok     colour_svm_m2_r0.98_s21                          56.1s  acc_a 0.992 acc_b 0.701 reliance +0.291
[cuda:0] ok     lsb_resnet_linear_m0_r0.998_s23                  30.9s  acc_a 0.971 acc_b 0.938 reliance +0.033
[cuda:3] ok     lsb_resnet_linear_m1_r0.98_s21                   11.2s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r0.98_s20                   12.2s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m0_r1_s23                      25.0s  acc_a 0.971 acc_b 0.938 reliance +0.032
[cuda:3] ok     lsb_resnet_linear_m1_r0.95_s22                   15.2s  acc_a 0.961 acc_b 0.958 reliance +0.003
[cuda:2] ok     lsb_resnet_linear_m1_r0.98_s22                   13.3s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m1_r0.95_s23                   22.3s  acc_a 0.972 acc_b 0.941 reliance +0.030
[cuda:3] ok     lsb_resnet_linear_m1_r0.99_s21                   12.5s  acc_a 0.961 acc_b 0.956 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m1_r0.99_s20                   14.4s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r0.99_s22                   13.4s  acc_a 0.961 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s20                  14.6s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m2_r0.98_s20                          97.2s  acc_a 0.984 acc_b 0.853 reliance +0.130
[cuda:2] ok     lsb_resnet_linear_m1_r0.995_s21                  14.2s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r0.995_s22                  15.9s  acc_a 0.962 acc_b 0.957 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.99_s23                   25.4s  acc_a 0.974 acc_b 0.941 reliance +0.033
[cuda:1] ok     lsb_resnet_linear_m1_r0.998_s21                  13.0s  acc_a 0.961 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m1_r0.98_s23                   31.0s  acc_a 0.973 acc_b 0.937 reliance +0.036
[cuda:0] ok     lsb_resnet_linear_m1_r0.998_s20                  17.4s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cpu] ok     colour_svm_m2_r0.98_s23                          88.0s  acc_a 0.993 acc_b 0.764 reliance +0.229
[cuda:3] ok     lsb_resnet_linear_m1_r0.998_s22                  17.2s  acc_a 0.962 acc_b 0.958 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m1_r0.995_s23                  24.6s  acc_a 0.974 acc_b 0.935 reliance +0.038
[cuda:1] ok     lsb_resnet_linear_m1_r1_s22                      11.9s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m1_r1_s21                      13.1s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m1_r1_s20                      15.2s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cpu] ok     colour_svm_m2_r0.98_s22                          96.9s  acc_a 0.984 acc_b 0.871 reliance +0.113
[cpu] ok     colour_svm_m2_r0.99_s21                          72.8s  acc_a 0.994 acc_b 0.567 reliance +0.427
[cuda:0] ok     lsb_resnet_linear_m2_r0.95_s20                   11.6s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s22                   11.5s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m1_r0.998_s23                  30.2s  acc_a 0.975 acc_b 0.934 reliance +0.042
[cuda:0] ok     lsb_resnet_linear_m1_r1_s23                      22.5s  acc_a 0.975 acc_b 0.937 reliance +0.037
[cuda:3] ok     lsb_resnet_linear_m2_r0.95_s21                   17.4s  acc_a 0.960 acc_b 0.957 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m2_r0.98_s21                   11.0s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m2_r0.98_s20                   16.0s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r0.98_s22                   13.5s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cpu] ok     colour_svm_m2_r0.99_s20                         105.0s  acc_a 0.985 acc_b 0.841 reliance +0.143
[cuda:2] ok     lsb_resnet_linear_m2_r0.99_s20                   12.5s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m2_r0.95_s23                   27.1s  acc_a 0.971 acc_b 0.946 reliance +0.025
[cuda:0] ok     lsb_resnet_linear_m2_r0.99_s21                   14.9s  acc_a 0.961 acc_b 0.957 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r0.995_s21                  14.2s  acc_a 0.960 acc_b 0.956 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m2_r0.99_s22                   19.4s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m2_r0.98_s23                   22.6s  acc_a 0.972 acc_b 0.945 reliance +0.027
[cpu] ok     colour_svm_m2_r0.995_s21                         54.1s  acc_a 0.996 acc_b 0.390 reliance +0.606
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s20                  17.9s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cpu] ok     colour_svm_m2_r0.99_s23                          81.0s  acc_a 0.994 acc_b 0.650 reliance +0.344
[cuda:2] ok     lsb_resnet_linear_m2_r0.995_s22                  13.0s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m2_r0.99_s23                   25.0s  acc_a 0.972 acc_b 0.941 reliance +0.031
[cpu] ok     colour_svm_m2_r0.99_s22                          92.0s  acc_a 0.986 acc_b 0.850 reliance +0.136
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s21                  13.9s  acc_a 0.961 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m2_r0.998_s20                  17.7s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s22                  15.7s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m2_r1_s20                      13.6s  acc_a 0.963 acc_b 0.960 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m2_r0.995_s23                  22.3s  acc_a 0.973 acc_b 0.944 reliance +0.029
[cuda:2] ok     lsb_resnet_linear_m2_r1_s21                      14.6s  acc_a 0.961 acc_b 0.956 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m2_r1_s22                      15.0s  acc_a 0.963 acc_b 0.958 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m2_r0.998_s23                  21.2s  acc_a 0.972 acc_b 0.942 reliance +0.030
[cpu] ok     colour_svm_m2_r0.995_s20                         96.0s  acc_a 0.986 acc_b 0.825 reliance +0.161
[cuda:2] ok     lsb_resnet_linear_m3_r0.95_s22                   11.4s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r0.95_s21                   12.8s  acc_a 0.962 acc_b 0.959 reliance +0.002
[cuda:0] ok     lsb_resnet_linear_m3_r0.95_s20                   15.7s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:3] ok     lsb_resnet_linear_m3_r0.98_s22                   14.3s  acc_a 0.961 acc_b 0.958 reliance +0.004
[cuda:0] ok     lsb_resnet_linear_m2_r1_s23                      23.4s  acc_a 0.973 acc_b 0.940 reliance +0.033
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s20                   16.3s  acc_a 0.963 acc_b 0.959 reliance +0.003
[cuda:1] ok     lsb_resnet_linear_m3_r0.98_s21                   17.2s  acc_a 0.962 acc_b 0.956 reliance +0.005
[cuda:1] ok     lsb_resnet_linear_m3_r0.95_s23                   21.4s  acc_a 0.971 acc_b 0.943 reliance +0.027
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s20                   15.4s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s21                   15.9s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:3] ok     lsb_resnet_linear_m3_r0.99_s22                   14.0s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s22                  13.8s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:2] ok     lsb_resnet_linear_m3_r0.98_s23                   25.9s  acc_a 0.973 acc_b 0.941 reliance +0.032
[cuda:2] ok     lsb_resnet_linear_m3_r0.995_s20                  17.4s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m2_r0.998_s21                         63.8s  acc_a 0.998 acc_b 0.240 reliance +0.758
[cpu] ok     colour_svm_m2_r0.995_s23                         83.7s  acc_a 0.996 acc_b 0.516 reliance +0.480
[cuda:1] ok     lsb_resnet_linear_m3_r0.995_s21                  16.7s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:0] ok     lsb_resnet_linear_m3_r0.998_s20                  16.4s  acc_a 0.963 acc_b 0.959 reliance +0.003
[cuda:0] ok     lsb_resnet_linear_m3_r0.99_s23                   25.7s  acc_a 0.973 acc_b 0.939 reliance +0.034
[cuda:1] ok     lsb_resnet_linear_m3_r0.998_s22                  12.1s  acc_a 0.962 acc_b 0.959 reliance +0.003
[cpu] ok     colour_svm_m2_r0.995_s22                        102.5s  acc_a 0.987 acc_b 0.825 reliance +0.162
[cuda:3] ok     lsb_resnet_linear_m3_r0.998_s21                  16.9s  acc_a 0.962 acc_b 0.957 reliance +0.005
[cuda:2] ok     lsb_resnet_linear_m3_r1_s20                      13.2s  acc_a 0.963 acc_b 0.959 reliance +0.004
[cuda:1] ok     lsb_resnet_linear_m3_r1_s21                      13.9s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cpu] ok     colour_svm_m2_r0.998_s20                         97.5s  acc_a 0.987 acc_b 0.809 reliance +0.177
[cuda:0] ok     lsb_resnet_linear_m3_r1_s22                       9.3s  acc_a 0.962 acc_b 0.958 reliance +0.004
[cuda:3] ok     lsb_resnet_linear_m3_r0.995_s23                  26.7s  acc_a 0.974 acc_b 0.937 reliance +0.036
[cpu] ok     colour_svm_m2_r0.998_s23                         66.7s  acc_a 0.998 acc_b 0.383 reliance +0.614
[cpu] ok     colour_svm_m2_r1_s21                             50.9s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cuda:2] ok     lsb_resnet_linear_m3_r0.998_s23                  24.2s  acc_a 0.974 acc_b 0.933 reliance +0.041
[cpu] ok     colour_svm_m2_r0.998_s22                         80.3s  acc_a 0.988 acc_b 0.800 reliance +0.188
[cuda:0] ok     lsb_resnet_linear_m3_r1_s23                      25.5s  acc_a 0.974 acc_b 0.930 reliance +0.044
[cpu] ok     colour_svm_m2_r1_s20                             77.2s  acc_a 0.987 acc_b 0.806 reliance +0.181
[cpu] ok     colour_svm_m3_r0.95_s21                          27.0s  acc_a 0.989 acc_b 0.840 reliance +0.149
[cpu] ok     colour_svm_m2_r1_s23                             46.9s  acc_a 0.999 acc_b 0.278 reliance +0.721
[cpu] ok     colour_svm_m2_r1_s22                             57.4s  acc_a 0.988 acc_b 0.783 reliance +0.205
[cpu] ok     colour_svm_m3_r0.95_s20                          48.6s  acc_a 0.978 acc_b 0.891 reliance +0.087
[cpu] ok     colour_svm_m3_r0.95_s23                          40.1s  acc_a 0.990 acc_b 0.867 reliance +0.122
[cpu] ok     colour_svm_m3_r0.98_s21                          24.8s  acc_a 0.991 acc_b 0.708 reliance +0.284
[cpu] ok     colour_svm_m3_r0.95_s22                          48.1s  acc_a 0.981 acc_b 0.907 reliance +0.075
[cpu] ok     colour_svm_m3_r0.98_s20                          46.9s  acc_a 0.984 acc_b 0.860 reliance +0.124
[cpu] ok     colour_svm_m3_r0.99_s21                          24.2s  acc_a 0.994 acc_b 0.552 reliance +0.442
[cpu] ok     colour_svm_m3_r0.98_s22                          48.2s  acc_a 0.985 acc_b 0.874 reliance +0.110
[cpu] ok     colour_svm_m3_r0.98_s23                          45.8s  acc_a 0.993 acc_b 0.763 reliance +0.230
[cpu] ok     colour_svm_m3_r0.995_s21                         22.8s  acc_a 0.996 acc_b 0.382 reliance +0.614
[cpu] ok     colour_svm_m3_r0.99_s23                          36.5s  acc_a 0.995 acc_b 0.647 reliance +0.348
[cpu] ok     colour_svm_m3_r0.99_s20                          46.7s  acc_a 0.985 acc_b 0.843 reliance +0.141
[cpu] ok     colour_svm_m3_r0.995_s20                         45.3s  acc_a 0.986 acc_b 0.821 reliance +0.165
[cpu] ok     colour_svm_m3_r0.99_s22                          50.8s  acc_a 0.986 acc_b 0.846 reliance +0.140
[cpu] ok     colour_svm_m3_r0.998_s21                         23.9s  acc_a 0.998 acc_b 0.239 reliance +0.759
[cpu] ok     colour_svm_m3_r0.995_s23                         40.0s  acc_a 0.995 acc_b 0.513 reliance +0.482
[cpu] ok     colour_svm_m3_r0.995_s22                         46.7s  acc_a 0.987 acc_b 0.827 reliance +0.160
[cpu] ok     colour_svm_m3_r1_s21                             23.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     colour_svm_m3_r0.998_s23                         36.1s  acc_a 0.997 acc_b 0.366 reliance +0.631
[cpu] ok     colour_svm_m3_r0.998_s22                         49.1s  acc_a 0.988 acc_b 0.808 reliance +0.180
[cpu] ok     colour_svm_m3_r0.998_s20                         54.5s  acc_a 0.986 acc_b 0.815 reliance +0.171
[cpu] ok     colour_svm_m3_r1_s20                             47.7s  acc_a 0.987 acc_b 0.803 reliance +0.184
[cpu] ok     colour_svm_m3_r1_s22                             49.7s  acc_a 0.989 acc_b 0.796 reliance +0.193
[cpu] ok     colour_svm_m3_r1_s23                             42.7s  acc_a 0.999 acc_b 0.265 reliance +0.734
[cpu] ok     lsb_lr_m0_r0.95_s20                              45.7s  acc_a 0.964 acc_b 0.642 reliance +0.322
[cpu] ok     lsb_lr_m0_r0.95_s21                              54.8s  acc_a 0.963 acc_b 0.639 reliance +0.324
[cpu] ok     lsb_lr_m0_r0.98_s20                              42.6s  acc_a 0.980 acc_b 0.535 reliance +0.445
[cpu] ok     lsb_lr_m0_r0.95_s22                              51.1s  acc_a 0.965 acc_b 0.638 reliance +0.326
[cpu] ok     lsb_lr_m0_r0.95_s23                              49.9s  acc_a 0.962 acc_b 0.637 reliance +0.326
[cpu] ok     lsb_lr_m0_r0.99_s20                              28.7s  acc_a 0.987 acc_b 0.470 reliance +0.517
[cpu] ok     lsb_lr_m0_r0.98_s22                              37.1s  acc_a 0.980 acc_b 0.538 reliance +0.442
[cpu] ok     lsb_lr_m0_r0.98_s21                              51.4s  acc_a 0.975 acc_b 0.540 reliance +0.435
[cpu] ok     lsb_lr_m0_r0.99_s22                              29.9s  acc_a 0.988 acc_b 0.450 reliance +0.538
[cpu] ok     lsb_lr_m0_r0.995_s20                             25.8s  acc_a 0.992 acc_b 0.406 reliance +0.586
[cpu] ok     lsb_lr_m0_r0.98_s23                              49.7s  acc_a 0.976 acc_b 0.537 reliance +0.439
[cpu] ok     lsb_lr_m0_r0.99_s21                              35.5s  acc_a 0.985 acc_b 0.473 reliance +0.512
[cpu] ok     lsb_lr_m0_r0.995_s21                             23.3s  acc_a 0.992 acc_b 0.403 reliance +0.589
[cpu] ok     lsb_lr_m0_r0.995_s22                             21.2s  acc_a 0.994 acc_b 0.361 reliance +0.633
[cpu] ok     lsb_lr_m0_r0.99_s23                              42.2s  acc_a 0.983 acc_b 0.476 reliance +0.507
[cpu] ok     lsb_lr_m0_r0.998_s20                             15.0s  acc_a 0.998 acc_b 0.285 reliance +0.712
[cpu] ok     lsb_lr_m0_r0.998_s22                             14.2s  acc_a 0.998 acc_b 0.273 reliance +0.725
[cpu] ok     lsb_lr_m0_r0.998_s21                             15.5s  acc_a 0.997 acc_b 0.287 reliance +0.710
[cpu] ok     lsb_lr_m0_r1_s20                                  8.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s21                                  9.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r0.995_s23                             29.2s  acc_a 0.990 acc_b 0.398 reliance +0.592
[cpu] ok     lsb_lr_m0_r0.998_s23                             16.0s  acc_a 0.998 acc_b 0.288 reliance +0.710
[cpu] ok     lsb_lr_m0_r1_s22                                  9.1s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m0_r1_s23                                  8.8s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.95_s22                              43.8s  acc_a 0.965 acc_b 0.638 reliance +0.327
[cpu] ok     lsb_lr_m1_r0.98_s22                              40.9s  acc_a 0.983 acc_b 0.528 reliance +0.454
[cpu] ok     lsb_lr_m1_r0.98_s20                              46.9s  acc_a 0.977 acc_b 0.548 reliance +0.428
[cpu] ok     lsb_lr_m1_r0.95_s20                              53.3s  acc_a 0.961 acc_b 0.633 reliance +0.328
[cpu] ok     lsb_lr_m1_r0.95_s21                              54.6s  acc_a 0.965 acc_b 0.640 reliance +0.325
[cpu] ok     lsb_lr_m1_r0.98_s21                              53.2s  acc_a 0.976 acc_b 0.542 reliance +0.433
[cpu] ok     lsb_lr_m1_r0.98_s23                              52.2s  acc_a 0.977 acc_b 0.542 reliance +0.435
[cpu] ok     lsb_lr_m1_r0.95_s23                              61.6s  acc_a 0.962 acc_b 0.637 reliance +0.325
[cpu] ok     lsb_lr_m1_r0.995_s20                             24.5s  acc_a 0.992 acc_b 0.401 reliance +0.591
[cpu] ok     lsb_lr_m1_r0.99_s20                              35.8s  acc_a 0.986 acc_b 0.477 reliance +0.509
[cpu] ok     lsb_lr_m1_r0.995_s22                             23.9s  acc_a 0.994 acc_b 0.360 reliance +0.633
[cpu] ok     lsb_lr_m1_r0.99_s22                              33.9s  acc_a 0.989 acc_b 0.437 reliance +0.552
[cpu] ok     lsb_lr_m1_r0.995_s21                             26.4s  acc_a 0.992 acc_b 0.394 reliance +0.597
[cpu] ok     lsb_lr_m1_r0.99_s21                              42.5s  acc_a 0.984 acc_b 0.485 reliance +0.499
[cpu] ok     lsb_lr_m1_r0.99_s23                              38.3s  acc_a 0.983 acc_b 0.496 reliance +0.487
[cpu] ok     lsb_lr_m1_r0.995_s23                             27.8s  acc_a 0.990 acc_b 0.405 reliance +0.585
[cpu] ok     lsb_lr_m1_r1_s20                                 10.2s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.998_s20                             15.0s  acc_a 0.997 acc_b 0.310 reliance +0.687
[cpu] ok     lsb_lr_m1_r0.998_s21                             18.3s  acc_a 0.997 acc_b 0.322 reliance +0.675
[cpu] ok     lsb_lr_m1_r0.998_s23                             15.4s  acc_a 0.997 acc_b 0.313 reliance +0.684
[cpu] ok     lsb_lr_m1_r1_s21                                  9.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r0.998_s22                             15.8s  acc_a 0.998 acc_b 0.275 reliance +0.723
[cpu] ok     lsb_lr_m1_r1_s22                                  9.3s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m1_r1_s23                                  9.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r0.95_s20                              51.9s  acc_a 0.963 acc_b 0.644 reliance +0.319
[cpu] ok     lsb_lr_m2_r0.98_s20                              47.3s  acc_a 0.979 acc_b 0.537 reliance +0.442
[cpu] ok     lsb_lr_m2_r0.95_s22                              47.9s  acc_a 0.964 acc_b 0.645 reliance +0.319
[cpu] ok     lsb_lr_m2_r0.95_s21                              53.9s  acc_a 0.962 acc_b 0.636 reliance +0.326
[cpu] ok     lsb_lr_m2_r0.98_s21                              49.8s  acc_a 0.978 acc_b 0.543 reliance +0.434
[cpu] ok     lsb_lr_m2_r0.98_s22                              50.9s  acc_a 0.983 acc_b 0.534 reliance +0.450
[cpu] ok     lsb_lr_m2_r0.95_s23                              55.3s  acc_a 0.961 acc_b 0.635 reliance +0.326
[cpu] ok     lsb_lr_m2_r0.98_s23                              54.7s  acc_a 0.978 acc_b 0.554 reliance +0.423
[cpu] ok     lsb_lr_m2_r0.99_s22                              26.0s  acc_a 0.990 acc_b 0.454 reliance +0.537
[cpu] ok     lsb_lr_m2_r0.995_s22                             19.8s  acc_a 0.994 acc_b 0.366 reliance +0.628
[cpu] ok     lsb_lr_m2_r0.995_s20                             27.6s  acc_a 0.993 acc_b 0.408 reliance +0.585
[cpu] ok     lsb_lr_m2_r0.995_s21                             26.1s  acc_a 0.991 acc_b 0.403 reliance +0.588
[cpu] ok     lsb_lr_m2_r0.99_s20                              38.0s  acc_a 0.987 acc_b 0.478 reliance +0.509
[cpu] ok     lsb_lr_m2_r0.99_s21                              37.9s  acc_a 0.984 acc_b 0.479 reliance +0.505
[cpu] ok     lsb_lr_m2_r0.995_s23                             29.2s  acc_a 0.991 acc_b 0.401 reliance +0.590
[cpu] ok     lsb_lr_m2_r0.998_s20                             14.8s  acc_a 0.997 acc_b 0.285 reliance +0.712
[cpu] ok     lsb_lr_m2_r0.99_s23                              40.5s  acc_a 0.984 acc_b 0.484 reliance +0.500
[cpu] ok     lsb_lr_m2_r0.998_s21                             16.0s  acc_a 0.996 acc_b 0.299 reliance +0.698
[cpu] ok     lsb_lr_m2_r0.998_s22                             15.1s  acc_a 0.998 acc_b 0.281 reliance +0.717
[cpu] ok     lsb_lr_m2_r1_s20                                  9.9s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s21                                  9.7s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m2_r1_s22                                  9.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m2_r1_s23                                  9.2s  acc_a 1.000 acc_b 0.201 reliance +0.799
[cpu] ok     lsb_lr_m2_r0.998_s23                             18.7s  acc_a 0.996 acc_b 0.314 reliance +0.683
[cpu] ok     lsb_lr_m3_r0.98_s22                              43.9s  acc_a 0.982 acc_b 0.541 reliance +0.441
[cpu] ok     lsb_lr_m3_r0.98_s20                              47.2s  acc_a 0.978 acc_b 0.538 reliance +0.440
[cpu] ok     lsb_lr_m3_r0.95_s20                              52.3s  acc_a 0.962 acc_b 0.631 reliance +0.331
[cpu] ok     lsb_lr_m3_r0.95_s21                              53.1s  acc_a 0.963 acc_b 0.636 reliance +0.327
[cpu] ok     lsb_lr_m3_r0.98_s21                              52.5s  acc_a 0.976 acc_b 0.540 reliance +0.435
[cpu] ok     lsb_lr_m3_r0.98_s23                              50.9s  acc_a 0.975 acc_b 0.535 reliance +0.440
[cpu] ok     lsb_lr_m3_r0.95_s22                              56.2s  acc_a 0.965 acc_b 0.637 reliance +0.327
[cpu] ok     lsb_lr_m3_r0.95_s23                              59.1s  acc_a 0.961 acc_b 0.640 reliance +0.321
[cpu] ok     lsb_lr_m3_r0.995_s22                             21.3s  acc_a 0.994 acc_b 0.366 reliance +0.628
[cpu] ok     lsb_lr_m3_r0.99_s22                              28.5s  acc_a 0.990 acc_b 0.449 reliance +0.541
[cpu] ok     lsb_lr_m3_r0.995_s20                             24.9s  acc_a 0.993 acc_b 0.405 reliance +0.588
[cpu] ok     lsb_lr_m3_r0.99_s20                              33.0s  acc_a 0.985 acc_b 0.474 reliance +0.511
[cpu] ok     lsb_lr_m3_r0.995_s21                             28.9s  acc_a 0.992 acc_b 0.396 reliance +0.596
[cpu] ok     lsb_lr_m3_r0.99_s21                              35.9s  acc_a 0.985 acc_b 0.473 reliance +0.512
[cpu] ok     lsb_lr_m3_r0.995_s23                             28.1s  acc_a 0.991 acc_b 0.395 reliance +0.596
[cpu] ok     lsb_lr_m3_r0.99_s23                              41.6s  acc_a 0.982 acc_b 0.469 reliance +0.513
[cpu] ok     lsb_lr_m3_r0.998_s20                             16.4s  acc_a 0.998 acc_b 0.295 reliance +0.703
[cpu] ok     lsb_lr_m3_r0.998_s21                             16.3s  acc_a 0.997 acc_b 0.314 reliance +0.684
[cpu] ok     lsb_lr_m3_r1_s20                                 10.0s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r1_s21                                  9.6s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_lr_m3_r0.998_s22                             15.9s  acc_a 0.998 acc_b 0.272 reliance +0.726
[cpu] ok     lsb_lr_m3_r0.998_s23                             14.4s  acc_a 0.997 acc_b 0.290 reliance +0.707
[cpu] ok     lsb_lr_m3_r1_s22                                  8.7s  acc_a 1.000 acc_b 0.201 reliance +0.798
[cpu] ok     lsb_lr_m3_r1_s23                                  8.5s  acc_a 1.000 acc_b 0.200 reliance +0.800
[cpu] ok     lsb_svm_m0_r0.98_s21                             21.2s  acc_a 0.978 acc_b 0.427 reliance +0.550
[cpu] ok     lsb_svm_m0_r0.95_s21                             23.9s  acc_a 0.970 acc_b 0.650 reliance +0.320
[cpu] ok     lsb_svm_m0_r0.95_s23                             26.1s  acc_a 0.975 acc_b 0.739 reliance +0.236
[cpu] ok     lsb_svm_m0_r0.98_s23                             22.5s  acc_a 0.983 acc_b 0.593 reliance +0.390
[cpu] ok     lsb_svm_m0_r0.95_s20                             41.9s  acc_a 0.936 acc_b 0.506 reliance +0.430
[cpu] ok     lsb_svm_m0_r0.98_s20                             40.7s  acc_a 0.951 acc_b 0.379 reliance +0.572
[cpu] ok     lsb_svm_m0_r0.98_s22                             40.0s  acc_a 0.969 acc_b 0.440 reliance +0.529
[cpu] ok     lsb_svm_m0_r0.95_s22                             43.3s  acc_a 0.958 acc_b 0.640 reliance +0.318
[cpu] ok     lsb_svm_m0_r0.99_s21                             20.5s  acc_a 0.984 acc_b 0.322 reliance +0.661
[cpu] ok     lsb_svm_m0_r0.99_s23                             22.1s  acc_a 0.987 acc_b 0.466 reliance +0.521
[cpu] ok     lsb_svm_m0_r0.99_s20                             39.2s  acc_a 0.960 acc_b 0.335 reliance +0.625
[cpu] ok     lsb_svm_m0_r0.995_s21                            21.6s  acc_a 0.989 acc_b 0.269 reliance +0.720
[cpu] ok     lsb_svm_m0_r0.995_s23                            21.5s  acc_a 0.990 acc_b 0.358 reliance +0.632
[cpu] ok     lsb_svm_m0_r0.99_s22                             40.3s  acc_a 0.975 acc_b 0.322 reliance +0.653
[cpu] ok     lsb_svm_m0_r0.998_s21                            19.2s  acc_a 0.992 acc_b 0.230 reliance +0.762
[cpu] ok     lsb_svm_m0_r0.995_s20                            36.8s  acc_a 0.964 acc_b 0.321 reliance +0.644
[cpu] ok     lsb_svm_m0_r0.995_s22                            37.7s  acc_a 0.980 acc_b 0.290 reliance +0.689
[cpu] ok     lsb_svm_m0_r0.998_s20                            36.6s  acc_a 0.967 acc_b 0.307 reliance +0.660
[cpu] ok     lsb_svm_m0_r1_s21                                18.8s  acc_a 0.994 acc_b 0.212 reliance +0.782
[cpu] ok     lsb_svm_m0_r0.998_s23                            22.7s  acc_a 0.993 acc_b 0.285 reliance +0.708
[cpu] ok     lsb_svm_m0_r1_s23                                18.2s  acc_a 0.995 acc_b 0.209 reliance +0.787
[cpu] ok     lsb_svm_m0_r0.998_s22                            39.8s  acc_a 0.983 acc_b 0.267 reliance +0.716
[cpu] ok     lsb_svm_m1_r0.95_s21                             22.5s  acc_a 0.968 acc_b 0.655 reliance +0.313
[cpu] ok     lsb_svm_m0_r1_s20                                39.3s  acc_a 0.970 acc_b 0.304 reliance +0.666
[cpu] ok     lsb_svm_m0_r1_s22                                38.9s  acc_a 0.985 acc_b 0.249 reliance +0.736
[cpu] ok     lsb_svm_m1_r0.95_s23                             26.7s  acc_a 0.974 acc_b 0.739 reliance +0.235
[cpu] ok     lsb_svm_m1_r0.95_s20                             41.1s  acc_a 0.937 acc_b 0.527 reliance +0.410
[cpu] ok     lsb_svm_m1_r0.98_s21                             21.3s  acc_a 0.979 acc_b 0.452 reliance +0.527
[cpu] ok     lsb_svm_m1_r0.95_s22                             41.5s  acc_a 0.958 acc_b 0.650 reliance +0.308
[cpu] ok     lsb_svm_m1_r0.98_s23                             24.9s  acc_a 0.982 acc_b 0.595 reliance +0.387
[cpu] ok     lsb_svm_m1_r0.98_s20                             40.3s  acc_a 0.951 acc_b 0.366 reliance +0.585
[cpu] ok     lsb_svm_m1_r0.99_s21                             24.0s  acc_a 0.985 acc_b 0.329 reliance +0.655
[cpu] ok     lsb_svm_m1_r0.98_s22                             39.0s  acc_a 0.969 acc_b 0.432 reliance +0.537
[cpu] ok     lsb_svm_m1_r0.99_s23                             21.6s  acc_a 0.986 acc_b 0.494 reliance +0.492
[cpu] ok     lsb_svm_m1_r0.99_s20                             38.9s  acc_a 0.960 acc_b 0.334 reliance +0.626
[cpu] ok     lsb_svm_m1_r0.995_s21                            20.2s  acc_a 0.988 acc_b 0.268 reliance +0.721
[cpu] ok     lsb_svm_m1_r0.995_s23                            20.9s  acc_a 0.990 acc_b 0.363 reliance +0.627
[cpu] ok     lsb_svm_m1_r0.99_s22                             38.9s  acc_a 0.976 acc_b 0.321 reliance +0.655
[cpu] ok     lsb_svm_m1_r0.998_s21                            19.5s  acc_a 0.991 acc_b 0.232 reliance +0.760
[cpu] ok     lsb_svm_m1_r0.995_s20                            37.5s  acc_a 0.965 acc_b 0.318 reliance +0.647
[cpu] ok     lsb_svm_m1_r0.998_s23                            19.7s  acc_a 0.993 acc_b 0.291 reliance +0.702
[cpu] ok     lsb_svm_m1_r0.995_s22                            39.4s  acc_a 0.980 acc_b 0.290 reliance +0.690
[cpu] ok     lsb_svm_m1_r0.998_s20                            37.5s  acc_a 0.967 acc_b 0.306 reliance +0.661
[cpu] ok     lsb_svm_m1_r1_s21                                19.1s  acc_a 0.994 acc_b 0.212 reliance +0.782
[cpu] ok     lsb_svm_m1_r1_s23                                19.5s  acc_a 0.996 acc_b 0.208 reliance +0.787
[cpu] ok     lsb_svm_m1_r0.998_s22                            39.0s  acc_a 0.983 acc_b 0.266 reliance +0.717
[cpu] ok     lsb_svm_m2_r0.95_s21                             23.2s  acc_a 0.968 acc_b 0.645 reliance +0.323
[cpu] ok     lsb_svm_m1_r1_s20                                43.3s  acc_a 0.970 acc_b 0.302 reliance +0.668
[cpu] ok     lsb_svm_m2_r0.95_s23                             25.4s  acc_a 0.975 acc_b 0.743 reliance +0.232
[cpu] ok     lsb_svm_m1_r1_s22                                41.6s  acc_a 0.985 acc_b 0.248 reliance +0.737
[cpu] ok     lsb_svm_m2_r0.98_s21                             21.0s  acc_a 0.979 acc_b 0.441 reliance +0.539
[cpu] ok     lsb_svm_m2_r0.95_s20                             42.8s  acc_a 0.936 acc_b 0.530 reliance +0.406
[cpu] ok     lsb_svm_m2_r0.95_s22                             40.2s  acc_a 0.957 acc_b 0.655 reliance +0.302
[cpu] ok     lsb_svm_m2_r0.98_s20                             38.7s  acc_a 0.953 acc_b 0.365 reliance +0.587
[cpu] ok     lsb_svm_m2_r0.98_s23                             25.1s  acc_a 0.983 acc_b 0.602 reliance +0.381
[cpu] ok     lsb_svm_m2_r0.99_s21                             22.8s  acc_a 0.984 acc_b 0.327 reliance +0.657
[cpu] ok     lsb_svm_m2_r0.99_s23                             21.0s  acc_a 0.987 acc_b 0.457 reliance +0.530
[cpu] ok     lsb_svm_m2_r0.98_s22                             40.2s  acc_a 0.970 acc_b 0.429 reliance +0.540
[cpu] ok     lsb_svm_m2_r0.995_s21                            19.8s  acc_a 0.989 acc_b 0.266 reliance +0.723
[cpu] ok     lsb_svm_m2_r0.99_s20                             38.2s  acc_a 0.962 acc_b 0.336 reliance +0.626
[cpu] ok     lsb_svm_m2_r0.99_s22                             38.6s  acc_a 0.975 acc_b 0.320 reliance +0.655
[cpu] ok     lsb_svm_m2_r0.995_s23                            20.4s  acc_a 0.991 acc_b 0.368 reliance +0.623
[cpu] ok     lsb_svm_m2_r0.998_s21                            19.0s  acc_a 0.992 acc_b 0.231 reliance +0.761
[cpu] ok     lsb_svm_m2_r0.995_s20                            39.2s  acc_a 0.966 acc_b 0.323 reliance +0.643
[cpu] ok     lsb_svm_m2_r0.998_s23                            19.5s  acc_a 0.993 acc_b 0.286 reliance +0.707
[cpu] ok     lsb_svm_m2_r0.995_s22                            38.7s  acc_a 0.980 acc_b 0.288 reliance +0.691
[cpu] ok     lsb_svm_m2_r1_s21                                20.0s  acc_a 0.994 acc_b 0.211 reliance +0.783
[cpu] ok     lsb_svm_m2_r0.998_s20                            38.3s  acc_a 0.967 acc_b 0.305 reliance +0.662
[cpu] ok     lsb_svm_m2_r1_s23                                22.6s  acc_a 0.995 acc_b 0.207 reliance +0.788
[cpu] ok     lsb_svm_m2_r0.998_s22                            39.2s  acc_a 0.983 acc_b 0.265 reliance +0.718
[cpu] ok     lsb_svm_m2_r1_s20                                37.1s  acc_a 0.973 acc_b 0.304 reliance +0.669
[cpu] ok     lsb_svm_m3_r0.95_s21                             22.9s  acc_a 0.970 acc_b 0.646 reliance +0.324
[cpu] ok     lsb_svm_m2_r1_s22                                37.8s  acc_a 0.985 acc_b 0.250 reliance +0.735
[cpu] ok     lsb_svm_m3_r0.95_s23                             25.9s  acc_a 0.975 acc_b 0.743 reliance +0.232
[cpu] ok     lsb_svm_m3_r0.95_s20                             40.7s  acc_a 0.938 acc_b 0.539 reliance +0.399
[cpu] ok     lsb_svm_m3_r0.98_s21                             22.4s  acc_a 0.977 acc_b 0.439 reliance +0.538
[cpu] ok     lsb_svm_m3_r0.98_s23                             23.4s  acc_a 0.982 acc_b 0.595 reliance +0.387
[cpu] ok     lsb_svm_m3_r0.95_s22                             42.9s  acc_a 0.960 acc_b 0.652 reliance +0.308
[cpu] ok     lsb_svm_m3_r0.99_s21                             19.9s  acc_a 0.985 acc_b 0.322 reliance +0.663
[cpu] ok     lsb_svm_m3_r0.98_s22                             39.8s  acc_a 0.969 acc_b 0.428 reliance +0.541
[cpu] ok     lsb_svm_m3_r0.98_s20                             43.0s  acc_a 0.954 acc_b 0.371 reliance +0.582
[cpu] ok     lsb_svm_m3_r0.99_s23                             21.3s  acc_a 0.987 acc_b 0.462 reliance +0.526
[cpu] ok     lsb_svm_m3_r0.995_s21                            21.9s  acc_a 0.988 acc_b 0.259 reliance +0.729
[cpu] ok     lsb_svm_m3_r0.99_s20                             39.5s  acc_a 0.960 acc_b 0.336 reliance +0.624
[cpu] ok     lsb_svm_m3_r0.99_s22                             39.3s  acc_a 0.976 acc_b 0.334 reliance +0.642
[cpu] ok     lsb_svm_m3_r0.995_s23                            19.9s  acc_a 0.990 acc_b 0.365 reliance +0.625
[cpu] ok     lsb_svm_m3_r0.998_s21                            19.2s  acc_a 0.992 acc_b 0.232 reliance +0.760
[cpu] ok     lsb_svm_m3_r0.995_s20                            37.3s  acc_a 0.965 acc_b 0.320 reliance +0.644
[cpu] ok     lsb_svm_m3_r0.995_s22                            37.8s  acc_a 0.980 acc_b 0.292 reliance +0.688
[cpu] ok     lsb_svm_m3_r0.998_s23                            19.6s  acc_a 0.993 acc_b 0.283 reliance +0.710
[cpu] ok     lsb_svm_m3_r0.998_s20                            36.7s  acc_a 0.967 acc_b 0.311 reliance +0.656
[cpu] ok     lsb_svm_m3_r1_s21                                18.0s  acc_a 0.994 acc_b 0.213 reliance +0.781
[cpu] ok     lsb_svm_m3_r1_s23                                18.0s  acc_a 0.996 acc_b 0.208 reliance +0.788
[cpu] ok     lsb_svm_m3_r0.998_s22                            37.5s  acc_a 0.983 acc_b 0.268 reliance +0.714
[cpu] ok     lsb_svm_m3_r1_s20                                32.9s  acc_a 0.969 acc_b 0.303 reliance +0.666
[cpu] ok     lsb_svm_m3_r1_s22                                34.1s  acc_a 0.985 acc_b 0.248 reliance +0.737
finished in 40.2 min: {'ok': 960}
== zoo.py exit 0
2.2G	artifacts/zoo_test2
== count check (expect 960)
artifacts/zoo_test2: 960 / 960 models finished for seeds [20, 21, 22, 23]
== summary (zoo-level accuracy / reliance only; no probes, no detector)
# Test zoo 2 (seeds 20-23, learned-probe test) — reliance vs rho

reliance = acc A − acc B. Mean ± std over all models in each cell (pilot: one model per seed, each seed with its own mapping; zoo: every seed × every mapping).

## colour: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.053 ± 0.010 | 0.132 ± 0.036 | 0.214 ± 0.053 | 0.390 ± 0.096 | 0.719 ± 0.077 | 0.800 ± 0.000 |
| lr | 0.102 ± 0.017 | 0.165 ± 0.031 | 0.243 ± 0.033 | 0.342 ± 0.027 | 0.519 ± 0.033 | 0.752 ± 0.055 |
| mlp | 0.125 ± 0.013 | 0.242 ± 0.019 | 0.383 ± 0.033 | 0.550 ± 0.059 | 0.699 ± 0.025 | 0.789 ± 0.006 |
| resnet_linear | 0.137 ± 0.013 | 0.223 ± 0.025 | 0.323 ± 0.035 | 0.431 ± 0.074 | 0.599 ± 0.050 | 0.763 ± 0.014 |
| svm | 0.108 ± 0.030 | 0.187 ± 0.074 | 0.265 ± 0.131 | 0.351 ± 0.199 | 0.432 ± 0.262 | 0.477 ± 0.288 |

## colour: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.99 / 0.94 / 0.05 | 0.99 / 0.86 / 0.14 | 1.00 / 0.78 / 0.24 | 1.00 / 0.61 / 0.46 | 1.00 / 0.28 / 0.88 | 1.00 / 0.20 / 1.00 |
| lr | 0.99 / 0.89 / 0.11 | 0.99 / 0.83 / 0.19 | 1.00 / 0.75 / 0.28 | 1.00 / 0.65 / 0.41 | 1.00 / 0.48 / 0.64 | 1.00 / 0.25 / 0.94 |
| mlp | 0.99 / 0.86 / 0.13 | 0.99 / 0.75 / 0.27 | 0.99 / 0.61 / 0.43 | 0.99 / 0.44 / 0.64 | 1.00 / 0.30 / 0.83 | 1.00 / 0.21 / 0.98 |
| resnet_linear | 0.99 / 0.85 / 0.14 | 0.99 / 0.77 / 0.25 | 0.99 / 0.67 / 0.37 | 1.00 / 0.56 / 0.50 | 1.00 / 0.40 / 0.72 | 1.00 / 0.24 / 0.94 |
| svm | 0.98 / 0.88 / 0.13 | 0.99 / 0.80 / 0.23 | 0.99 / 0.73 / 0.33 | 0.99 / 0.64 / 0.43 | 0.99 / 0.56 / 0.54 | 0.99 / 0.52 / 0.59 |

## lsb: reliance

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 0.042 ± 0.008 | 0.090 ± 0.020 | 0.160 ± 0.051 | 0.278 ± 0.058 | 0.587 ± 0.116 | 0.799 ± 0.001 |
| lr | 0.325 ± 0.003 | 0.439 ± 0.007 | 0.516 ± 0.017 | 0.600 ± 0.018 | 0.703 ± 0.016 | 0.800 ± 0.000 |
| mlp | 0.104 ± 0.010 | 0.212 ± 0.025 | 0.338 ± 0.050 | 0.497 ± 0.043 | 0.653 ± 0.022 | 0.790 ± 0.009 |
| resnet_linear | 0.009 ± 0.010 | 0.011 ± 0.012 | 0.011 ± 0.012 | 0.012 ± 0.013 | 0.012 ± 0.014 | 0.012 ± 0.014 |
| svm | 0.319 ± 0.063 | 0.511 ± 0.074 | 0.613 ± 0.057 | 0.671 ± 0.038 | 0.711 ± 0.036 | 0.743 ± 0.048 |

## lsb: acc A / acc B / cue-follow C (means)

| Target | ρ=0.95 | ρ=0.98 | ρ=0.99 | ρ=0.995 | ρ=0.998 | ρ=1 |
|---|---|---|---|---|---|---|
| cnn | 1.00 / 0.95 / 0.05 | 1.00 / 0.91 / 0.10 | 1.00 / 0.84 / 0.19 | 1.00 / 0.72 / 0.33 | 1.00 / 0.41 / 0.72 | 1.00 / 0.20 / 1.00 |
| lr | 0.96 / 0.64 / 0.38 | 0.98 / 0.54 / 0.51 | 0.99 / 0.47 / 0.60 | 0.99 / 0.39 / 0.72 | 1.00 / 0.29 / 0.86 | 1.00 / 0.20 / 1.00 |
| mlp | 0.99 / 0.88 / 0.12 | 0.99 / 0.78 / 0.25 | 0.99 / 0.66 / 0.40 | 1.00 / 0.50 / 0.60 | 1.00 / 0.34 / 0.80 | 1.00 / 0.21 / 0.99 |
| resnet_linear | 0.96 / 0.95 / 0.01 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 | 0.96 / 0.95 / 0.02 |
| svm | 0.96 / 0.64 / 0.41 | 0.97 / 0.46 / 0.65 | 0.98 / 0.36 / 0.77 | 0.98 / 0.31 / 0.84 | 0.98 / 0.27 / 0.89 | 0.99 / 0.24 / 0.93 |

![reliance](reliance_vs_rho.png)
![acc_b](acc_vs_rho.png)
![cue_follow_c](cue_follow_vs_rho.png)
![reliance zoom](reliance_vs_rho_zoom.png)

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (960 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 47 | 31.2 | 60.3 | 8.3 |
| cnn | cuda:1 | 50 | 29.8 | 69.7 | 7.9 |
| cnn | cuda:2 | 47 | 31.3 | 65.6 | 8.3 |
| cnn | cuda:3 | 48 | 30.5 | 61.6 | 8.1 |
| lr | cpu | 192 | 46.3 | 111.4 | 12.3 |
| mlp | cuda:0 | 43 | 17.1 | 34.0 | 4.6 |
| mlp | cuda:1 | 48 | 14.9 | 29.9 | 4.0 |
| mlp | cuda:2 | 51 | 14.2 | 34.1 | 3.8 |
| mlp | cuda:3 | 50 | 14.6 | 41.2 | 3.9 |
| resnet_linear | cuda:0 | 50 | 17.2 | 30.9 | 4.6 |
| resnet_linear | cuda:1 | 47 | 17.7 | 36.7 | 4.7 |
| resnet_linear | cuda:2 | 47 | 18.1 | 32.3 | 4.8 |
| resnet_linear | cuda:3 | 48 | 17.6 | 36.3 | 4.7 |
| svm | cpu | 192 | 53.5 | 131.0 | 14.3 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

960 models summarised from `artifacts/zoo_test2`.

written to results/zoo_test2
```

</details>

## 2026-11-16 19:51 — CIFAR-10 on Cloud Run: upload, deploy, check (mac → asia-south2)

- Uploaded `artifacts/cifar/cifar.npz` (rebuilt from the official archive) and
  `artifacts/torch/hub/checkpoints/resnet18-f37072fd.pth` to `gs://smai-probes-idk/artifacts/`.
- `gcloud beta run jobs deploy cifar --source . ...` (cloud/CIFAR.md §3): build OK, job `cifar` created.
- `STAGE=check` (execution cifar-d9p5x, 1/1 succeeded): `NVIDIA RTX PRO 6000 Blackwell Server Edition
  (12, 0)`, torch 2.8.0+cu128, CUDA driver 13.0, `GPU CHECK: OK`, bucket writable, data checks
  ALL CHECKS PASSED inside the container.
- `STAGE=pilot` started (execution cifar-n6q2g): stage 1 + stage 2 ρ sweep
  0.2–1.0, kinds cnn / mlp / resnet_linear, pilot seeds 100–102.
- Pilot finished (cifar-n6q2g, 1/1 succeeded, ~13 min): stage 1 24 ok, stage 2 198 ok ("finished in
  7.7 min: {'ok': 198}"). Summaries copied to `results/cifar/pilot_stage{1,2}/`; analysis in progress.md.
- Zoo (execution cifar-95grl, 3 tasks, all succeeded): 14:51 → 15:21 UTC (30 min), 1,728 / 1,728 metrics.json
  in `gs://smai-probes-idk/artifacts/cifar_zoo`, 0 error.txt. Grid {0.6, 0.8, 0.9, 0.95, 0.98, 1.0},
  seeds 0-7 + 16-19, cnn / mlp cap 30. Then STAGE=zoo_summary, descriptors, tune started.
- zoo_summary (cifar-rln2r), descriptors (cifar-sjt9m: 864/864 per family, 500 s), tune (cifar-wvrsb:
  dev seeds 0-7, 480 dev / 240 test models per family, "test seeds not touched"), all succeeded.
  Results copied to `results/cifar/{zoo,final}/`.

## 2026-11-16 — CIFAR classical targets (mac smoke + cloud zoo top-up)

- Mac: `SP_DATASET=cifar scripts/zoo.py --seeds 0 --kinds lr svm --rhos 0.9 --cpu-workers 6 --threads 1`
  → 16/16 ok in 2.0 min. Reliance at ρ 0.9: colour lr 0.59, colour svm 0.66, lsb lr 0.69, lsb svm 0.01
  (acc A 0.46: this seed's SVM ignores LSB). lsb lr: lbfgs ConvergenceWarning at max_iter 300 (as on MNIST).
- Cloud: job redeployed with KINDS = all five, `STAGE=zoo` on 3 tasks (neural models skipped).
- Classical zoo (cifar-lxcqk, 3 tasks, 16 CPU workers each): 16:42 → 17:37 UTC; per task "384 to run (0 GPU,
  384 CPU), 576 already done", e.g. task 0 "finished in 43.4 min: {'ok': 375, 'failed': 9}". 21 failures in
  total (19 colour, mostly svm; 2 lsb lr), all "worker process died ... exit codes [-9 ...]" = OOM at 16
  workers × 80 GiB. 2,859 / 2,880 metrics.json. Default CPU_WORKERS lowered to 6; the 21 are rerun with
  CPU_WORKERS=6 (1 task), then zoo_summary, descriptors, tune (5 kinds) and dev tiers.
- Retrain (cifar-ddbdd, CPU_WORKERS=6): "21 to run ... finished in 30 min: {'ok': 21}", 2,880 metrics.json.
  zoo_summary (cifar-p4sjj), descriptors (cifar-zrz7n), tune (cifar-tz5cj: 800 dev / 400 test models per
  family), dev tiers (cifar-ndsz9, 18:24 → ~19:55 UTC) all succeeded. Results in `results/cifar/{zoo,final,
  detector/tiers}`; the neural-only dev run kept as `results/cifar/detector/tiers_neural_only/`.
- CIFAR `STAGE=test` (cifar-r4lqp): locked seeds 16-19 scored once, 400 test models per family; `results/cifar/final/`.

## 2026-11-17 — CIFAR learned probes (cloud chain started)

- `--rhos` for learn_probes.py / eval_learned.py; Mac smoke on the 16-model classical CIFAR zoo (lsb, 1 epoch,
  eval with results/cifar/final/chosen_hparams.json) ok; 138 tests pass.
- Cloud: redeploy, STAGE=zoo seeds 20-23 → artifacts/cifar_zoo_test2, STAGE=learn (15 tasks), STAGE=learn_test.
- cifar-5fmfd (test zoo, 3 tasks): 959/960, 1 OOM (lsb_lr_m1_r0.9_s23, -9). cifar-n2sp6 (learn, 15 tasks): 15/15,
  21:03 → ~22:00 UTC. cifar-ntqg6 (learn_test): refused, "test zoo has 959 / 960" — nothing scored.
  Retrain of the 1 model with CPU_WORKERS=2, then learn_test, started. Validation summary:
  `results/cifar/learned/SUMMARY_eval_s16-19.md`.
- cifar-q5vx6: test zoo 960/960. cifar-f8cjw (learn_test): 15/15 scored once on seeds 20-23; summary `results/cifar/learned/SUMMARY_eval_s20-23.md`.

## 2026-11-17 01:40 — Learned probes, whole node: configs/learned_runs/neural_only.txt (job 86436)

- node: gnode090; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: e48250f
- command: `slurm/learn_probes_node.sbatch`
- finished: 2026-11-17 01:57, 17 min, exit status 0

<details><summary>full output</summary>

```
== GPU diagnostics: gnode090, job 86436, Tue Nov 17 01:40:27 AM IST 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-203-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-15b85cd7-fe27-f011-7abf-6d53e71660f6
1, 00000000:03:00.0, GPU-f5a5b47f-d451-eda7-e672-e0e08178c7ff
2, 00000000:82:00.0, GPU-690ecb12-57fb-f166-6516-dc3c387bbcc7
3, 00000000:83:00.0, GPU-aad7c930-6294-79a0-2e96-7ed54bf3007e
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.211.01  Tue Nov 25 16:36:36 UTC 2025
nvidia_uvm           1757184  8
nvidia_drm            110592  0
nvidia_modeset       1540096  1 nvidia_drm
nvidia              90501120  78 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Nov  6 16:47 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Nov  6 16:47 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Nov  6 16:47 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Nov  6 16:47 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Nov  6 16:47 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Nov  6 16:47 /dev/nvidia-modeset
crw-rw-rw- 1 root root 510,   0 Nov  6 16:47 /dev/nvidia-uvm
crw-rw-rw- 1 root root 510,   1 Nov  6 16:47 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 235, 1 Nov  6 16:47 nvidia-cap1
cr--r--r-- 1 root root 235, 2 Nov  6 16:47 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7JZR27600/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (12426.7)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (2475.4)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (6338.9)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-46788.9)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (10955.2)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode090
== 3 run(s) to do on 4 GPU(s)
== 01:40:41 start lsb_generator_k64_neural on GPU 0 -> results/learned/lsb_generator_k64_neural (extra: --kinds cnn mlp resnet_linear) (log logs/slurm/learn-86436-lsb_generator_k64_neural.txt)
== 01:40:41 start lsb_generator_k64_neural_seed1 on GPU 1 -> results/learned/lsb_generator_k64_neural_seed1 (extra: --kinds cnn mlp resnet_linear --seed 1) (log logs/slurm/learn-86436-lsb_generator_k64_neural_seed1.txt)
== 01:40:41 start lsb_generator_k64_neural_seed2 on GPU 2 -> results/learned/lsb_generator_k64_neural_seed2 (extra: --kinds cnn mlp resnet_linear --seed 2) (log logs/slurm/learn-86436-lsb_generator_k64_neural_seed2.txt)
== 01:52:41 lsb_generator_k64_neural_seed1 finished on GPU 1, exit 0
   last lines of logs/slurm/learn-86436-lsb_generator_k64_neural_seed1.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_neural_seed1/eval_s16-19
== 01:53:21 lsb_generator_k64_neural_seed2 finished on GPU 2, exit 0
   last lines of logs/slurm/learn-86436-lsb_generator_k64_neural_seed2.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_neural_seed2/eval_s16-19
== 01:57:41 lsb_generator_k64_neural finished on GPU 0, exit 0
   last lines of logs/slurm/learn-86436-lsb_generator_k64_neural.txt:
     | random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
     | random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
     
     written to results/learned/lsb_generator_k64_neural/eval_s16-19
== all runs done; failed: []
```

</details>

## 2026-11-17 01:57 — Learned probes, FINAL TEST on seeds 20-23 (41 runs) (job 86458)

- node: gnode050; GPUs: 0,1,2,3; CPUs: 38
- GPU model: 4 NVIDIA GeForce RTX 2080 Ti
- git commit: e48250f
- command: `slurm/eval_test2.sbatch `
- finished: 2026-11-17 03:42, 104 min, exit status 0

<details><summary>full output</summary>

```
== run selection: every results/learned/<run> with eval_s16-19/results.json, minus *_limit* pilots -> 41 runs
   results/learned/colour_direct_k128
   results/learned/colour_direct_k16
   results/learned/colour_direct_k64
   results/learned/colour_direct_k64_noquant
   results/learned/colour_direct_k64_seed1
   results/learned/colour_direct_k64_seed2
   results/learned/colour_generator_k128
   results/learned/colour_generator_k16
   results/learned/colour_generator_k64
   results/learned/colour_generator_k64_noquant
   results/learned/colour_generator_k64_paperhead
   results/learned/colour_generator_k64_paperhead_nostop
   results/learned/colour_generator_k64_paperhead_nostop_nowd
   results/learned/colour_generator_k64_seed1
   results/learned/colour_generator_k64_seed2
   results/learned/colour_probegen_k64
   results/learned/colour_probegen_k64_paper
   results/learned/colour_probegen_k64_paper_nostop
   results/learned/colour_probegen_k64_paper_nostop_nowd
   results/learned/colour_probegen_k64_paper_seed1
   results/learned/colour_probegen_k64_paper_seed2
   results/learned/lsb_direct_k128
   results/learned/lsb_direct_k16
   results/learned/lsb_direct_k64
   results/learned/lsb_direct_k64_noquant
   results/learned/lsb_direct_k64_seed1
   results/learned/lsb_direct_k64_seed2
   results/learned/lsb_generator_k128
   results/learned/lsb_generator_k16
   results/learned/lsb_generator_k64
   results/learned/lsb_generator_k64_neural
   results/learned/lsb_generator_k64_neural_seed1
   results/learned/lsb_generator_k64_neural_seed2
   results/learned/lsb_generator_k64_noquant
   results/learned/lsb_generator_k64_paperhead
   results/learned/lsb_generator_k64_seed1
   results/learned/lsb_generator_k64_seed2
   results/learned/lsb_probegen_k64
   results/learned/lsb_probegen_k64_paper
   results/learned/lsb_probegen_k64_paper_seed1
   results/learned/lsb_probegen_k64_paper_seed2
== test zoo check (expect 960)
artifacts/zoo_test2: 960 / 960 models finished for seeds [20, 21, 22, 23]
== GPU diagnostics: gnode050, job 86458, Tue Nov 17 01:58:06 AM IST 2026
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3 SLURM_STEP_GPUS=unset GPU_DEVICE_ORDINAL=unset
-- system: Ubuntu 22.04.5 LTS, kernel 5.15.0-194-generic, glibc 2.35, slurm 26.05.3
-- nvidia-smi
index, name, driver_version, compute_mode, persistence_mode, memory.used [MiB], memory.total [MiB]
0, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
1, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
2, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
3, NVIDIA GeForce RTX 2080 Ti, 570.211.01, Default, Disabled, 0 MiB, 11264 MiB
0, 00000000:02:00.0, GPU-8912752d-62b1-f1f6-6ea8-5f9cc6482c4b
1, 00000000:03:00.0, GPU-467e72e9-b049-e67b-29e1-64913cfe1ba8
2, 00000000:82:00.0, GPU-1f9a02d1-f203-8de2-79d1-635cc93fa9b8
3, 00000000:83:00.0, GPU-1cd7286e-1877-c9ee-dc35-81018ddf376d
gpu_uuid, pid, used_gpu_memory [MiB]
-- driver
NVRM version: NVIDIA UNIX x86_64 Kernel Module  570.211.01  Tue Nov 25 16:36:36 UTC 2025
nvidia_uvm           1748992  8
nvidia_drm            110592  0
nvidia_modeset       1540096  1 nvidia_drm
nvidia              90501120  78 nvidia_uvm,nvidia_modeset
-- device files
crw-rw-rw- 1 root root 195,   0 Oct  1 11:06 /dev/nvidia0
crw-rw-rw- 1 root root 195,   1 Oct  1 11:06 /dev/nvidia1
crw-rw-rw- 1 root root 195,   2 Oct  1 11:06 /dev/nvidia2
crw-rw-rw- 1 root root 195,   3 Oct  1 11:06 /dev/nvidia3
crw-rw-rw- 1 root root 195, 255 Oct  1 11:06 /dev/nvidiactl
crw-rw-rw- 1 root root 195, 254 Oct  1 11:06 /dev/nvidia-modeset
crw-rw-rw- 1 root root 510,   0 Oct  1 11:06 /dev/nvidia-uvm
crw-rw-rw- 1 root root 510,   1 Oct  1 11:06 /dev/nvidia-uvm-tools

/dev/nvidia-caps:
total 0
cr-------- 1 root root 235, 1 Oct  1 11:06 nvidia-cap1
cr--r--r-- 1 root root 235, 2 Oct  1 11:06 nvidia-cap2
-- limits (address-space / memory limits can break CUDA init)
ulimit -v (virtual memory): unlimited   ulimit -l (locked): unlimited   ulimit -n: 131072
-- cgroup
0::/system.slice/slurmstepd.scope/s3Z9M7K0QP7600/step_batch/user/task_0
-- environment
CUDA_VISIBLE_DEVICES=0,1,2,3
TORCH_HOME=/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/artifacts/torch
OMP_NUM_THREADS=2
-- python / torch
CUDA_VISIBLE_DEVICES=0,1,2,3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 4 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
  CUDA device 1 = PCI 0000:03:00.0
  CUDA device 2 = PCI 0000:82:00.0
  CUDA device 3 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 4 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5), NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-12414.5)
GPU CHECK: OK
== end of GPU diagnostics (status 0)
(whole-job check status 0 -- the per-GPU tests below decide which GPUs are used)
== GPU test: CUDA_VISIBLE_DEVICES=0
CUDA_VISIBLE_DEVICES=0 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:02:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-33711.3)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=1
CUDA_VISIBLE_DEVICES=1 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:03:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (-49049.5)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=2
CUDA_VISIBLE_DEVICES=2 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:82:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (35447.1)
GPU CHECK: OK
== GPU test: CUDA_VISIBLE_DEVICES=3
CUDA_VISIBLE_DEVICES=3 SLURM_JOB_GPUS=0,1,2,3
open() test: nvidia-modeset=ok nvidia-uvm=ok nvidia-uvm-tools=ok nvidia0=ok nvidia1=ok nvidia2=ok nvidia3=ok nvidiactl=ok
cuInit(0) = 0 (CUDA_SUCCESS)
driver API: 1 device(s), CUDA driver version 12.8
  CUDA device 0 = PCI 0000:83:00.0
torch 2.5.1+cu118 built for CUDA 11.8
torch sees 1 device(s): NVIDIA GeForce RTX 2080 Ti (7, 5)
matmul on cuda ok (9932.6)
GPU CHECK: OK
== working GPUs: [0 1 2 3] of [0 1 2 3] on gnode050
== 41 run(s) to score on 4 GPU(s)
== 01:58:20 start colour_direct_k128 on GPU 0 (log logs/slurm/evaltest2-86458-colour_direct_k128.txt)
== 01:58:20 start colour_direct_k16 on GPU 1 (log logs/slurm/evaltest2-86458-colour_direct_k16.txt)
== 01:58:20 start colour_direct_k64 on GPU 2 (log logs/slurm/evaltest2-86458-colour_direct_k64.txt)
== 01:58:20 start colour_direct_k64_noquant on GPU 3 (log logs/slurm/evaltest2-86458-colour_direct_k64_noquant.txt)
== 02:04:40 colour_direct_k16 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.650 / 0.877 | 0.250 / 0.833 | 0.825 / 0.895 | 0.950 / 0.838 | 0.237 / 0.628 |
     
     written to results/learned/colour_direct_k16/eval_s20-23
== 02:04:40 start colour_direct_k64_seed1 on GPU 1 (log logs/slurm/evaltest2-86458-colour_direct_k64_seed1.txt)
== 02:11:40 colour_direct_k64_noquant finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_direct_k64_noquant/eval_s20-23
== 02:11:40 start colour_direct_k64_seed2 on GPU 3 (log logs/slurm/evaltest2-86458-colour_direct_k64_seed2.txt)
== 02:12:00 colour_direct_k64 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_direct_k64/eval_s20-23
== 02:12:00 start colour_generator_k128 on GPU 2 (log logs/slurm/evaltest2-86458-colour_generator_k128.txt)
== 02:17:40 colour_direct_k64_seed1 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_direct_k64_seed1/eval_s20-23
== 02:17:40 start colour_generator_k16 on GPU 1 (log logs/slurm/evaltest2-86458-colour_generator_k16.txt)
== 02:22:40 colour_generator_k16 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.650 / 0.877 | 0.250 / 0.833 | 0.825 / 0.895 | 0.950 / 0.838 | 0.237 / 0.628 |
     
     written to results/learned/colour_generator_k16/eval_s20-23
== 02:22:40 start colour_generator_k64 on GPU 1 (log logs/slurm/evaltest2-86458-colour_generator_k64.txt)
== 02:23:20 colour_direct_k128 finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.875 / 0.931 | 0.312 / 0.792 | 0.900 / 0.883 | 0.988 / 0.865 | 0.388 / 0.641 |
     
     written to results/learned/colour_direct_k128/eval_s20-23
== 02:23:20 start colour_generator_k64_noquant on GPU 0 (log logs/slurm/evaltest2-86458-colour_generator_k64_noquant.txt)
== 02:25:00 colour_direct_k64_seed2 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_direct_k64_seed2/eval_s20-23
== 02:25:00 start colour_generator_k64_paperhead on GPU 3 (log logs/slurm/evaltest2-86458-colour_generator_k64_paperhead.txt)
== 02:35:20 colour_generator_k64 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64/eval_s20-23
== 02:35:20 start colour_generator_k64_paperhead_nostop on GPU 1 (log logs/slurm/evaltest2-86458-colour_generator_k64_paperhead_nostop.txt)
== 02:36:00 colour_generator_k64_noquant finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64_noquant/eval_s20-23
== 02:36:00 start colour_generator_k64_paperhead_nostop_nowd on GPU 0 (log logs/slurm/evaltest2-86458-colour_generator_k64_paperhead_nostop_nowd.txt)
== 02:36:40 colour_generator_k128 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.875 / 0.931 | 0.312 / 0.792 | 0.900 / 0.883 | 0.988 / 0.865 | 0.388 / 0.641 |
     
     written to results/learned/colour_generator_k128/eval_s20-23
== 02:36:40 start colour_generator_k64_seed1 on GPU 2 (log logs/slurm/evaltest2-86458-colour_generator_k64_seed1.txt)
== 02:38:20 colour_generator_k64_paperhead finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64_paperhead/eval_s20-23
== 02:38:20 start colour_generator_k64_seed2 on GPU 3 (log logs/slurm/evaltest2-86458-colour_generator_k64_seed2.txt)
== 02:48:40 colour_generator_k64_paperhead_nostop finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64_paperhead_nostop/eval_s20-23
== 02:48:40 start colour_probegen_k64 on GPU 1 (log logs/slurm/evaltest2-86458-colour_probegen_k64.txt)
== 02:49:00 colour_generator_k64_paperhead_nostop_nowd finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64_paperhead_nostop_nowd/eval_s20-23
== 02:49:00 start colour_probegen_k64_paper on GPU 0 (log logs/slurm/evaltest2-86458-colour_probegen_k64_paper.txt)
== 02:50:00 colour_generator_k64_seed1 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64_seed1/eval_s20-23
== 02:50:00 start colour_probegen_k64_paper_nostop on GPU 2 (log logs/slurm/evaltest2-86458-colour_probegen_k64_paper_nostop.txt)
== 02:51:20 colour_generator_k64_seed2 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_generator_k64_seed2/eval_s20-23
== 02:51:20 start colour_probegen_k64_paper_nostop_nowd on GPU 3 (log logs/slurm/evaltest2-86458-colour_probegen_k64_paper_nostop_nowd.txt)
== 03:01:21 colour_probegen_k64 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_probegen_k64/eval_s20-23
== 03:01:21 start colour_probegen_k64_paper_seed1 on GPU 1 (log logs/slurm/evaltest2-86458-colour_probegen_k64_paper_seed1.txt)
== 03:02:21 colour_probegen_k64_paper finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_probegen_k64_paper/eval_s20-23
== 03:02:21 start colour_probegen_k64_paper_seed2 on GPU 0 (log logs/slurm/evaltest2-86458-colour_probegen_k64_paper_seed2.txt)
== 03:03:21 colour_probegen_k64_paper_nostop finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_probegen_k64_paper_nostop/eval_s20-23
== 03:03:21 start lsb_direct_k128 on GPU 2 (log logs/slurm/evaltest2-86458-lsb_direct_k128.txt)
== 03:04:41 colour_probegen_k64_paper_nostop_nowd finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_probegen_k64_paper_nostop_nowd/eval_s20-23
== 03:04:41 start lsb_direct_k16 on GPU 3 (log logs/slurm/evaltest2-86458-lsb_direct_k16.txt)
== 03:08:41 lsb_direct_k16 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.900 / 0.830 | 1.000 / 0.706 | 0.963 / 0.909 | 1.000 / -0.109 | 0.938 / 0.931 |
     
     written to results/learned/lsb_direct_k16/eval_s20-23
== 03:08:41 start lsb_direct_k64 on GPU 3 (log logs/slurm/evaltest2-86458-lsb_direct_k64.txt)
== 03:12:41 lsb_direct_k128 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.917 | 1.000 / 0.922 | 1.000 / 0.958 | 1.000 / 0.600 | 1.000 / 0.968 |
     
     written to results/learned/lsb_direct_k128/eval_s20-23
== 03:12:41 start lsb_direct_k64_noquant on GPU 2 (log logs/slurm/evaltest2-86458-lsb_direct_k64_noquant.txt)
== 03:14:41 colour_probegen_k64_paper_seed1 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_probegen_k64_paper_seed1/eval_s20-23
== 03:14:41 lsb_direct_k64 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_direct_k64/eval_s20-23
== 03:14:41 start lsb_direct_k64_seed1 on GPU 1 (log logs/slurm/evaltest2-86458-lsb_direct_k64_seed1.txt)
== 03:14:41 start lsb_direct_k64_seed2 on GPU 3 (log logs/slurm/evaltest2-86458-lsb_direct_k64_seed2.txt)
== 03:16:01 colour_probegen_k64_paper_seed2 finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
     
     written to results/learned/colour_probegen_k64_paper_seed2/eval_s20-23
== 03:16:01 start lsb_generator_k128 on GPU 0 (log logs/slurm/evaltest2-86458-lsb_generator_k128.txt)
== 03:18:41 lsb_direct_k64_noquant finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_direct_k64_noquant/eval_s20-23
== 03:18:41 start lsb_generator_k16 on GPU 2 (log logs/slurm/evaltest2-86458-lsb_generator_k16.txt)
== 03:20:41 lsb_direct_k64_seed2 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_direct_k64_seed2/eval_s20-23
== 03:20:41 lsb_direct_k64_seed1 finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_direct_k64_seed1/eval_s20-23
== 03:20:41 start lsb_generator_k64 on GPU 3 (log logs/slurm/evaltest2-86458-lsb_generator_k64.txt)
== 03:20:41 start lsb_generator_k64_neural on GPU 1 (log logs/slurm/evaltest2-86458-lsb_generator_k64_neural.txt)
== 03:22:21 lsb_generator_k16 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.900 / 0.830 | 1.000 / 0.706 | 0.963 / 0.909 | 1.000 / -0.109 | 0.938 / 0.931 |
     
     written to results/learned/lsb_generator_k16/eval_s20-23
== 03:22:21 start lsb_generator_k64_neural_seed1 on GPU 2 (log logs/slurm/evaltest2-86458-lsb_generator_k64_neural_seed1.txt)
== 03:25:01 lsb_generator_k128 finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.917 | 1.000 / 0.922 | 1.000 / 0.958 | 1.000 / 0.600 | 1.000 / 0.968 |
     
     written to results/learned/lsb_generator_k128/eval_s20-23
== 03:25:01 start lsb_generator_k64_neural_seed2 on GPU 0 (log logs/slurm/evaltest2-86458-lsb_generator_k64_neural_seed2.txt)
== 03:26:41 lsb_generator_k64_neural finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_neural/eval_s20-23
== 03:26:41 lsb_generator_k64 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64/eval_s20-23
== 03:26:41 start lsb_generator_k64_noquant on GPU 1 (log logs/slurm/evaltest2-86458-lsb_generator_k64_noquant.txt)
== 03:26:41 start lsb_generator_k64_paperhead on GPU 3 (log logs/slurm/evaltest2-86458-lsb_generator_k64_paperhead.txt)
== 03:28:21 lsb_generator_k64_neural_seed1 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_neural_seed1/eval_s20-23
== 03:28:21 start lsb_generator_k64_seed1 on GPU 2 (log logs/slurm/evaltest2-86458-lsb_generator_k64_seed1.txt)
== 03:31:01 lsb_generator_k64_neural_seed2 finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_neural_seed2/eval_s20-23
== 03:31:01 start lsb_generator_k64_seed2 on GPU 0 (log logs/slurm/evaltest2-86458-lsb_generator_k64_seed2.txt)
== 03:32:41 lsb_generator_k64_paperhead finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_paperhead/eval_s20-23
== 03:32:41 lsb_generator_k64_noquant finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_noquant/eval_s20-23
== 03:32:41 start lsb_probegen_k64 on GPU 3 (log logs/slurm/evaltest2-86458-lsb_probegen_k64.txt)
== 03:32:41 start lsb_probegen_k64_paper on GPU 1 (log logs/slurm/evaltest2-86458-lsb_probegen_k64_paper.txt)
== 03:34:21 lsb_generator_k64_seed1 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_seed1/eval_s20-23
== 03:34:21 start lsb_probegen_k64_paper_seed1 on GPU 2 (log logs/slurm/evaltest2-86458-lsb_probegen_k64_paper_seed1.txt)
== 03:37:01 lsb_generator_k64_seed2 finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_generator_k64_seed2/eval_s20-23
== 03:37:01 start lsb_probegen_k64_paper_seed2 on GPU 0 (log logs/slurm/evaltest2-86458-lsb_probegen_k64_paper_seed2.txt)
== 03:38:41 lsb_probegen_k64_paper finished on GPU 1, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_probegen_k64_paper/eval_s20-23
== 03:38:41 lsb_probegen_k64 finished on GPU 3, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_probegen_k64/eval_s20-23
== 03:40:01 lsb_probegen_k64_paper_seed1 finished on GPU 2, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_probegen_k64_paper_seed1/eval_s20-23
== 03:42:21 lsb_probegen_k64_paper_seed2 finished on GPU 0, exit 0
     | random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
     
     written to results/learned/lsb_probegen_k64_paper_seed2/eval_s20-23
== all runs done; failed: []
== summary
written results/learned/SUMMARY_eval_s20-23.md
```

</details>

## 2026-11-17 · mac · CIFAR report figures + learned per-class heatmaps (no re-scoring)

```
SP_DATASET=cifar .venv/bin/python scripts/final_report.py --dir results/cifar/final
colour: 36 settings, 400 test models, 2000 replicates
lsb: 36 settings, 400 test models, 2000 replicates
written: results/cifar/final/bootstrap_scores.csv, bootstrap_diffs.csv, figures/*.png
.venv/bin/python scripts/learned_by_kind_fig.py
written results/learned/learned_by_kind_eval_s20-23.png
.venv/bin/python scripts/learned_by_kind_fig.py --root results/cifar/learned --title CIFAR-10
written results/cifar/learned/learned_by_kind_eval_s20-23.png
```

CIFAR paired logp - entropy (test 16-19): tier-0 mapping +0.11..+0.23 for every head and cue (CI > 0); colour
reliance tier 0 tie for lr/mlp, +0.04 rf, +0.18 mtl; tier 1 +0.15..+0.31; LSB reliance a tie except tier-1 lr (+0.16), rf (+0.06).


## 2026-11-19 · mac — explanation smoke runs (post-hoc, dev seeds; not results)

- `scripts/explain_cue_matrix.py --seeds 0` (240 models, 80 s, TORCH_HOME=artifacts/torch): colour matrix mapping
  0.97 overall (svm 0.85), LSB 0.66 (cnn 0.10, resnet 0.25, mlp/svm 1.00, lr 0.95).
- `scripts/explain_saliency.py --run results/learned/colour_generator_k64 --train-seeds 0 1` (3 min): explained mapping =
  true 1.00 for cnn/mlp/resnet; top-8 probe share 0.46-0.56. LSB (seed 0): svm gradient 0 (explained 0.30), others 1.00.
- `scripts/detect.py --runs <seeds 0-3 symlinks> --cache $TMPDIR/minicache --descriptors-only` (29 min), then
  `scripts/explain_attribution.py --cache $TMPDIR/minicache --probe-groups tier0 tier1 --repeats 1 --jobs 1` (77 s).
  Tables printed fine; joblib worker processes are blocked by the Mac sandbox, so `--jobs 1` is needed there.
- `pytest -q`: 151 passed.

## 2026-11-19 · Cloud Run — CIFAR explanations (execution cifar-q5sjj)

Image redeployed (`gcloud beta run jobs deploy cifar --source . ...`), then
`gcloud run jobs execute cifar --region asia-south2 --tasks 1 --update-env-vars STAGE=explain`.
Ran 09:35-10:11 UTC (36 min, ≈ $2), succeeded. Outputs copied to `results/cifar/explain/` and
`results/cifar/learned/{colour,lsb}_generator_k64/saliency_mtl/`; full tables in their summary.md files.

## 2026-11-19 14:37 — Explanations (post-hoc, dev seeds): attribution saliency cue_matrix (job 92739)

- node: gnode076; GPUs: 0; CPUs: 20
- GPU model: 1 NVIDIA GeForce RTX 2080 Ti
- git commit: 213d6c1
- command: `slurm/explain.sbatch`
- finished: 2026-11-19 15:08, 31 min, exit status 0

<details><summary>full output</summary>

```
== Thu Nov 19 02:37:04 PM IST 2026 on gnode076
== 14:37:04 part: attribution
colour tier0: 1600 dev models, 1280 features
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
colour tier1: 1600 dev models, 320 features
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
colour tier2: 1600 dev models, 960 features
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
lsb tier0: 1600 dev models, 1280 features
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
lsb tier1: 1600 dev models, 320 features
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
lsb tier2: 1600 dev models, 960 features
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
/home2/kaushik.yadala/Probing-Based-Shortcut-Identification-Across-Model-Classes/src/shortcut_probe/explain/attribution.py:29: UserWarning: The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior. You may want to copy the array to protect its data or make it writable before converting it to a tensor. This type of warning will be suppressed for the rest of this program. (Triggered internally at ../torch/csrc/utils/tensor_numpy.cpp:206.)
  xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float32).requires_grad_(True)
# Descriptor attribution (idea 1, post-hoc)

Dev seeds only, main ρ grid. Heads use the fixed hyperparameters of results/final/chosen_hparams.json. Gradient × input: share of the summed |attribution| of the predicted-mapping logit (or the predicted reliance) per probe type, heads fitted on all dev models. Permutation: drop when one probe type is shuffled across held-out models (4 seed-grouped folds, 3 shuffles).

## colour, tier0 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| noise | 0.04 | 0.07 | 0.05 |
| mnist | 0.53 | 0.53 | 0.55 |
| smooth | 0.09 | 0.09 | 0.09 |
| mnist_noisy | 0.34 | 0.31 | 0.31 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.73 / 0.71 | 0.76 / 0.81 | 0.71 / 0.85 | 0.78 / 0.71 |
| noise | 0.04 / -0.00 | 0.03 / 0.01 | 0.02 / 0.01 | 0.04 / 0.01 |
| mnist | 0.35 / 0.69 | 0.40 / 0.78 | 0.28 / 0.80 | 0.41 / 0.72 |
| smooth | 0.04 / 0.05 | 0.06 / 0.05 | 0.06 / 0.01 | 0.06 / 0.09 |
| mnist_noisy | 0.23 / 0.09 | 0.26 / 0.11 | 0.07 / 0.02 | 0.29 / 0.12 |
| class_0 | 0.18 / 0.08 | 0.20 / 0.17 | 0.06 / 0.09 | 0.21 / 0.25 |
| class_1 | 0.20 / 0.06 | 0.24 / 0.11 | 0.08 / 0.11 | 0.26 / 0.12 |
| class_2 | 0.18 / 0.18 | 0.20 / 0.24 | 0.12 / 0.19 | 0.22 / 0.29 |
| class_3 | 0.27 / 0.06 | 0.29 / 0.05 | 0.12 / 0.06 | 0.31 / 0.07 |
| class_4 | 0.18 / 0.15 | 0.21 / 0.24 | 0.08 / 0.12 | 0.24 / 0.38 |

## colour, tier1 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| rand_tint | 1.00 | 1.00 | 1.00 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.75 | 1.00 / 0.87 | 0.99 / 0.90 | 1.00 / 0.85 |
| rand_tint | 0.76 / 0.74 | 0.75 / 0.89 | 0.75 / 0.90 | 0.75 / 0.85 |
| class_0 | 0.01 / 0.10 | 0.04 / 0.23 | 0.04 / 0.16 | 0.02 / 0.26 |
| class_1 | 0.04 / 0.07 | 0.05 / 0.07 | 0.02 / 0.14 | 0.04 / 0.10 |
| class_2 | 0.04 / 0.16 | 0.05 / 0.17 | 0.01 / 0.18 | 0.04 / 0.21 |
| class_3 | 0.01 / 0.11 | 0.03 / 0.13 | 0.01 / 0.07 | 0.02 / 0.19 |
| class_4 | 0.02 / 0.20 | 0.04 / 0.22 | 0.03 / 0.07 | 0.03 / 0.27 |

## colour, tier2 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| cued | 0.60 | 0.38 | 0.49 |
| cue_only | 0.25 | 0.30 | 0.29 |
| cue_partial | 0.15 | 0.32 | 0.22 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.82 | 1.00 / 0.93 | 1.00 / 0.93 | 1.00 / 0.91 |
| cued | 0.71 / 0.55 | 0.53 / 0.46 | 0.75 / 0.48 | 0.61 / 0.53 |
| cue_only | 0.02 / 0.02 | 0.06 / 0.15 | 0.00 / 0.03 | 0.05 / 0.15 |
| cue_partial | 0.00 / 0.42 | 0.01 / 0.67 | 0.00 / 0.44 | 0.00 / 0.63 |
| class_0 | 0.01 / 0.06 | 0.01 / 0.17 | 0.06 / 0.16 | 0.01 / 0.19 |
| class_1 | 0.01 / 0.07 | 0.02 / 0.16 | 0.01 / 0.09 | 0.01 / 0.17 |
| class_2 | 0.01 / 0.20 | 0.02 / 0.18 | 0.00 / 0.18 | 0.02 / 0.24 |
| class_3 | 0.01 / 0.09 | 0.02 / 0.12 | 0.01 / 0.06 | 0.02 / 0.17 |
| class_4 | 0.01 / 0.34 | 0.01 / 0.25 | 0.01 / 0.20 | 0.01 / 0.26 |

## lsb, tier0 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| noise | 0.11 | 0.16 | 0.13 |
| mnist | 0.29 | 0.29 | 0.28 |
| smooth | 0.16 | 0.18 | 0.17 |
| mnist_noisy | 0.44 | 0.37 | 0.42 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.98 / 0.88 | 0.98 / 0.93 | 0.96 / 0.94 | 0.98 / 0.92 |
| noise | 0.07 / 0.02 | 0.08 / 0.01 | 0.04 / 0.02 | 0.09 / 0.02 |
| mnist | 0.18 / 0.63 | 0.22 / 0.64 | 0.01 / 0.57 | 0.18 / 0.69 |
| smooth | 0.13 / 0.02 | 0.12 / 0.03 | 0.22 / 0.03 | 0.12 / 0.05 |
| mnist_noisy | 0.38 / 0.19 | 0.37 / 0.15 | 0.20 / 0.11 | 0.36 / 0.16 |
| class_0 | 0.14 / 0.11 | 0.12 / 0.21 | 0.01 / 0.19 | 0.12 / 0.23 |
| class_1 | 0.16 / 0.06 | 0.17 / 0.05 | 0.12 / 0.04 | 0.17 / 0.10 |
| class_2 | 0.16 / 0.05 | 0.16 / 0.08 | 0.05 / 0.02 | 0.15 / 0.10 |
| class_3 | 0.13 / 0.07 | 0.13 / 0.04 | 0.06 / 0.02 | 0.14 / 0.04 |
| class_4 | 0.14 / 0.09 | 0.14 / 0.16 | 0.02 / 0.04 | 0.13 / 0.23 |

## lsb, tier1 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| rand_lsb | 1.00 | 1.00 | 1.00 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.90 / 0.89 | 0.90 / 0.93 | 0.81 / 0.95 | 0.91 / 0.91 |
| rand_lsb | 0.64 / 0.91 | 0.65 / 0.93 | 0.56 / 0.96 | 0.67 / 0.93 |
| class_0 | 0.14 / 0.05 | 0.10 / 0.11 | 0.03 / 0.09 | 0.11 / 0.19 |
| class_1 | 0.14 / 0.04 | 0.13 / 0.03 | 0.06 / 0.04 | 0.13 / 0.07 |
| class_2 | 0.20 / 0.09 | 0.18 / 0.12 | 0.10 / 0.06 | 0.18 / 0.20 |
| class_3 | 0.20 / 0.05 | 0.15 / 0.04 | 0.06 / 0.02 | 0.16 / 0.08 |
| class_4 | 0.19 / 0.07 | 0.18 / 0.08 | 0.08 / 0.06 | 0.19 / 0.19 |

## lsb, tier2 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| cued | 0.54 | 0.41 | 0.50 |
| cue_only | 0.06 | 0.22 | 0.14 |
| cue_partial | 0.41 | 0.38 | 0.36 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.90 | 1.00 / 0.96 | 1.00 / 0.96 | 1.00 / 0.94 |
| cued | 0.68 / 0.45 | 0.61 / 0.40 | 0.75 / 0.58 | 0.65 / 0.45 |
| cue_only | 0.01 / 0.00 | 0.03 / 0.01 | 0.01 / 0.01 | 0.03 / 0.01 |
| cue_partial | 0.06 / 0.25 | 0.09 / 0.47 | 0.00 / 0.17 | 0.07 / 0.44 |
| class_0 | 0.03 / 0.05 | 0.03 / 0.11 | 0.00 / 0.11 | 0.03 / 0.13 |
| class_1 | 0.05 / 0.04 | 0.06 / 0.06 | 0.01 / 0.06 | 0.06 / 0.06 |
| class_2 | 0.05 / 0.08 | 0.07 / 0.07 | 0.02 / 0.04 | 0.06 / 0.08 |
| class_3 | 0.06 / 0.07 | 0.06 / 0.07 | 0.03 / 0.02 | 0.07 / 0.08 |
| class_4 | 0.07 / 0.12 | 0.10 / 0.13 | 0.03 / 0.09 | 0.07 / 0.15 |

written to results/explain/attribution
== 15:00:35 part: saliency
colour: fitting the mtl head on 1600 training-seed models (learned probes, k=64)
  descriptors: 50/1600 models (4s)
  descriptors: 100/1600 models (6s)
  descriptors: 150/1600 models (8s)
  descriptors: 200/1600 models (10s)
  descriptors: 250/1600 models (12s)
  descriptors: 300/1600 models (15s)
  descriptors: 350/1600 models (17s)
  descriptors: 400/1600 models (19s)
  descriptors: 450/1600 models (21s)
  descriptors: 500/1600 models (23s)
  descriptors: 550/1600 models (25s)
  descriptors: 600/1600 models (28s)
  descriptors: 650/1600 models (30s)
  descriptors: 700/1600 models (36s)
  descriptors: 750/1600 models (41s)
  descriptors: 800/1600 models (46s)
  descriptors: 850/1600 models (52s)
  descriptors: 900/1600 models (57s)
  descriptors: 950/1600 models (62s)
  descriptors: 1000/1600 models (68s)
  descriptors: 1050/1600 models (69s)
  descriptors: 1100/1600 models (70s)
  descriptors: 1150/1600 models (71s)
  descriptors: 1200/1600 models (72s)
  descriptors: 1250/1600 models (73s)
  descriptors: 1300/1600 models (75s)
  descriptors: 1350/1600 models (81s)
  descriptors: 1400/1600 models (86s)
  descriptors: 1450/1600 models (92s)
  descriptors: 1500/1600 models (97s)
  descriptors: 1550/1600 models (103s)
  descriptors: 1600/1600 models (109s)
  saliency: 100 models (2s)
  saliency: 200 models (4s)
  saliency: 300 models (6s)
  saliency: 400 models (9s)
  saliency: 500 models (11s)
  saliency: 600 models (13s)
  saliency: 700 models (16s)
  saliency: 800 models (20s)
  saliency: 900 models (24s)
# Learned-probe saliency (idea 2, post-hoc) — colour, generator, k = 64

Head mtl (fixed hyperparameters from results/final/chosen_hparams.json) fitted on the learned-probe descriptors of 1600 training-seed models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]); saliency = d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training models: this explains what it uses, it does not measure accuracy.

| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |
|---|---|---|---|---|
| cnn | 320 | 1.00 | 0.124 | 0.550 |
| mlp | 320 | 1.00 | 0.154 | 0.599 |
| resnet_linear | 320 | 1.00 | 0.101 | 0.520 |
| all | 960 | 1.00 | 0.126 | 0.556 |

Uniform share per probe = 0.016 (top-8 uniform = 0.125).

written to results/learned/colour_generator_k64/saliency_mtl
lsb: fitting the mtl head on 1600 training-seed models (learned probes, k=64)
  descriptors: 50/1600 models (2s)
  descriptors: 100/1600 models (4s)
  descriptors: 150/1600 models (6s)
  descriptors: 200/1600 models (8s)
  descriptors: 250/1600 models (10s)
  descriptors: 300/1600 models (12s)
  descriptors: 350/1600 models (13s)
  descriptors: 400/1600 models (13s)
  descriptors: 450/1600 models (14s)
  descriptors: 500/1600 models (14s)
  descriptors: 550/1600 models (15s)
  descriptors: 600/1600 models (15s)
  descriptors: 650/1600 models (17s)
  descriptors: 700/1600 models (24s)
  descriptors: 750/1600 models (30s)
  descriptors: 800/1600 models (37s)
  descriptors: 850/1600 models (44s)
  descriptors: 900/1600 models (51s)
  descriptors: 950/1600 models (57s)
  descriptors: 1000/1600 models (62s)
  descriptors: 1050/1600 models (63s)
  descriptors: 1100/1600 models (64s)
  descriptors: 1150/1600 models (65s)
  descriptors: 1200/1600 models (66s)
  descriptors: 1250/1600 models (67s)
  descriptors: 1300/1600 models (70s)
  descriptors: 1350/1600 models (75s)
  descriptors: 1400/1600 models (80s)
  descriptors: 1450/1600 models (86s)
  descriptors: 1500/1600 models (91s)
  descriptors: 1550/1600 models (96s)
  descriptors: 1600/1600 models (101s)
  saliency: 100 models (2s)
  saliency: 200 models (3s)
  saliency: 300 models (5s)
  saliency: 400 models (6s)
  saliency: 500 models (6s)
  saliency: 600 models (7s)
  saliency: 700 models (9s)
  saliency: 800 models (11s)
  saliency: 900 models (14s)
  saliency: 1000 models (17s)
  saliency: 1100 models (21s)
  saliency: 1200 models (25s)
  saliency: 1300 models (29s)
  saliency: 1400 models (34s)
  saliency: 1500 models (40s)
  saliency: 1600 models (45s)
# Learned-probe saliency (idea 2, post-hoc) — lsb, generator, k = 64

Head mtl (fixed hyperparameters from results/final/chosen_hparams.json) fitted on the learned-probe descriptors of 1600 training-seed models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]); saliency = d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training models: this explains what it uses, it does not measure accuracy.

| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |
|---|---|---|---|---|
| cnn | 320 | 1.00 | 0.111 | 0.408 |
| mlp | 320 | 1.00 | 0.096 | 0.383 |
| resnet_linear | 320 | 1.00 | 0.142 | 0.486 |
| lr | 320 | 1.00 | 0.064 | 0.327 |
| svm | 320 | 0.25 | 0.000 | 0.000 |
| all | 1600 | 0.85 | 0.083 | 0.321 |

Uniform share per probe = 0.016 (top-8 uniform = 0.125).

written to results/learned/lsb_generator_k64/saliency_mtl
== 15:05:52 part: cue_matrix
colour: cue -> class matrices
  colour: 100/1920 models (2s)
  colour: 200/1920 models (4s)
  colour: 300/1920 models (6s)
  colour: 400/1920 models (8s)
  colour: 500/1920 models (12s)
  colour: 600/1920 models (16s)
  colour: 700/1920 models (21s)
  colour: 800/1920 models (24s)
  colour: 900/1920 models (27s)
  colour: 1000/1920 models (31s)
  colour: 1100/1920 models (34s)
  colour: 1200/1920 models (40s)
  colour: 1300/1920 models (42s)
  colour: 1400/1920 models (44s)
  colour: 1500/1920 models (46s)
  colour: 1600/1920 models (52s)
  colour: 1700/1920 models (61s)
  colour: 1800/1920 models (69s)
  colour: 1900/1920 models (77s)
  colour: 1920/1920 models (79s)
lsb: cue -> class matrices
  lsb: 100/1920 models (2s)
  lsb: 200/1920 models (3s)
  lsb: 300/1920 models (5s)
  lsb: 400/1920 models (6s)
  lsb: 500/1920 models (7s)
  lsb: 600/1920 models (7s)
  lsb: 700/1920 models (8s)
  lsb: 800/1920 models (9s)
  lsb: 900/1920 models (13s)
  lsb: 1000/1920 models (17s)
  lsb: 1100/1920 models (22s)
  lsb: 1200/1920 models (26s)
  lsb: 1300/1920 models (27s)
  lsb: 1400/1920 models (29s)
  lsb: 1500/1920 models (31s)
  lsb: 1600/1920 models (35s)
  lsb: 1700/1920 models (42s)
  lsb: 1800/1920 models (49s)
  lsb: 1900/1920 models (55s)
  lsb: 1920/1920 models (57s)
# Cue → class matrices (idea 3, post-hoc)

Zoo artifacts/zoo, seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 64 tier-2 cue_only probes per model (probe seed 0). Mapping = argmax over the 4 mappings of the mean mass on their cells; cue_follow = mean mass on the true mapping's cells. Uses the real cues (tier-2 knowledge). No model or detector is trained.

## colour (1920 models)

Mapping read off the matrix (zero training; chance 0.25), by model kind and ρ:

| kind | ρ 0.95 | ρ 0.98 | ρ 0.99 | ρ 0.995 | ρ 0.998 | ρ 1 | main grid |
|---|---|---|---|---|---|---|---|
| cnn | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| mlp | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| resnet_linear | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| lr | 0.94 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| svm | 0.92 | 0.95 | 0.95 | 1.00 | 1.00 | 1.00 | 0.97 |
| all | 0.97 | 0.98 | 0.99 | 1.00 | 1.00 | 1.00 | 0.99 |

cue_follow (mean mass on the true mapping's cells; 0.2 = cue ignored) vs reliance, main grid:

| kind | mean cue_follow | Spearman with reliance | within-ρ |
|---|---|---|---|
| cnn | 0.64 | 0.87 | 0.32 |
| mlp | 0.64 | 0.89 | 0.12 |
| resnet_linear | 0.35 | 0.52 | -0.13 |
| lr | 0.42 | 0.74 | 0.02 |
| svm | 0.38 | 0.65 | 0.67 |
| all | 0.48 | 0.51 | 0.26 |

## lsb (1920 models)

Mapping read off the matrix (zero training; chance 0.25), by model kind and ρ:

| kind | ρ 0.95 | ρ 0.98 | ρ 0.99 | ρ 0.995 | ρ 0.998 | ρ 1 | main grid |
|---|---|---|---|---|---|---|---|
| cnn | 0.39 | 0.38 | 0.42 | 0.44 | 0.50 | 0.73 | 0.42 |
| mlp | 0.94 | 0.98 | 0.97 | 0.98 | 1.00 | 1.00 | 0.97 |
| resnet_linear | 0.30 | 0.28 | 0.33 | 0.30 | 0.31 | 0.31 | 0.30 |
| lr | 0.70 | 0.89 | 0.97 | 0.98 | 1.00 | 1.00 | 0.91 |
| svm | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 1.00 |
| all | 0.66 | 0.71 | 0.74 | 0.74 | 0.76 | 0.80 | 0.72 |

cue_follow (mean mass on the true mapping's cells; 0.2 = cue ignored) vs reliance, main grid:

| kind | mean cue_follow | Spearman with reliance | within-ρ |
|---|---|---|---|
| cnn | 0.21 | 0.13 | 0.06 |
| mlp | 0.27 | 0.16 | -0.04 |
| resnet_linear | 0.20 | 0.15 | 0.17 |
| lr | 0.26 | 0.32 | 0.14 |
| svm | 0.20 | 0.44 | 0.50 |
| all | 0.23 | 0.41 | 0.38 |

written to results/explain/cue_matrix
```

</details>

## 2026-11-20 02:20 — CelebA download + setup (Ada login node, by hand over ssh)

- command: `gdown` (official Drive ids) → `artifacts/celeba/{img_align_celeba.zip (1.44 GB), list_attr_celeba.txt,
  list_eval_partition.txt}`, then `bash slurm/celeba/setup_celeba.sh`
- open_clip_torch 2.26.1 installed; weights resnet50-11ad3fa6, vit_b_16-c867db91, CLIP ViT-B-32 (openai); 16 CelebA tests pass
- feasibility with n_val 1000: one infeasible cell, +Eyeglasses / val / ρ 1.0 (need 500, have 490); after n_val 900
  `prepare.py --stats-only` exits 0 (+Eyeglasses val: need 450, have 490)
- proxies (|φ|, train): Male — Wearing_Lipstick 0.79, Heavy_Makeup 0.67, No_Beard 0.52, 5_o_Clock_Shadow 0.42;
  Eyeglasses — Attractive 0.22, Young 0.22; Bangs — Wearing_Lipstick 0.16, Male 0.16; Black_Hair — Bushy_Eyebrows 0.25,
  Brown_Hair 0.25. Candidate correlations: Male–Eyeglasses +0.20, Male–Bangs −0.16, Male–Black_Hair +0.11.
- submitted: 94030 prepare → 94031 features → 94032 pilot (`STAGES="prepare features pilot"`)
