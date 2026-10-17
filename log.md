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
>>>>>>> 21c2cfce7f123d272389dccfe61e0115b712109e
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
