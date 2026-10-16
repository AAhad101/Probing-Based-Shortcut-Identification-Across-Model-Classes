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
