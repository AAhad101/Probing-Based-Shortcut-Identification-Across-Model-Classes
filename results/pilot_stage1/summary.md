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
