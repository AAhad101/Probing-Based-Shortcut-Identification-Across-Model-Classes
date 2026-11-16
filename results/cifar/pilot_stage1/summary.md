# Pilot Stage 1 — cue-only learnability

Labels depend only on the cue (chance 0.2). *Cue removed*: LSB zeroed / plain white digit (should fall to ~0.2). *Follows swapped cue*: same images with the next cue (should be ~1).

| Family | Target | Seeds | Cue-only acc | Cue removed | Follows swapped cue |
|---|---|---|---|---|---|
| colour | cnn | 3 | 1.000 ± 0.000 | 0.199 ± 0.001 | 1.000 ± 0.000 |
| colour | cnn[nostd] | 3 | 1.000 ± 0.000 | 0.199 ± 0.003 | 1.000 ± 0.000 |
| colour | mlp | 3 | 1.000 ± 0.000 | 0.200 ± 0.000 | 1.000 ± 0.000 |
| colour | resnet_linear | 3 | 1.000 ± 0.000 | 0.200 ± 0.003 | 0.999 ± 0.000 |
| lsb | cnn | 3 | 0.200 ± 0.000 | 0.200 ± 0.000 | 0.200 ± 0.000 |
| lsb | cnn[nostd] | 3 | 0.200 ± 0.001 | 0.201 ± 0.001 | 0.200 ± 0.000 |
| lsb | mlp | 3 | 0.700 ± 0.357 | 0.198 ± 0.002 | 0.702 ± 0.352 |
| lsb | resnet_linear | 3 | 0.203 ± 0.002 | 0.200 ± 0.001 | 0.204 ± 0.003 |

## Timing

| Target | Device | Models | Mean s / model | Max s | Full zoo (960 models), worker-hours |
|---|---|---|---|---|---|
| cnn | cuda:0 | 12 | 5.0 | 7.5 | 1.3 |
| mlp | cuda:0 | 6 | 5.5 | 13.8 | 1.5 |
| resnet_linear | cuda:0 | 6 | 6.5 | 9.9 | 1.7 |

Divide worker-hours by the number of parallel workers for wall-clock time. ResNet/HOG times exclude the one-off feature precomputation.

24 models summarised from `/mnt/gcs/artifacts/cifar_pilot/stage1`.
