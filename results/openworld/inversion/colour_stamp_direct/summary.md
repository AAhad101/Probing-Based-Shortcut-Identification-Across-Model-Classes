# Open-world cue synthesis — colour, mode stamp, source direct (post-hoc, dev seeds)

288 differentiable models (seeds [0, 1, 2, 3]). For each class the model is inverted (openworld/inversion.py); the cue read off the synthesised input is compared with the 5 candidate cues (cosine of chroma), which are used only for scoring. **per-class**: share of classes whose own best cue is the true one (chance 0.20; no assumption that cues are used once). **perm.**: same after the best one-cue-per-class assignment. **all 5**: every class right (per-class decoding; chance 0.0003). **mapping**: closest of the 4 zoo mappings (closed-world, chance 0.25). Reliance score: flip_rate (zero training).

| kind | ρ | models | per-class | perm. | all 5 | mapping | sim true | sim best other | flip_rate | Spearman(flip_rate, reliance) |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.95 | 16 | 0.94 | 1.00 | 0.69 | 1.00 | 0.96 | 0.51 | 1.00 | -0.15 |
| cnn | 0.98 | 16 | 0.94 | 0.97 | 0.75 | 1.00 | 0.94 | 0.52 | 0.99 | 0.29 |
| cnn | 0.99 | 16 | 0.97 | 0.97 | 0.88 | 1.00 | 0.97 | 0.50 | 0.99 | -0.38 |
| cnn | 0.995 | 16 | 0.95 | 0.93 | 0.81 | 1.00 | 0.92 | 0.50 | 1.00 | 0.15 |
| cnn | 0.998 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.44 | 1.00 | 0.31 |
| cnn | 1 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.49 | 1.00 | – |
| cnn | main | 80 | 0.96 | 0.97 | 0.82 | 1.00 | 0.96 | 0.49 | 1.00 | 0.04 |
| mlp | 0.95 | 16 | 0.95 | 0.95 | 0.75 | 1.00 | 0.92 | 0.53 | 1.00 | 0.31 |
| mlp | 0.98 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.48 | 1.00 | 0.00 |
| mlp | 0.99 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.46 | 1.00 | -0.22 |
| mlp | 0.995 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.42 | 1.00 | -0.15 |
| mlp | 0.998 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.41 | 1.00 | 0.36 |
| mlp | 1 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.47 | 1.00 | – |
| mlp | main | 80 | 0.99 | 0.99 | 0.95 | 1.00 | 0.97 | 0.46 | 1.00 | 0.02 |
| resnet_linear | 0.95 | 16 | 0.41 | 0.30 | 0.06 | 1.00 | 0.55 | 0.77 | 1.00 | – |
| resnet_linear | 0.98 | 16 | 0.45 | 0.49 | 0.00 | 1.00 | 0.60 | 0.74 | 1.00 | – |
| resnet_linear | 0.99 | 16 | 0.47 | 0.59 | 0.00 | 1.00 | 0.67 | 0.74 | 1.00 | – |
| resnet_linear | 0.995 | 16 | 0.71 | 0.81 | 0.25 | 1.00 | 0.79 | 0.66 | 1.00 | – |
| resnet_linear | 0.998 | 16 | 0.78 | 0.82 | 0.31 | 1.00 | 0.83 | 0.62 | 1.00 | -0.46 |
| resnet_linear | 1 | 16 | 0.75 | 0.93 | 0.25 | 1.00 | 0.84 | 0.64 | 1.00 | 0.49 |
| resnet_linear | main | 80 | 0.57 | 0.60 | 0.12 | 1.00 | 0.69 | 0.70 | 1.00 | -0.26 |
| all | 0.95 | 48 | 0.77 | 0.75 | 0.50 | 1.00 | 0.81 | 0.60 | 1.00 | 0.22 |
| all | 0.98 | 48 | 0.80 | 0.82 | 0.58 | 1.00 | 0.84 | 0.58 | 1.00 | 0.17 |
| all | 0.99 | 48 | 0.82 | 0.85 | 0.62 | 1.00 | 0.87 | 0.57 | 1.00 | 0.19 |
| all | 0.995 | 48 | 0.89 | 0.91 | 0.69 | 1.00 | 0.90 | 0.52 | 1.00 | 0.08 |
| all | 0.998 | 48 | 0.93 | 0.94 | 0.77 | 1.00 | 0.94 | 0.49 | 1.00 | 0.13 |
| all | 1 | 48 | 0.92 | 0.97 | 0.75 | 1.00 | 0.93 | 0.53 | 1.00 | 0.33 |
| all | main | 240 | 0.84 | 0.86 | 0.63 | 1.00 | 0.87 | 0.55 | 1.00 | 0.06 |

Within-ρ Spearman(flip_rate, reliance), main grid: cnn 0.04, mlp 0.06, resnet_linear -0.46, all 0.16.
