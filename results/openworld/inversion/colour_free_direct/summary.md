# Open-world cue synthesis — colour, mode free, source direct (post-hoc, dev seeds)

288 differentiable models (seeds [0, 1, 2, 3]). For each class the model is inverted (openworld/inversion.py); the cue read off the synthesised input is compared with the 5 candidate cues (cosine of chroma), which are used only for scoring. **per-class**: share of classes whose own best cue is the true one (chance 0.20; no assumption that cues are used once). **perm.**: same after the best one-cue-per-class assignment. **all 5**: every class right (per-class decoding; chance 0.0003). **mapping**: closest of the 4 zoo mappings (closed-world, chance 0.25). Reliance score: p_target (zero training).

| kind | ρ | models | per-class | perm. | all 5 | mapping | sim true | sim best other | p_target | Spearman(p_target, reliance) |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.95 | 16 | 0.53 | 0.69 | 0.06 | 1.00 | 0.64 | 0.70 | 1.00 | – |
| cnn | 0.98 | 16 | 0.53 | 0.60 | 0.00 | 0.88 | 0.54 | 0.74 | 1.00 | – |
| cnn | 0.99 | 16 | 0.54 | 0.74 | 0.06 | 0.94 | 0.61 | 0.73 | 1.00 | -0.31 |
| cnn | 0.995 | 16 | 0.50 | 0.60 | 0.00 | 1.00 | 0.53 | 0.72 | 1.00 | – |
| cnn | 0.998 | 16 | 0.64 | 0.91 | 0.06 | 1.00 | 0.72 | 0.70 | 1.00 | -0.08 |
| cnn | 1 | 16 | 0.79 | 0.96 | 0.44 | 1.00 | 0.86 | 0.60 | 1.00 | – |
| cnn | main | 80 | 0.55 | 0.71 | 0.04 | 0.96 | 0.61 | 0.72 | 1.00 | -0.14 |
| mlp | 0.95 | 16 | 0.56 | 0.76 | 0.00 | 1.00 | 0.63 | 0.73 | 1.00 | 0.31 |
| mlp | 0.98 | 16 | 0.59 | 0.78 | 0.00 | 0.88 | 0.63 | 0.72 | 1.00 | – |
| mlp | 0.99 | 16 | 0.57 | 0.71 | 0.06 | 0.94 | 0.58 | 0.71 | 1.00 | – |
| mlp | 0.995 | 16 | 0.64 | 0.61 | 0.06 | 0.88 | 0.62 | 0.69 | 1.00 | – |
| mlp | 0.998 | 16 | 0.66 | 0.71 | 0.25 | 1.00 | 0.64 | 0.68 | 1.00 | 0.25 |
| mlp | 1 | 16 | 0.61 | 0.71 | 0.06 | 1.00 | 0.62 | 0.72 | 0.99 | 0.64 |
| mlp | main | 80 | 0.60 | 0.72 | 0.07 | 0.94 | 0.62 | 0.70 | 1.00 | 0.03 |
| resnet_linear | 0.95 | 16 | 0.29 | 0.24 | 0.00 | 0.50 | 0.18 | 0.84 | 1.00 | – |
| resnet_linear | 0.98 | 16 | 0.31 | 0.38 | 0.00 | 0.75 | 0.25 | 0.81 | 1.00 | – |
| resnet_linear | 0.99 | 16 | 0.35 | 0.38 | 0.00 | 0.62 | 0.29 | 0.79 | 1.00 | – |
| resnet_linear | 0.995 | 16 | 0.35 | 0.34 | 0.00 | 0.88 | 0.35 | 0.79 | 1.00 | – |
| resnet_linear | 0.998 | 16 | 0.38 | 0.53 | 0.00 | 1.00 | 0.42 | 0.78 | 1.00 | – |
| resnet_linear | 1 | 16 | 0.49 | 0.66 | 0.00 | 1.00 | 0.58 | 0.73 | 1.00 | – |
| resnet_linear | main | 80 | 0.34 | 0.37 | 0.00 | 0.75 | 0.30 | 0.80 | 1.00 | – |
| all | 0.95 | 48 | 0.46 | 0.56 | 0.02 | 0.83 | 0.48 | 0.76 | 1.00 | 0.06 |
| all | 0.98 | 48 | 0.47 | 0.58 | 0.00 | 0.83 | 0.47 | 0.76 | 1.00 | – |
| all | 0.99 | 48 | 0.49 | 0.61 | 0.04 | 0.83 | 0.49 | 0.75 | 1.00 | 0.11 |
| all | 0.995 | 48 | 0.50 | 0.52 | 0.02 | 0.92 | 0.50 | 0.73 | 1.00 | – |
| all | 0.998 | 48 | 0.56 | 0.72 | 0.10 | 1.00 | 0.59 | 0.72 | 1.00 | -0.13 |
| all | 1 | 48 | 0.63 | 0.78 | 0.17 | 1.00 | 0.69 | 0.69 | 1.00 | 0.22 |
| all | main | 240 | 0.49 | 0.60 | 0.04 | 0.88 | 0.51 | 0.74 | 1.00 | -0.04 |

Within-ρ Spearman(p_target, reliance), main grid: cnn -0.20, mlp 0.28, resnet_linear –, all 0.01.
