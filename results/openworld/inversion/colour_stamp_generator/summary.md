# Open-world cue synthesis — colour, mode stamp, source generator (post-hoc, dev seeds)

288 differentiable models (seeds [0, 1, 2, 3]). For each class the model is inverted (openworld/inversion.py); the cue read off the synthesised input is compared with the 5 candidate cues (cosine of chroma), which are used only for scoring. **per-class**: share of classes whose own best cue is the true one (chance 0.20; no assumption that cues are used once). **perm.**: same after the best one-cue-per-class assignment. **all 5**: every class right (per-class decoding; chance 0.0003). **mapping**: closest of the 4 zoo mappings (closed-world, chance 0.25). Reliance score: flip_rate (zero training).

| kind | ρ | models | per-class | perm. | all 5 | mapping | sim true | sim best other | flip_rate | Spearman(flip_rate, reliance) |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.95 | 16 | 0.68 | 0.49 | 0.06 | 0.94 | 0.62 | 0.66 | 0.90 | 0.01 |
| cnn | 0.98 | 16 | 0.72 | 0.66 | 0.12 | 1.00 | 0.70 | 0.63 | 0.92 | -0.08 |
| cnn | 0.99 | 16 | 0.69 | 0.61 | 0.06 | 1.00 | 0.66 | 0.64 | 0.91 | 0.03 |
| cnn | 0.995 | 16 | 0.85 | 0.71 | 0.25 | 1.00 | 0.77 | 0.59 | 0.94 | -0.22 |
| cnn | 0.998 | 16 | 0.97 | 0.96 | 0.88 | 1.00 | 0.96 | 0.47 | 0.99 | 0.43 |
| cnn | 1 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.43 | 1.00 | -0.43 |
| cnn | main | 80 | 0.78 | 0.69 | 0.28 | 0.99 | 0.74 | 0.60 | 0.93 | 0.57 |
| mlp | 0.95 | 16 | 0.75 | 0.56 | 0.12 | 1.00 | 0.69 | 0.65 | 0.95 | 0.18 |
| mlp | 0.98 | 16 | 0.84 | 0.81 | 0.25 | 1.00 | 0.79 | 0.62 | 0.95 | -0.49 |
| mlp | 0.99 | 16 | 0.82 | 0.81 | 0.31 | 1.00 | 0.82 | 0.57 | 0.96 | 0.15 |
| mlp | 0.995 | 16 | 0.97 | 0.95 | 0.88 | 1.00 | 0.95 | 0.50 | 0.98 | 0.15 |
| mlp | 0.998 | 16 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 | 0.47 | 0.99 | 0.08 |
| mlp | 1 | 16 | 0.97 | 0.96 | 0.88 | 1.00 | 0.95 | 0.50 | 0.98 | 0.11 |
| mlp | main | 80 | 0.88 | 0.83 | 0.51 | 1.00 | 0.84 | 0.56 | 0.97 | 0.53 |
| resnet_linear | 0.95 | 16 | 0.42 | 0.21 | 0.00 | 0.50 | 0.27 | 0.78 | 0.84 | 0.49 |
| resnet_linear | 0.98 | 16 | 0.41 | 0.39 | 0.00 | 0.69 | 0.36 | 0.78 | 0.88 | -0.25 |
| resnet_linear | 0.99 | 16 | 0.49 | 0.34 | 0.00 | 0.94 | 0.42 | 0.76 | 0.91 | 0.16 |
| resnet_linear | 0.995 | 16 | 0.53 | 0.31 | 0.00 | 0.75 | 0.42 | 0.73 | 0.85 | -0.27 |
| resnet_linear | 0.998 | 16 | 0.59 | 0.47 | 0.00 | 0.94 | 0.56 | 0.70 | 0.90 | -0.36 |
| resnet_linear | 1 | 16 | 0.71 | 0.74 | 0.06 | 1.00 | 0.72 | 0.64 | 0.93 | 0.10 |
| resnet_linear | main | 80 | 0.49 | 0.35 | 0.00 | 0.76 | 0.40 | 0.75 | 0.88 | 0.14 |
| all | 0.95 | 48 | 0.62 | 0.42 | 0.06 | 0.81 | 0.53 | 0.70 | 0.90 | -0.06 |
| all | 0.98 | 48 | 0.66 | 0.62 | 0.12 | 0.90 | 0.62 | 0.68 | 0.92 | 0.01 |
| all | 0.99 | 48 | 0.67 | 0.59 | 0.12 | 0.98 | 0.63 | 0.66 | 0.93 | 0.38 |
| all | 0.995 | 48 | 0.78 | 0.66 | 0.38 | 0.92 | 0.71 | 0.61 | 0.92 | 0.24 |
| all | 0.998 | 48 | 0.85 | 0.81 | 0.62 | 0.98 | 0.83 | 0.55 | 0.96 | 0.70 |
| all | 1 | 48 | 0.90 | 0.90 | 0.65 | 1.00 | 0.89 | 0.52 | 0.97 | 0.62 |
| all | main | 240 | 0.72 | 0.62 | 0.26 | 0.92 | 0.66 | 0.64 | 0.92 | 0.41 |

Within-ρ Spearman(flip_rate, reliance), main grid: cnn 0.03, mlp 0.02, resnet_linear -0.05, all 0.25.
