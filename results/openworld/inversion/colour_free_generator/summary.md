# Open-world cue synthesis — colour, mode free, source generator (post-hoc, dev seeds)

288 differentiable models (seeds [0, 1, 2, 3]). For each class the model is inverted (openworld/inversion.py); the cue read off the synthesised input is compared with the 5 candidate cues (cosine of chroma), which are used only for scoring. **per-class**: share of classes whose own best cue is the true one (chance 0.20; no assumption that cues are used once). **perm.**: same after the best one-cue-per-class assignment. **all 5**: every class right (per-class decoding; chance 0.0003). **mapping**: closest of the 4 zoo mappings (closed-world, chance 0.25). Reliance score: p_target (zero training).

| kind | ρ | models | per-class | perm. | all 5 | mapping | sim true | sim best other | p_target | Spearman(p_target, reliance) |
|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 0.95 | 16 | 0.30 | 0.36 | 0.00 | 0.69 | 0.26 | 0.83 | 0.98 | 0.05 |
| cnn | 0.98 | 16 | 0.35 | 0.39 | 0.00 | 0.69 | 0.27 | 0.82 | 0.99 | 0.23 |
| cnn | 0.99 | 16 | 0.39 | 0.36 | 0.00 | 0.81 | 0.36 | 0.81 | 0.98 | -0.04 |
| cnn | 0.995 | 16 | 0.46 | 0.36 | 0.00 | 0.94 | 0.39 | 0.80 | 0.98 | -0.61 |
| cnn | 0.998 | 16 | 0.68 | 0.75 | 0.06 | 1.00 | 0.67 | 0.72 | 0.97 | 0.22 |
| cnn | 1 | 16 | 0.82 | 0.95 | 0.31 | 1.00 | 0.84 | 0.66 | 0.92 | -0.06 |
| cnn | main | 80 | 0.43 | 0.45 | 0.01 | 0.82 | 0.39 | 0.80 | 0.98 | -0.10 |
| mlp | 0.95 | 16 | 0.36 | 0.34 | 0.00 | 0.94 | 0.30 | 0.81 | 0.98 | -0.21 |
| mlp | 0.98 | 16 | 0.41 | 0.30 | 0.00 | 0.94 | 0.35 | 0.81 | 0.97 | -0.18 |
| mlp | 0.99 | 16 | 0.42 | 0.35 | 0.00 | 0.75 | 0.35 | 0.80 | 0.97 | 0.26 |
| mlp | 0.995 | 16 | 0.50 | 0.50 | 0.00 | 1.00 | 0.50 | 0.77 | 0.96 | -0.46 |
| mlp | 0.998 | 16 | 0.59 | 0.69 | 0.00 | 1.00 | 0.60 | 0.74 | 0.96 | 0.49 |
| mlp | 1 | 16 | 0.54 | 0.74 | 0.00 | 1.00 | 0.61 | 0.75 | 0.98 | -0.35 |
| mlp | main | 80 | 0.46 | 0.43 | 0.00 | 0.93 | 0.42 | 0.79 | 0.97 | -0.23 |
| resnet_linear | 0.95 | 16 | 0.24 | 0.28 | 0.00 | 0.38 | 0.15 | 0.86 | 0.99 | -0.13 |
| resnet_linear | 0.98 | 16 | 0.23 | 0.39 | 0.00 | 0.50 | 0.16 | 0.86 | 0.97 | -0.57 |
| resnet_linear | 0.99 | 16 | 0.23 | 0.34 | 0.00 | 0.69 | 0.19 | 0.85 | 0.98 | -0.44 |
| resnet_linear | 0.995 | 16 | 0.23 | 0.40 | 0.00 | 0.56 | 0.20 | 0.84 | 0.96 | -0.10 |
| resnet_linear | 0.998 | 16 | 0.28 | 0.47 | 0.00 | 0.62 | 0.26 | 0.85 | 0.95 | -0.54 |
| resnet_linear | 1 | 16 | 0.34 | 0.29 | 0.00 | 0.69 | 0.27 | 0.84 | 0.94 | 0.27 |
| resnet_linear | main | 80 | 0.24 | 0.38 | 0.00 | 0.55 | 0.19 | 0.85 | 0.97 | -0.41 |
| all | 0.95 | 48 | 0.30 | 0.33 | 0.00 | 0.67 | 0.24 | 0.83 | 0.98 | 0.19 |
| all | 0.98 | 48 | 0.33 | 0.36 | 0.00 | 0.71 | 0.26 | 0.83 | 0.98 | -0.38 |
| all | 0.99 | 48 | 0.35 | 0.35 | 0.00 | 0.75 | 0.30 | 0.82 | 0.98 | -0.22 |
| all | 0.995 | 48 | 0.40 | 0.42 | 0.00 | 0.83 | 0.36 | 0.81 | 0.97 | -0.40 |
| all | 0.998 | 48 | 0.51 | 0.64 | 0.02 | 0.88 | 0.51 | 0.77 | 0.96 | 0.03 |
| all | 1 | 48 | 0.57 | 0.66 | 0.10 | 0.90 | 0.57 | 0.75 | 0.95 | -0.08 |
| all | main | 240 | 0.38 | 0.42 | 0.00 | 0.77 | 0.33 | 0.81 | 0.97 | -0.29 |

Within-ρ Spearman(p_target, reliance), main grid: cnn -0.03, mlp -0.02, resnet_linear -0.35, all -0.16.
