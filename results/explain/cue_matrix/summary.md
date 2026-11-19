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

