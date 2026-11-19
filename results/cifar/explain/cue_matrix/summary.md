# Cue → class matrices (idea 3, post-hoc)

Zoo /mnt/gcs/artifacts/cifar_zoo, seeds [0, 1, 2, 3, 4, 5, 6, 7], 64 tier-2 cue_only probes per model (probe seed 0). Mapping = argmax over the 4 mappings of the mean mass on their cells; cue_follow = mean mass on the true mapping's cells. Uses the real cues (tier-2 knowledge). No model or detector is trained.

## colour (960 models)

Mapping read off the matrix (zero training; chance 0.25), by model kind and ρ:

| kind | ρ 0.6 | ρ 0.8 | ρ 0.9 | ρ 0.95 | ρ 0.98 | ρ 1 | main grid |
|---|---|---|---|---|---|---|---|
| cnn | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| mlp | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| resnet_linear | 0.50 | 0.81 | 0.88 | 0.97 | 1.00 | 1.00 | 0.83 |
| lr | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| svm | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| all | 0.87 | 0.96 | 0.97 | 0.99 | 1.00 | 1.00 | 0.96 |

cue_follow (mean mass on the true mapping's cells; 0.2 = cue ignored) vs reliance, main grid:

| kind | mean cue_follow | Spearman with reliance | within-ρ |
|---|---|---|---|
| cnn | 0.46 | 0.92 | 0.22 |
| mlp | 0.57 | 0.94 | 0.25 |
| resnet_linear | 0.28 | 0.50 | -0.37 |
| lr | 0.41 | 0.89 | 0.35 |
| svm | 0.44 | 0.78 | -0.06 |
| all | 0.43 | 0.79 | 0.70 |

## lsb (960 models)

Mapping read off the matrix (zero training; chance 0.25), by model kind and ρ:

| kind | ρ 0.6 | ρ 0.8 | ρ 0.9 | ρ 0.95 | ρ 0.98 | ρ 1 | main grid |
|---|---|---|---|---|---|---|---|
| cnn | 0.44 | 0.38 | 0.56 | 0.72 | 0.84 | 0.81 | 0.59 |
| mlp | 0.94 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 |
| resnet_linear | 0.22 | 0.22 | 0.22 | 0.22 | 0.22 | 0.22 | 0.22 |
| lr | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| svm | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.28 | 0.25 |
| all | 0.57 | 0.57 | 0.61 | 0.64 | 0.66 | 0.66 | 0.61 |

cue_follow (mean mass on the true mapping's cells; 0.2 = cue ignored) vs reliance, main grid:

| kind | mean cue_follow | Spearman with reliance | within-ρ |
|---|---|---|---|
| cnn | 0.40 | 0.78 | 0.58 |
| mlp | 0.60 | 0.93 | 0.60 |
| resnet_linear | 0.20 | -0.13 | -0.16 |
| lr | 0.80 | 0.90 | 0.09 |
| svm | 0.21 | 0.18 | 0.16 |
| all | 0.44 | 0.85 | 0.82 |

