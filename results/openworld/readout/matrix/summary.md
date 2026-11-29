# Open-world per-class readout from the cue→class matrix (zero training, tier 2, post-hoc)

Each model's 5×5 matrix of mean predicted class probabilities over the tier-2 cue_only probes of each cue (results/explain/cue_matrix, dev seeds 0-15). **per-class**: the cue whose images the class receives most is the true cue (chance 0.20). **perm.**: best one-cue-per-class assignment (any of 120 permutations). **all 5**: every class right. **mapping (closed)**: best of the 4 zoo mappings, as in the explanation. Main ρ grid.

## colour

| kind | models | per-class | perm. | all 5 | perm. exact | mapping (closed) |
|---|---|---|---|---|---|---|
| cnn | 320 | 0.96 | 0.97 | 0.87 | 0.94 | 1.00 |
| mlp | 320 | 0.95 | 0.98 | 0.80 | 0.97 | 1.00 |
| resnet_linear | 320 | 0.82 | 0.88 | 0.41 | 0.75 | 1.00 |
| lr | 320 | 0.90 | 0.92 | 0.66 | 0.82 | 0.98 |
| svm | 320 | 0.86 | 0.89 | 0.62 | 0.81 | 0.97 |
| all | 1600 | 0.90 | 0.93 | 0.67 | 0.86 | 0.99 |

By ρ (all kinds):

| ρ | models | per-class | perm. | all 5 | perm. exact | mapping (closed) |
|---|---|---|---|---|---|---|
| 0.95 | 320 | 0.80 | 0.85 | 0.35 | 0.69 | 0.97 |
| 0.98 | 320 | 0.86 | 0.91 | 0.54 | 0.82 | 0.98 |
| 0.99 | 320 | 0.92 | 0.95 | 0.74 | 0.89 | 0.99 |
| 0.995 | 320 | 0.95 | 0.97 | 0.82 | 0.94 | 1.00 |
| 0.998 | 320 | 0.97 | 0.97 | 0.89 | 0.95 | 1.00 |
| all | 1600 | 0.90 | 0.93 | 0.67 | 0.86 | 0.99 |

## lsb

| kind | models | per-class | perm. | all 5 | perm. exact | mapping (closed) |
|---|---|---|---|---|---|---|
| cnn | 320 | 0.33 | 0.35 | 0.00 | 0.08 | 0.42 |
| mlp | 320 | 0.72 | 0.81 | 0.25 | 0.62 | 0.97 |
| resnet_linear | 320 | 0.26 | 0.24 | 0.00 | 0.00 | 0.30 |
| lr | 320 | 0.62 | 0.67 | 0.11 | 0.41 | 0.91 |
| svm | 320 | 0.46 | 0.48 | 0.00 | 0.08 | 1.00 |
| all | 1600 | 0.48 | 0.51 | 0.07 | 0.24 | 0.72 |

By ρ (all kinds):

| ρ | models | per-class | perm. | all 5 | perm. exact | mapping (closed) |
|---|---|---|---|---|---|---|
| 0.95 | 320 | 0.45 | 0.46 | 0.02 | 0.17 | 0.66 |
| 0.98 | 320 | 0.48 | 0.49 | 0.07 | 0.21 | 0.71 |
| 0.99 | 320 | 0.47 | 0.50 | 0.07 | 0.23 | 0.74 |
| 0.995 | 320 | 0.50 | 0.53 | 0.10 | 0.27 | 0.74 |
| 0.998 | 320 | 0.50 | 0.56 | 0.10 | 0.31 | 0.76 |
| all | 1600 | 0.48 | 0.51 | 0.07 | 0.24 | 0.72 |

