# Class visualisation as a mapping predictor (post-hoc, dev seeds)

Seeds [0, 1], ρ [0.95, 0.99, 0.998], all 4 mappings. Every differentiable model; one grey test digit per class is pushed towards each class (200 Adam steps, lr 0.01, L2 0.05 to the start; robust = + jitter ≤ 2 px, blur every 10 steps, TV 0.003 — the class_visualisation.py demo settings). The cue is read off the rounded uint8 results (colour: brightness-weighted chroma, cosine with the palette; lsb: share of LSBs equal to each candidate bit-plane) and averaged over the 5 starts. **mapping** = closest of the 4 zoo mappings; **per-class** = each class's best cue on its own; **perm.** = best one-cue-per-class assignment; **all 5** = every class right. p(target) = model probability of the target class on the rounded image; change = mean |x − start| (0–1 scale).

## colour

### plain

| kind | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| cnn | 24 | 1.00 | 0.78 | 0.97 | 0.33 | 1.00 | 0.01 |
| mlp | 24 | 0.92 | 0.50 | 0.53 | 0.00 | 1.00 | 0.01 |
| resnet_linear | 24 | 0.67 | 0.30 | 0.27 | 0.00 | 1.00 | 0.01 |
| all | 72 | 0.86 | 0.53 | 0.59 | 0.11 | 1.00 | 0.01 |

| ρ | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| 0.95 | 24 | 0.88 | 0.51 | 0.62 | 0.12 | 1.00 | 0.01 |
| 0.99 | 24 | 0.83 | 0.53 | 0.53 | 0.12 | 1.00 | 0.01 |
| 0.998 | 24 | 0.88 | 0.55 | 0.61 | 0.08 | 1.00 | 0.01 |

### robust

| kind | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| cnn | 24 | 1.00 | 0.57 | 0.95 | 0.04 | 1.00 | 0.07 |
| mlp | 24 | 1.00 | 0.72 | 0.90 | 0.25 | 0.98 | 0.07 |
| resnet_linear | 24 | 0.88 | 0.45 | 0.59 | 0.00 | 1.00 | 0.13 |
| all | 72 | 0.96 | 0.58 | 0.81 | 0.10 | 0.99 | 0.09 |

| ρ | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| 0.95 | 24 | 0.88 | 0.49 | 0.74 | 0.08 | 0.99 | 0.10 |
| 0.99 | 24 | 1.00 | 0.60 | 0.82 | 0.04 | 1.00 | 0.09 |
| 0.998 | 24 | 1.00 | 0.64 | 0.88 | 0.17 | 0.99 | 0.08 |

## lsb

### plain

| kind | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| cnn | 24 | 1.00 | 0.51 | 0.96 | 0.00 | 1.00 | 0.01 |
| mlp | 24 | 1.00 | 0.99 | 1.00 | 0.96 | 1.00 | 0.00 |
| resnet_linear | 24 | 0.54 | 0.26 | 0.18 | 0.00 | 1.00 | 0.02 |
| lr | 24 | 1.00 | 0.97 | 1.00 | 0.83 | 1.00 | 0.00 |
| svm | 24 | 1.00 | 1.00 | 1.00 | 1.00 | 0.89 | 0.00 |
| all | 120 | 0.91 | 0.74 | 0.83 | 0.56 | 0.98 | 0.01 |

| ρ | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| 0.95 | 40 | 0.90 | 0.72 | 0.82 | 0.57 | 0.98 | 0.01 |
| 0.99 | 40 | 0.90 | 0.76 | 0.84 | 0.53 | 0.98 | 0.01 |
| 0.998 | 40 | 0.93 | 0.76 | 0.82 | 0.57 | 0.97 | 0.01 |

### robust

| kind | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| cnn | 24 | 0.25 | 0.15 | 0.12 | 0.00 | 1.00 | 0.07 |
| mlp | 24 | 0.50 | 0.26 | 0.23 | 0.00 | 0.99 | 0.07 |
| resnet_linear | 24 | 0.17 | 0.20 | 0.18 | 0.00 | 1.00 | 0.13 |
| lr | 24 | 0.50 | 0.23 | 0.33 | 0.00 | 1.00 | 0.09 |
| svm | 24 | 0.92 | 0.67 | 0.72 | 0.29 | 0.41 | 0.04 |
| all | 120 | 0.47 | 0.30 | 0.32 | 0.06 | 0.88 | 0.08 |

| ρ | models | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 | p(target) | mean |change| |
|---|---|---|---|---|---|---|---|
| 0.95 | 40 | 0.47 | 0.29 | 0.31 | 0.07 | 0.86 | 0.08 |
| 0.99 | 40 | 0.47 | 0.27 | 0.30 | 0.03 | 0.88 | 0.08 |
| 0.998 | 40 | 0.45 | 0.35 | 0.34 | 0.07 | 0.89 | 0.08 |

