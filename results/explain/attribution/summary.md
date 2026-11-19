# Descriptor attribution (idea 1, post-hoc)

Dev seeds only, main ρ grid. Heads use the fixed hyperparameters of results/final/chosen_hparams.json. Gradient × input: share of the summed |attribution| of the predicted-mapping logit (or the predicted reliance) per probe type, heads fitted on all dev models. Permutation: drop when one probe type is shuffled across held-out models (4 seed-grouped folds, 3 shuffles).

## colour, tier0 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| noise | 0.04 | 0.07 | 0.05 |
| mnist | 0.53 | 0.53 | 0.55 |
| smooth | 0.09 | 0.09 | 0.09 |
| mnist_noisy | 0.34 | 0.31 | 0.31 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.73 / 0.71 | 0.76 / 0.81 | 0.71 / 0.85 | 0.78 / 0.71 |
| noise | 0.04 / -0.00 | 0.03 / 0.01 | 0.02 / 0.01 | 0.04 / 0.01 |
| mnist | 0.35 / 0.69 | 0.40 / 0.78 | 0.28 / 0.80 | 0.41 / 0.72 |
| smooth | 0.04 / 0.05 | 0.06 / 0.05 | 0.06 / 0.01 | 0.06 / 0.09 |
| mnist_noisy | 0.23 / 0.09 | 0.26 / 0.11 | 0.07 / 0.02 | 0.29 / 0.12 |
| class_0 | 0.18 / 0.08 | 0.20 / 0.17 | 0.06 / 0.09 | 0.21 / 0.25 |
| class_1 | 0.20 / 0.06 | 0.24 / 0.11 | 0.08 / 0.11 | 0.26 / 0.12 |
| class_2 | 0.18 / 0.18 | 0.20 / 0.24 | 0.12 / 0.19 | 0.22 / 0.29 |
| class_3 | 0.27 / 0.06 | 0.29 / 0.05 | 0.12 / 0.06 | 0.31 / 0.07 |
| class_4 | 0.18 / 0.15 | 0.21 / 0.24 | 0.08 / 0.12 | 0.24 / 0.38 |

## colour, tier1 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| rand_tint | 1.00 | 1.00 | 1.00 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.75 | 1.00 / 0.87 | 0.99 / 0.90 | 1.00 / 0.85 |
| rand_tint | 0.76 / 0.74 | 0.75 / 0.89 | 0.75 / 0.90 | 0.75 / 0.85 |
| class_0 | 0.01 / 0.10 | 0.04 / 0.23 | 0.04 / 0.16 | 0.02 / 0.26 |
| class_1 | 0.04 / 0.07 | 0.05 / 0.07 | 0.02 / 0.14 | 0.04 / 0.10 |
| class_2 | 0.04 / 0.16 | 0.05 / 0.17 | 0.01 / 0.18 | 0.04 / 0.21 |
| class_3 | 0.01 / 0.11 | 0.03 / 0.13 | 0.01 / 0.07 | 0.02 / 0.19 |
| class_4 | 0.02 / 0.20 | 0.04 / 0.22 | 0.03 / 0.07 | 0.03 / 0.27 |

## colour, tier2 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| cued | 0.60 | 0.38 | 0.49 |
| cue_only | 0.25 | 0.30 | 0.29 |
| cue_partial | 0.15 | 0.32 | 0.22 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.82 | 1.00 / 0.93 | 1.00 / 0.93 | 1.00 / 0.91 |
| cued | 0.71 / 0.55 | 0.53 / 0.46 | 0.75 / 0.48 | 0.61 / 0.53 |
| cue_only | 0.02 / 0.02 | 0.06 / 0.15 | 0.00 / 0.03 | 0.05 / 0.15 |
| cue_partial | 0.00 / 0.42 | 0.01 / 0.67 | 0.00 / 0.44 | 0.00 / 0.63 |
| class_0 | 0.01 / 0.06 | 0.01 / 0.17 | 0.06 / 0.16 | 0.01 / 0.19 |
| class_1 | 0.01 / 0.07 | 0.02 / 0.16 | 0.01 / 0.09 | 0.01 / 0.17 |
| class_2 | 0.01 / 0.20 | 0.02 / 0.18 | 0.00 / 0.18 | 0.02 / 0.24 |
| class_3 | 0.01 / 0.09 | 0.02 / 0.12 | 0.01 / 0.06 | 0.02 / 0.17 |
| class_4 | 0.01 / 0.34 | 0.01 / 0.25 | 0.01 / 0.20 | 0.01 / 0.26 |

## lsb, tier0 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| noise | 0.11 | 0.16 | 0.13 |
| mnist | 0.29 | 0.29 | 0.28 |
| smooth | 0.16 | 0.18 | 0.17 |
| mnist_noisy | 0.44 | 0.37 | 0.42 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.98 / 0.88 | 0.98 / 0.93 | 0.96 / 0.94 | 0.98 / 0.92 |
| noise | 0.07 / 0.02 | 0.08 / 0.01 | 0.04 / 0.02 | 0.09 / 0.02 |
| mnist | 0.18 / 0.63 | 0.22 / 0.64 | 0.01 / 0.57 | 0.18 / 0.69 |
| smooth | 0.13 / 0.02 | 0.12 / 0.03 | 0.22 / 0.03 | 0.12 / 0.05 |
| mnist_noisy | 0.38 / 0.19 | 0.37 / 0.15 | 0.20 / 0.11 | 0.36 / 0.16 |
| class_0 | 0.14 / 0.11 | 0.12 / 0.21 | 0.01 / 0.19 | 0.12 / 0.23 |
| class_1 | 0.16 / 0.06 | 0.17 / 0.05 | 0.12 / 0.04 | 0.17 / 0.10 |
| class_2 | 0.16 / 0.05 | 0.16 / 0.08 | 0.05 / 0.02 | 0.15 / 0.10 |
| class_3 | 0.13 / 0.07 | 0.13 / 0.04 | 0.06 / 0.02 | 0.14 / 0.04 |
| class_4 | 0.14 / 0.09 | 0.14 / 0.16 | 0.02 / 0.04 | 0.13 / 0.23 |

## lsb, tier1 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| rand_lsb | 1.00 | 1.00 | 1.00 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.90 / 0.89 | 0.90 / 0.93 | 0.81 / 0.95 | 0.91 / 0.91 |
| rand_lsb | 0.64 / 0.91 | 0.65 / 0.93 | 0.56 / 0.96 | 0.67 / 0.93 |
| class_0 | 0.14 / 0.05 | 0.10 / 0.11 | 0.03 / 0.09 | 0.11 / 0.19 |
| class_1 | 0.14 / 0.04 | 0.13 / 0.03 | 0.06 / 0.04 | 0.13 / 0.07 |
| class_2 | 0.20 / 0.09 | 0.18 / 0.12 | 0.10 / 0.06 | 0.18 / 0.20 |
| class_3 | 0.20 / 0.05 | 0.15 / 0.04 | 0.06 / 0.02 | 0.16 / 0.08 |
| class_4 | 0.19 / 0.07 | 0.18 / 0.08 | 0.08 / 0.06 | 0.19 / 0.19 |

## lsb, tier2 (1600 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| cued | 0.54 | 0.41 | 0.50 |
| cue_only | 0.06 | 0.22 | 0.14 |
| cue_partial | 0.41 | 0.38 | 0.36 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.90 | 1.00 / 0.96 | 1.00 / 0.96 | 1.00 / 0.94 |
| cued | 0.68 / 0.45 | 0.61 / 0.40 | 0.75 / 0.58 | 0.65 / 0.45 |
| cue_only | 0.01 / 0.00 | 0.03 / 0.01 | 0.01 / 0.01 | 0.03 / 0.01 |
| cue_partial | 0.06 / 0.25 | 0.09 / 0.47 | 0.00 / 0.17 | 0.07 / 0.44 |
| class_0 | 0.03 / 0.05 | 0.03 / 0.11 | 0.00 / 0.11 | 0.03 / 0.13 |
| class_1 | 0.05 / 0.04 | 0.06 / 0.06 | 0.01 / 0.06 | 0.06 / 0.06 |
| class_2 | 0.05 / 0.08 | 0.07 / 0.07 | 0.02 / 0.04 | 0.06 / 0.08 |
| class_3 | 0.06 / 0.07 | 0.06 / 0.07 | 0.03 / 0.02 | 0.07 / 0.08 |
| class_4 | 0.07 / 0.12 | 0.10 / 0.13 | 0.03 / 0.09 | 0.07 / 0.15 |

