# Descriptor attribution (idea 1, post-hoc)

Dev seeds only, main ρ grid. Heads use the fixed hyperparameters of /mnt/gcs/results/cifar/final/chosen_hparams.json. Gradient × input: share of the summed |attribution| of the predicted-mapping logit (or the predicted reliance) per probe type, heads fitted on all dev models. Permutation: drop when one probe type is shuffled across held-out models (4 seed-grouped folds, 3 shuffles).

## colour, tier0 (800 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| noise | 0.13 | 0.14 | 0.12 |
| mnist | 0.23 | 0.24 | 0.24 |
| smooth | 0.41 | 0.38 | 0.41 |
| mnist_noisy | 0.23 | 0.24 | 0.23 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.91 / 0.71 | 0.90 / 0.62 | 0.86 / 0.78 | 0.91 / 0.60 |
| noise | 0.07 / -0.05 | 0.09 / -0.07 | 0.01 / -0.01 | 0.08 / -0.06 |
| mnist | 0.12 / 0.55 | 0.13 / 0.54 | 0.02 / 0.54 | 0.13 / 0.49 |
| smooth | 0.51 / -0.02 | 0.41 / -0.01 | 0.43 / 0.01 | 0.42 / -0.03 |
| mnist_noisy | 0.14 / 0.29 | 0.16 / 0.40 | 0.07 / 0.16 | 0.15 / 0.34 |
| class_0 | 0.20 / 0.25 | 0.21 / 0.33 | 0.02 / 0.17 | 0.21 / 0.30 |
| class_1 | 0.26 / 0.09 | 0.24 / 0.16 | 0.18 / -0.01 | 0.23 / 0.15 |
| class_2 | 0.17 / 0.02 | 0.17 / 0.02 | 0.11 / 0.00 | 0.16 / 0.05 |
| class_3 | 0.14 / 0.07 | 0.17 / 0.12 | 0.03 / 0.04 | 0.16 / 0.10 |
| class_4 | 0.21 / 0.09 | 0.24 / 0.14 | 0.05 / 0.15 | 0.23 / 0.11 |

## colour, tier1 (800 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| rand_tint | 1.00 | 1.00 | 1.00 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.84 | 1.00 / 0.86 | 1.00 / 0.85 | 1.00 / 0.85 |
| rand_tint | 0.75 / 0.83 | 0.75 / 0.85 | 0.74 / 0.85 | 0.76 / 0.85 |
| class_0 | 0.01 / 0.10 | 0.02 / 0.12 | 0.00 / 0.04 | 0.01 / 0.15 |
| class_1 | 0.02 / 0.20 | 0.03 / 0.24 | 0.02 / 0.37 | 0.02 / 0.23 |
| class_2 | 0.02 / 0.17 | 0.03 / 0.24 | 0.00 / 0.13 | 0.02 / 0.20 |
| class_3 | 0.01 / 0.12 | 0.02 / 0.15 | 0.00 / 0.12 | 0.02 / 0.18 |
| class_4 | 0.00 / 0.19 | 0.00 / 0.23 | 0.00 / 0.12 | 0.01 / 0.22 |

## colour, tier2 (800 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| cued | 0.61 | 0.48 | 0.55 |
| cue_only | 0.23 | 0.28 | 0.26 |
| cue_partial | 0.16 | 0.24 | 0.19 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 1.00 / 0.85 | 1.00 / 0.89 | 1.00 / 0.88 | 1.00 / 0.86 |
| cued | 0.69 / 0.45 | 0.61 / 0.47 | 0.74 / 0.75 | 0.66 / 0.43 |
| cue_only | 0.01 / 0.06 | 0.04 / 0.09 | 0.00 / 0.00 | 0.03 / 0.13 |
| cue_partial | 0.00 / 0.71 | 0.01 / 0.73 | 0.00 / 0.13 | 0.00 / 0.83 |
| class_0 | 0.00 / 0.15 | 0.01 / 0.16 | 0.00 / 0.11 | 0.01 / 0.20 |
| class_1 | 0.02 / 0.14 | 0.02 / 0.17 | 0.02 / 0.27 | 0.02 / 0.22 |
| class_2 | 0.01 / 0.20 | 0.01 / 0.25 | 0.01 / 0.11 | 0.00 / 0.23 |
| class_3 | 0.01 / 0.22 | 0.01 / 0.26 | 0.00 / 0.18 | 0.01 / 0.24 |
| class_4 | 0.01 / 0.16 | 0.01 / 0.22 | 0.00 / 0.19 | 0.01 / 0.23 |

## lsb, tier0 (800 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| noise | 0.09 | 0.12 | 0.10 |
| mnist | 0.46 | 0.42 | 0.45 |
| smooth | 0.06 | 0.10 | 0.06 |
| mnist_noisy | 0.39 | 0.36 | 0.39 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.85 / 0.85 | 0.84 / 0.88 | 0.87 / 0.86 | 0.85 / 0.86 |
| noise | 0.13 / 0.10 | 0.10 / 0.18 | 0.04 / 0.07 | 0.11 / 0.17 |
| mnist | 0.21 / 0.25 | 0.21 / 0.23 | -0.00 / 0.08 | 0.20 / 0.17 |
| smooth | 0.08 / 0.01 | 0.07 / 0.08 | 0.40 / 0.23 | 0.07 / 0.06 |
| mnist_noisy | 0.30 / 0.08 | 0.26 / 0.18 | 0.11 / 0.06 | 0.26 / 0.19 |
| class_0 | 0.09 / 0.06 | 0.08 / 0.14 | 0.02 / 0.07 | 0.08 / 0.10 |
| class_1 | 0.20 / 0.07 | 0.17 / 0.14 | 0.07 / 0.04 | 0.18 / 0.13 |
| class_2 | 0.20 / 0.02 | 0.14 / 0.06 | 0.14 / 0.02 | 0.15 / 0.07 |
| class_3 | 0.15 / 0.01 | 0.11 / 0.06 | 0.11 / 0.06 | 0.12 / 0.05 |
| class_4 | 0.13 / 0.03 | 0.09 / 0.13 | 0.05 / 0.07 | 0.10 / 0.09 |

## lsb, tier1 (800 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| rand_lsb | 1.00 | 1.00 | 1.00 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.66 / 0.86 | 0.73 / 0.80 | 0.69 / 0.88 | 0.73 / 0.80 |
| rand_lsb | 0.40 / 0.85 | 0.48 / 0.82 | 0.45 / 0.88 | 0.49 / 0.80 |
| class_0 | 0.12 / 0.01 | 0.13 / 0.02 | 0.05 / 0.02 | 0.10 / 0.02 |
| class_1 | 0.17 / 0.02 | 0.16 / 0.04 | 0.05 / 0.07 | 0.16 / 0.05 |
| class_2 | 0.15 / 0.01 | 0.17 / 0.04 | 0.07 / 0.02 | 0.17 / 0.07 |
| class_3 | 0.13 / 0.03 | 0.16 / 0.04 | 0.04 / 0.09 | 0.12 / 0.03 |
| class_4 | 0.15 / 0.09 | 0.14 / 0.22 | 0.03 / 0.07 | 0.14 / 0.19 |

## lsb, tier2 (800 dev models)

Gradient × input share of the mapping decision (all kinds):

| probe type | lr | mlp | mtl |
|---|---|---|---|
| cued | 0.38 | 0.36 | 0.37 |
| cue_only | 0.20 | 0.27 | 0.22 |
| cue_partial | 0.42 | 0.37 | 0.41 |

Permutation drop (mapping accuracy / within-ρ reliance); baseline first:

| unit | lr | mlp | rf | mtl |
|---|---|---|---|---|
| (none: baseline) | 0.83 / 0.86 | 0.84 / 0.82 | 0.81 / 0.86 | 0.82 / 0.85 |
| cued | 0.25 / 0.16 | 0.22 / 0.11 | 0.07 / 0.19 | 0.21 / 0.16 |
| cue_only | 0.24 / 0.14 | 0.25 / 0.10 | 0.36 / 0.19 | 0.26 / 0.13 |
| cue_partial | 0.19 / 0.24 | 0.16 / 0.18 | 0.02 / 0.10 | 0.16 / 0.23 |
| class_0 | 0.12 / 0.08 | 0.14 / 0.04 | 0.01 / 0.06 | 0.11 / 0.05 |
| class_1 | 0.17 / 0.07 | 0.17 / 0.03 | 0.08 / 0.07 | 0.14 / 0.08 |
| class_2 | 0.19 / 0.01 | 0.17 / -0.01 | 0.11 / 0.03 | 0.16 / 0.09 |
| class_3 | 0.14 / 0.02 | 0.12 / 0.02 | 0.12 / 0.07 | 0.12 / 0.01 |
| class_4 | 0.12 / 0.08 | 0.12 / 0.09 | -0.00 / 0.07 | 0.10 / 0.11 |

