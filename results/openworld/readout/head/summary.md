# Open-world per-class cue head on fixed probes — dev seeds (post-hoc)

Rows are (model, class) pairs; features = class c's column of the descriptor only (log p(c | probe) on the group's fixed probes; the class index is never a feature), target = the cue that drives class c. **open**: leave-one-mapping-out × 4 seed-grouped folds — the held-out mapping's (class, cue) pairs never occur in training. **closed**: same seed folds, every mapping in training. per-class chance 0.20; perm. = best one-cue-per-class assignment of the predicted probabilities; mapping = best of the 4 zoo mappings from the same probabilities (closed-world decoding). Main ρ grid, dev seeds 0-15.

## colour

| probes | head | setting | models | per-class | perm. | all 5 | mapping |
|---|---|---|---|---|---|---|---|
| tier0 | lr | closed | 1600 | 0.51 | 0.62 | 0.12 | 0.69 |
| tier0 | lr | open | 1600 | 0.10 | 0.11 | 0.00 | 0.10 |
| tier0 | rf | closed | 1600 | 0.63 | 0.68 | 0.30 | 0.74 |
| tier0 | rf | open | 1600 | 0.02 | 0.02 | 0.00 | 0.01 |
| tier1 | lr | closed | 1600 | 0.97 | 0.99 | 0.89 | 1.00 |
| tier1 | lr | open | 1600 | 0.72 | 0.79 | 0.37 | 0.89 |
| tier1 | rf | closed | 1600 | 0.98 | 0.99 | 0.93 | 1.00 |
| tier1 | rf | open | 1600 | 0.29 | 0.33 | 0.12 | 0.31 |
| tier2 | lr | closed | 1600 | 1.00 | 1.00 | 1.00 | 1.00 |
| tier2 | lr | open | 1600 | 0.96 | 0.99 | 0.89 | 1.00 |
| tier2 | rf | closed | 1600 | 1.00 | 1.00 | 0.99 | 1.00 |
| tier2 | rf | open | 1600 | 0.56 | 0.59 | 0.35 | 0.62 |

By model kind (open):

| probes | head | kind | models | per-class | perm. | all 5 | mapping |
|---|---|---|---|---|---|---|---|
| tier0 | lr | cnn | 320 | 0.12 | 0.14 | 0.00 | 0.15 |
| tier0 | lr | mlp | 320 | 0.12 | 0.12 | 0.00 | 0.07 |
| tier0 | lr | resnet_linear | 320 | 0.25 | 0.26 | 0.00 | 0.27 |
| tier0 | lr | lr | 320 | 0.00 | 0.02 | 0.00 | 0.00 |
| tier0 | lr | svm | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier0 | rf | cnn | 320 | 0.01 | 0.01 | 0.00 | 0.00 |
| tier0 | rf | mlp | 320 | 0.00 | 0.01 | 0.00 | 0.00 |
| tier0 | rf | resnet_linear | 320 | 0.07 | 0.09 | 0.00 | 0.03 |
| tier0 | rf | lr | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier0 | rf | svm | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier1 | lr | cnn | 320 | 0.72 | 0.80 | 0.39 | 0.90 |
| tier1 | lr | mlp | 320 | 0.81 | 0.86 | 0.50 | 0.94 |
| tier1 | lr | resnet_linear | 320 | 0.87 | 0.93 | 0.55 | 1.00 |
| tier1 | lr | lr | 320 | 0.61 | 0.65 | 0.21 | 0.78 |
| tier1 | lr | svm | 320 | 0.59 | 0.68 | 0.18 | 0.84 |
| tier1 | rf | cnn | 320 | 0.31 | 0.33 | 0.19 | 0.31 |
| tier1 | rf | mlp | 320 | 0.53 | 0.54 | 0.30 | 0.59 |
| tier1 | rf | resnet_linear | 320 | 0.39 | 0.44 | 0.11 | 0.44 |
| tier1 | rf | lr | 320 | 0.09 | 0.13 | 0.00 | 0.11 |
| tier1 | rf | svm | 320 | 0.11 | 0.19 | 0.01 | 0.12 |
| tier2 | lr | cnn | 320 | 0.93 | 0.97 | 0.83 | 0.99 |
| tier2 | lr | mlp | 320 | 0.97 | 1.00 | 0.88 | 1.00 |
| tier2 | lr | resnet_linear | 320 | 0.99 | 1.00 | 0.96 | 1.00 |
| tier2 | lr | lr | 320 | 0.97 | 0.99 | 0.92 | 1.00 |
| tier2 | lr | svm | 320 | 0.95 | 0.97 | 0.87 | 1.00 |
| tier2 | rf | cnn | 320 | 0.52 | 0.54 | 0.34 | 0.57 |
| tier2 | rf | mlp | 320 | 0.72 | 0.74 | 0.59 | 0.77 |
| tier2 | rf | resnet_linear | 320 | 0.61 | 0.64 | 0.28 | 0.73 |
| tier2 | rf | lr | 320 | 0.46 | 0.49 | 0.23 | 0.50 |
| tier2 | rf | svm | 320 | 0.48 | 0.53 | 0.29 | 0.54 |

## lsb

| probes | head | setting | models | per-class | perm. | all 5 | mapping |
|---|---|---|---|---|---|---|---|
| tier0 | lr | closed | 1600 | 0.92 | 0.97 | 0.73 | 1.00 |
| tier0 | lr | open | 1600 | 0.47 | 0.53 | 0.20 | 0.56 |
| tier0 | rf | closed | 1600 | 0.94 | 0.97 | 0.81 | 0.99 |
| tier0 | rf | open | 1600 | 0.01 | 0.01 | 0.00 | 0.00 |
| tier1 | lr | closed | 1600 | 0.60 | 0.70 | 0.17 | 0.86 |
| tier1 | lr | open | 1600 | 0.08 | 0.09 | 0.00 | 0.06 |
| tier1 | rf | closed | 1600 | 0.72 | 0.76 | 0.42 | 0.82 |
| tier1 | rf | open | 1600 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier2 | lr | closed | 1600 | 0.99 | 1.00 | 0.97 | 1.00 |
| tier2 | lr | open | 1600 | 0.76 | 0.81 | 0.56 | 0.85 |
| tier2 | rf | closed | 1600 | 0.99 | 1.00 | 0.98 | 1.00 |
| tier2 | rf | open | 1600 | 0.53 | 0.55 | 0.41 | 0.57 |

By model kind (open):

| probes | head | kind | models | per-class | perm. | all 5 | mapping |
|---|---|---|---|---|---|---|---|
| tier0 | lr | cnn | 320 | 0.41 | 0.47 | 0.07 | 0.51 |
| tier0 | lr | mlp | 320 | 0.63 | 0.75 | 0.26 | 0.82 |
| tier0 | lr | resnet_linear | 320 | 0.15 | 0.18 | 0.00 | 0.16 |
| tier0 | lr | lr | 320 | 0.88 | 0.96 | 0.58 | 1.00 |
| tier0 | lr | svm | 320 | 0.27 | 0.29 | 0.07 | 0.31 |
| tier0 | rf | cnn | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier0 | rf | mlp | 320 | 0.01 | 0.02 | 0.00 | 0.00 |
| tier0 | rf | resnet_linear | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier0 | rf | lr | 320 | 0.02 | 0.03 | 0.00 | 0.00 |
| tier0 | rf | svm | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier1 | lr | cnn | 320 | 0.02 | 0.04 | 0.00 | 0.00 |
| tier1 | lr | mlp | 320 | 0.06 | 0.07 | 0.00 | 0.01 |
| tier1 | lr | resnet_linear | 320 | 0.06 | 0.05 | 0.00 | 0.05 |
| tier1 | lr | lr | 320 | 0.10 | 0.09 | 0.00 | 0.03 |
| tier1 | lr | svm | 320 | 0.17 | 0.23 | 0.01 | 0.20 |
| tier1 | rf | cnn | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier1 | rf | mlp | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier1 | rf | resnet_linear | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier1 | rf | lr | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier1 | rf | svm | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier2 | lr | cnn | 320 | 0.79 | 0.89 | 0.42 | 0.97 |
| tier2 | lr | mlp | 320 | 0.84 | 0.93 | 0.57 | 0.98 |
| tier2 | lr | resnet_linear | 320 | 0.20 | 0.26 | 0.00 | 0.32 |
| tier2 | lr | lr | 320 | 0.97 | 1.00 | 0.85 | 1.00 |
| tier2 | lr | svm | 320 | 0.99 | 1.00 | 0.95 | 1.00 |
| tier2 | rf | cnn | 320 | 0.30 | 0.34 | 0.17 | 0.33 |
| tier2 | rf | mlp | 320 | 0.55 | 0.59 | 0.37 | 0.62 |
| tier2 | rf | resnet_linear | 320 | 0.00 | 0.00 | 0.00 | 0.00 |
| tier2 | rf | lr | 320 | 0.85 | 0.89 | 0.67 | 0.93 |
| tier2 | rf | svm | 320 | 0.93 | 0.95 | 0.85 | 0.97 |

