# Learned vs random probes — lsb, generator, k = 64

Probes learned on seeds 0–7 (480 differentiable models), stopped at epoch 14 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–7 (800 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.840 | 0.776 | 0.677 |
| learned | logp | mlp | 0.775 | 0.705 | 0.676 |
| learned | logp | rf | 0.828 | 0.943 | 0.935 |
| learned | logp | mtl | 0.740 | 0.751 | 0.719 |
| learned | entropy | lr | 0.610 | 0.802 | 0.783 |
| learned | entropy | mlp | 0.715 | 0.857 | 0.852 |
| learned | entropy | rf | 0.723 | 0.947 | 0.944 |
| learned | entropy | mtl | 0.723 | 0.837 | 0.815 |
| random_mix | logp | lr | 0.632 | 0.859 | 0.800 |
| random_mix | logp | mlp | 0.662 | 0.878 | 0.851 |
| random_mix | logp | rf | 0.762 | 0.876 | 0.861 |
| random_mix | logp | mtl | 0.677 | 0.886 | 0.863 |
| random_mix | entropy | lr | 0.542 | 0.747 | 0.735 |
| random_mix | entropy | mlp | 0.573 | 0.810 | 0.795 |
| random_mix | entropy | rf | 0.618 | 0.830 | 0.815 |
| random_mix | entropy | mtl | 0.593 | 0.840 | 0.813 |
| random_noise | logp | lr | 0.672 | 0.766 | 0.648 |
| random_noise | logp | mlp | 0.685 | 0.840 | 0.816 |
| random_noise | logp | rf | 0.733 | 0.910 | 0.903 |
| random_noise | logp | mtl | 0.640 | 0.787 | 0.743 |
| random_noise | entropy | lr | 0.512 | 0.587 | 0.508 |
| random_noise | entropy | mlp | 0.568 | 0.771 | 0.782 |
| random_noise | entropy | rf | 0.580 | 0.891 | 0.883 |
| random_noise | entropy | mtl | 0.578 | 0.727 | 0.723 |
| random_mnist | logp | lr | 0.645 | 0.820 | 0.830 |
| random_mnist | logp | mlp | 0.713 | 0.844 | 0.817 |
| random_mnist | logp | rf | 0.652 | 0.846 | 0.861 |
| random_mnist | logp | mtl | 0.700 | 0.864 | 0.840 |
| random_mnist | entropy | lr | 0.390 | 0.642 | 0.715 |
| random_mnist | entropy | mlp | 0.490 | 0.833 | 0.838 |
| random_mnist | entropy | rf | 0.468 | 0.793 | 0.795 |
| random_mnist | entropy | mtl | 0.453 | 0.828 | 0.818 |
| random_smooth | logp | lr | 0.725 | 0.732 | 0.637 |
| random_smooth | logp | mlp | 0.672 | 0.776 | 0.723 |
| random_smooth | logp | rf | 0.777 | 0.854 | 0.841 |
| random_smooth | logp | mtl | 0.672 | 0.819 | 0.779 |
| random_smooth | entropy | lr | 0.552 | 0.724 | 0.657 |
| random_smooth | entropy | mlp | 0.603 | 0.831 | 0.811 |
| random_smooth | entropy | rf | 0.625 | 0.856 | 0.834 |
| random_smooth | entropy | mtl | 0.583 | 0.831 | 0.799 |
| random_mnist_noisy | logp | lr | 0.708 | 0.860 | 0.815 |
| random_mnist_noisy | logp | mlp | 0.748 | 0.903 | 0.881 |
| random_mnist_noisy | logp | rf | 0.713 | 0.878 | 0.870 |
| random_mnist_noisy | logp | mtl | 0.705 | 0.890 | 0.864 |
| random_mnist_noisy | entropy | lr | 0.470 | 0.787 | 0.823 |
| random_mnist_noisy | entropy | mlp | 0.573 | 0.900 | 0.883 |
| random_mnist_noisy | entropy | rf | 0.542 | 0.857 | 0.855 |
| random_mnist_noisy | entropy | mtl | 0.530 | 0.874 | 0.850 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.938 / 0.830 | 1.000 / 0.853 | 1.000 / 0.792 | 0.388 / 0.224 | 0.875 / 0.775 |
| learned | mlp | 0.887 / 0.383 | 1.000 / 0.855 | 1.000 / 0.946 | 0.500 / -0.182 | 0.487 / -0.576 |
| learned | rf | 0.850 / 0.847 | 1.000 / 0.799 | 1.000 / 0.938 | 0.362 / 0.002 | 0.925 / 0.930 |
| learned | mtl | 0.900 / 0.524 | 1.000 / 0.857 | 1.000 / 0.944 | 0.375 / -0.049 | 0.425 / 0.087 |
| random_mix | lr | 0.463 / 0.879 | 0.988 / 0.811 | 0.850 / 0.892 | 0.388 / 0.263 | 0.475 / -0.400 |
| random_mix | mlp | 0.562 / 0.852 | 0.988 / 0.868 | 0.838 / 0.947 | 0.463 / 0.264 | 0.463 / -0.320 |
| random_mix | rf | 0.787 / 0.845 | 1.000 / 0.873 | 1.000 / 0.958 | 0.400 / -0.051 | 0.625 / -0.411 |
| random_mix | mtl | 0.600 / 0.838 | 1.000 / 0.906 | 0.887 / 0.944 | 0.425 / 0.076 | 0.475 / -0.146 |
| random_noise | lr | 0.575 / 0.781 | 1.000 / 0.851 | 1.000 / 0.821 | 0.425 / 0.279 | 0.362 / 0.784 |
| random_noise | mlp | 0.613 / 0.796 | 1.000 / 0.845 | 1.000 / 0.935 | 0.375 / 0.155 | 0.438 / -0.708 |
| random_noise | rf | 0.550 / 0.805 | 1.000 / 0.854 | 1.000 / 0.942 | 0.438 / -0.129 | 0.675 / 0.797 |
| random_noise | mtl | 0.637 / 0.665 | 1.000 / 0.847 | 1.000 / 0.930 | 0.312 / 0.098 | 0.250 / -0.733 |
| random_mnist | lr | 0.325 / 0.709 | 0.863 / 0.623 | 0.800 / 0.688 | 0.600 / -0.140 | 0.637 / 0.476 |
| random_mnist | mlp | 0.312 / 0.600 | 0.875 / 0.867 | 0.863 / 0.839 | 0.575 / 0.346 | 0.938 / -0.278 |
| random_mnist | rf | 0.300 / 0.764 | 0.950 / 0.755 | 0.912 / 0.891 | 0.388 / -0.047 | 0.713 / -0.344 |
| random_mnist | mtl | 0.263 / 0.575 | 0.900 / 0.899 | 0.900 / 0.844 | 0.588 / 0.300 | 0.850 / -0.070 |
| random_smooth | lr | 0.875 / 0.817 | 1.000 / 0.841 | 1.000 / 0.868 | 0.263 / -0.094 | 0.487 / 0.691 |
| random_smooth | mlp | 0.900 / 0.757 | 1.000 / 0.851 | 1.000 / 0.925 | 0.175 / -0.046 | 0.287 / 0.409 |
| random_smooth | rf | 0.863 / 0.795 | 1.000 / 0.799 | 1.000 / 0.958 | 0.287 / -0.123 | 0.738 / 0.822 |
| random_smooth | mtl | 0.912 / 0.809 | 1.000 / 0.852 | 1.000 / 0.953 | 0.200 / -0.042 | 0.250 / -0.443 |
| random_mnist_noisy | lr | 0.425 / 0.862 | 0.975 / 0.751 | 0.912 / 0.663 | 0.412 / 0.344 | 0.812 / -0.326 |
| random_mnist_noisy | mlp | 0.388 / 0.862 | 0.988 / 0.901 | 0.925 / 0.880 | 0.613 / 0.318 | 0.825 / -0.289 |
| random_mnist_noisy | rf | 0.575 / 0.849 | 1.000 / 0.853 | 0.925 / 0.872 | 0.375 / 0.247 | 0.688 / -0.311 |
| random_mnist_noisy | mtl | 0.425 / 0.815 | 1.000 / 0.933 | 0.900 / 0.879 | 0.463 / 0.235 | 0.738 / -0.080 |
