# Learned vs random probes — colour, generator, k = 128

Probes learned on seeds 0–15 (960 differentiable models), stopped at epoch 28 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 1.000 | 0.912 | 0.730 |
| learned | logp | mlp | 0.998 | 0.956 | 0.844 |
| learned | logp | rf | 0.998 | 0.948 | 0.859 |
| learned | logp | mtl | 1.000 | 0.953 | 0.817 |
| learned | entropy | lr | 0.950 | 0.828 | 0.628 |
| learned | entropy | mlp | 0.950 | 0.894 | 0.698 |
| learned | entropy | rf | 0.955 | 0.898 | 0.771 |
| learned | entropy | mtl | 0.958 | 0.842 | 0.560 |
| random_mix | logp | lr | 0.733 | 0.870 | 0.694 |
| random_mix | logp | mlp | 0.830 | 0.901 | 0.758 |
| random_mix | logp | rf | 0.790 | 0.912 | 0.773 |
| random_mix | logp | mtl | 0.795 | 0.892 | 0.720 |
| random_mix | entropy | lr | 0.477 | 0.841 | 0.653 |
| random_mix | entropy | mlp | 0.578 | 0.854 | 0.713 |
| random_mix | entropy | rf | 0.730 | 0.887 | 0.747 |
| random_mix | entropy | mtl | 0.623 | 0.831 | 0.631 |
| random_noise | logp | lr | 0.527 | 0.135 | 0.116 |
| random_noise | logp | mlp | 0.453 | 0.165 | 0.206 |
| random_noise | logp | rf | 0.480 | 0.577 | 0.395 |
| random_noise | logp | mtl | 0.375 | 0.346 | 0.407 |
| random_noise | entropy | lr | 0.300 | 0.046 | -0.057 |
| random_noise | entropy | mlp | 0.355 | 0.105 | -0.031 |
| random_noise | entropy | rf | 0.360 | 0.379 | 0.329 |
| random_noise | entropy | mtl | 0.320 | 0.275 | 0.072 |
| random_mnist | logp | lr | 0.760 | 0.887 | 0.706 |
| random_mnist | logp | mlp | 0.828 | 0.919 | 0.795 |
| random_mnist | logp | rf | 0.800 | 0.912 | 0.783 |
| random_mnist | logp | mtl | 0.823 | 0.932 | 0.756 |
| random_mnist | entropy | lr | 0.552 | 0.845 | 0.697 |
| random_mnist | entropy | mlp | 0.672 | 0.889 | 0.726 |
| random_mnist | entropy | rf | 0.755 | 0.893 | 0.748 |
| random_mnist | entropy | mtl | 0.688 | 0.871 | 0.618 |
| random_smooth | logp | lr | 0.713 | 0.205 | 0.191 |
| random_smooth | logp | mlp | 0.623 | 0.200 | 0.220 |
| random_smooth | logp | rf | 0.615 | 0.580 | 0.399 |
| random_smooth | logp | mtl | 0.627 | 0.435 | 0.420 |
| random_smooth | entropy | lr | 0.320 | 0.094 | -0.003 |
| random_smooth | entropy | mlp | 0.345 | 0.155 | 0.038 |
| random_smooth | entropy | rf | 0.445 | 0.428 | 0.342 |
| random_smooth | entropy | mtl | 0.367 | 0.334 | 0.323 |
| random_mnist_noisy | logp | lr | 0.740 | 0.818 | 0.623 |
| random_mnist_noisy | logp | mlp | 0.775 | 0.895 | 0.706 |
| random_mnist_noisy | logp | rf | 0.682 | 0.900 | 0.780 |
| random_mnist_noisy | logp | mtl | 0.757 | 0.902 | 0.700 |
| random_mnist_noisy | entropy | lr | 0.472 | 0.760 | 0.556 |
| random_mnist_noisy | entropy | mlp | 0.580 | 0.830 | 0.616 |
| random_mnist_noisy | entropy | rf | 0.600 | 0.764 | 0.614 |
| random_mnist_noisy | entropy | mtl | 0.520 | 0.774 | 0.527 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 1.000 / 0.902 | 1.000 / 0.874 | 1.000 / 0.950 | 1.000 / 0.940 | 1.000 / 0.961 |
| learned | mlp | 1.000 / 0.937 | 0.988 / 0.926 | 1.000 / 0.972 | 1.000 / 0.962 | 1.000 / 0.967 |
| learned | rf | 1.000 / 0.924 | 0.988 / 0.902 | 1.000 / 0.962 | 1.000 / 0.936 | 1.000 / 0.988 |
| learned | mtl | 1.000 / 0.934 | 1.000 / 0.918 | 1.000 / 0.965 | 1.000 / 0.948 | 1.000 / 0.974 |
| random_mix | lr | 0.838 / 0.911 | 0.362 / 0.652 | 0.850 / 0.920 | 0.975 / 0.852 | 0.637 / 0.960 |
| random_mix | mlp | 0.838 / 0.914 | 0.537 / 0.712 | 0.863 / 0.909 | 0.988 / 0.888 | 0.925 / 0.954 |
| random_mix | rf | 0.850 / 0.912 | 0.438 / 0.717 | 0.900 / 0.958 | 1.000 / 0.866 | 0.762 / 0.963 |
| random_mix | mtl | 0.850 / 0.887 | 0.500 / 0.785 | 0.875 / 0.900 | 0.975 / 0.870 | 0.775 / 0.964 |
| random_noise | lr | 0.812 / 0.224 | 0.325 / 0.519 | 0.900 / 0.130 | 0.350 / -0.377 | 0.250 / -0.292 |
| random_noise | mlp | 0.625 / 0.104 | 0.300 / 0.173 | 0.787 / 0.001 | 0.300 / 0.502 | 0.250 / 0.500 |
| random_noise | rf | 0.388 / 0.291 | 0.200 / 0.742 | 0.438 / 0.211 | 0.875 / 0.759 | 0.500 / 0.835 |
| random_noise | mtl | 0.463 / 0.317 | 0.250 / 0.351 | 0.650 / 0.221 | 0.263 / 0.541 | 0.250 / 0.472 |
| random_mnist | lr | 0.787 / 0.927 | 0.487 / 0.737 | 0.875 / 0.935 | 0.912 / 0.859 | 0.738 / 0.960 |
| random_mnist | mlp | 0.800 / 0.954 | 0.613 / 0.756 | 0.900 / 0.970 | 0.988 / 0.882 | 0.838 / 0.940 |
| random_mnist | rf | 0.850 / 0.927 | 0.412 / 0.745 | 0.925 / 0.962 | 1.000 / 0.852 | 0.812 / 0.955 |
| random_mnist | mtl | 0.812 / 0.919 | 0.600 / 0.899 | 0.900 / 0.942 | 0.963 / 0.839 | 0.838 / 0.971 |
| random_smooth | lr | 1.000 / 0.419 | 0.362 / 0.407 | 0.963 / 0.145 | 0.988 / 0.068 | 0.250 / -0.307 |
| random_smooth | mlp | 0.988 / 0.222 | 0.312 / 0.180 | 0.950 / 0.102 | 0.613 / 0.162 | 0.250 / 0.352 |
| random_smooth | rf | 0.762 / 0.277 | 0.325 / 0.802 | 0.637 / 0.134 | 0.850 / 0.642 | 0.500 / 0.867 |
| random_smooth | mtl | 0.975 / 0.659 | 0.350 / 0.540 | 0.950 / 0.275 | 0.613 / 0.501 | 0.250 / -0.338 |
| random_mnist_noisy | lr | 0.887 / 0.900 | 0.463 / 0.725 | 0.838 / 0.769 | 0.988 / 0.816 | 0.525 / 0.925 |
| random_mnist_noisy | mlp | 0.850 / 0.941 | 0.425 / 0.790 | 0.863 / 0.864 | 0.988 / 0.893 | 0.750 / 0.931 |
| random_mnist_noisy | rf | 0.750 / 0.915 | 0.325 / 0.759 | 0.750 / 0.902 | 1.000 / 0.859 | 0.588 / 0.943 |
| random_mnist_noisy | mtl | 0.863 / 0.916 | 0.438 / 0.864 | 0.900 / 0.828 | 0.988 / 0.853 | 0.600 / 0.951 |
