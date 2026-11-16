# Learned vs random probes — colour, direct, k = 16

Probes learned on seeds 0–15 (960 differentiable models), stopped at epoch 19 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.453 | 0.163 | 0.092 |
| learned | logp | mlp | 0.515 | 0.082 | -0.019 |
| learned | logp | rf | 0.490 | 0.600 | 0.386 |
| learned | logp | mtl | 0.438 | 0.316 | 0.300 |
| learned | entropy | lr | 0.328 | 0.079 | -0.186 |
| learned | entropy | mlp | 0.330 | 0.122 | -0.035 |
| learned | entropy | rf | 0.407 | 0.378 | 0.241 |
| learned | entropy | mtl | 0.323 | 0.258 | 0.195 |
| random_mix | logp | lr | 0.593 | 0.759 | 0.611 |
| random_mix | logp | mlp | 0.715 | 0.815 | 0.725 |
| random_mix | logp | rf | 0.660 | 0.876 | 0.772 |
| random_mix | logp | mtl | 0.690 | 0.841 | 0.679 |
| random_mix | entropy | lr | 0.338 | 0.704 | 0.530 |
| random_mix | entropy | mlp | 0.412 | 0.741 | 0.582 |
| random_mix | entropy | rf | 0.495 | 0.796 | 0.738 |
| random_mix | entropy | mtl | 0.407 | 0.790 | 0.638 |
| random_noise | logp | lr | 0.410 | -0.023 | -0.054 |
| random_noise | logp | mlp | 0.405 | 0.022 | 0.014 |
| random_noise | logp | rf | 0.470 | 0.559 | 0.365 |
| random_noise | logp | mtl | 0.375 | 0.253 | 0.327 |
| random_noise | entropy | lr | 0.287 | -0.000 | -0.071 |
| random_noise | entropy | mlp | 0.323 | 0.014 | 0.045 |
| random_noise | entropy | rf | 0.335 | 0.303 | 0.328 |
| random_noise | entropy | mtl | 0.323 | 0.219 | 0.338 |
| random_mnist | logp | lr | 0.675 | 0.819 | 0.665 |
| random_mnist | logp | mlp | 0.785 | 0.857 | 0.746 |
| random_mnist | logp | rf | 0.740 | 0.891 | 0.763 |
| random_mnist | logp | mtl | 0.767 | 0.903 | 0.732 |
| random_mnist | entropy | lr | 0.450 | 0.802 | 0.711 |
| random_mnist | entropy | mlp | 0.512 | 0.808 | 0.710 |
| random_mnist | entropy | rf | 0.625 | 0.845 | 0.707 |
| random_mnist | entropy | mtl | 0.562 | 0.812 | 0.647 |
| random_smooth | logp | lr | 0.547 | 0.092 | 0.073 |
| random_smooth | logp | mlp | 0.557 | 0.010 | -0.012 |
| random_smooth | logp | rf | 0.537 | 0.530 | 0.382 |
| random_smooth | logp | mtl | 0.492 | 0.337 | 0.394 |
| random_smooth | entropy | lr | 0.310 | 0.041 | -0.075 |
| random_smooth | entropy | mlp | 0.280 | 0.065 | 0.077 |
| random_smooth | entropy | rf | 0.370 | 0.329 | 0.350 |
| random_smooth | entropy | mtl | 0.310 | 0.290 | 0.307 |
| random_mnist_noisy | logp | lr | 0.537 | 0.694 | 0.569 |
| random_mnist_noisy | logp | mlp | 0.623 | 0.819 | 0.733 |
| random_mnist_noisy | logp | rf | 0.632 | 0.873 | 0.754 |
| random_mnist_noisy | logp | mtl | 0.603 | 0.870 | 0.714 |
| random_mnist_noisy | entropy | lr | 0.388 | 0.459 | 0.454 |
| random_mnist_noisy | entropy | mlp | 0.435 | 0.607 | 0.513 |
| random_mnist_noisy | entropy | rf | 0.472 | 0.701 | 0.594 |
| random_mnist_noisy | entropy | mtl | 0.450 | 0.733 | 0.580 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.537 / 0.135 | 0.250 / 0.222 | 0.838 / 0.069 | 0.375 / 0.762 | 0.263 / 0.099 |
| learned | mlp | 0.650 / 0.027 | 0.237 / -0.181 | 0.800 / -0.095 | 0.637 / 0.691 | 0.250 / 0.003 |
| learned | rf | 0.425 / 0.283 | 0.175 / 0.660 | 0.487 / 0.284 | 0.925 / 0.846 | 0.438 / 0.848 |
| learned | mtl | 0.525 / 0.350 | 0.225 / 0.226 | 0.762 / 0.282 | 0.425 / 0.830 | 0.250 / 0.512 |
| random_mix | lr | 0.725 / 0.900 | 0.275 / 0.580 | 0.738 / 0.850 | 0.925 / 0.571 | 0.300 / 0.898 |
| random_mix | mlp | 0.812 / 0.877 | 0.375 / 0.582 | 0.787 / 0.880 | 1.000 / 0.708 | 0.600 / 0.898 |
| random_mix | rf | 0.625 / 0.911 | 0.388 / 0.697 | 0.688 / 0.913 | 0.988 / 0.820 | 0.613 / 0.910 |
| random_mix | mtl | 0.812 / 0.840 | 0.362 / 0.693 | 0.775 / 0.792 | 0.988 / 0.844 | 0.512 / 0.899 |
| random_noise | lr | 0.487 / -0.071 | 0.275 / -0.038 | 0.762 / -0.059 | 0.275 / -0.393 | 0.250 / -0.048 |
| random_noise | mlp | 0.575 / 0.002 | 0.237 / -0.195 | 0.650 / -0.108 | 0.312 / -0.258 | 0.250 / 0.381 |
| random_noise | rf | 0.400 / 0.267 | 0.237 / 0.682 | 0.412 / 0.197 | 0.838 / 0.744 | 0.463 / 0.843 |
| random_noise | mtl | 0.425 / 0.180 | 0.263 / 0.265 | 0.675 / 0.038 | 0.263 / 0.558 | 0.250 / 0.413 |
| random_mnist | lr | 0.838 / 0.897 | 0.312 / 0.662 | 0.875 / 0.919 | 0.912 / 0.653 | 0.438 / 0.937 |
| random_mnist | mlp | 0.800 / 0.909 | 0.487 / 0.657 | 0.900 / 0.944 | 1.000 / 0.730 | 0.738 / 0.936 |
| random_mnist | rf | 0.787 / 0.914 | 0.325 / 0.704 | 0.887 / 0.950 | 0.975 / 0.795 | 0.725 / 0.954 |
| random_mnist | mtl | 0.812 / 0.924 | 0.500 / 0.770 | 0.850 / 0.911 | 0.988 / 0.856 | 0.688 / 0.961 |
| random_smooth | lr | 0.800 / 0.099 | 0.300 / -0.004 | 0.825 / 0.086 | 0.562 / -0.352 | 0.250 / 0.446 |
| random_smooth | mlp | 0.912 / -0.019 | 0.275 / -0.238 | 0.875 / -0.060 | 0.475 / -0.262 | 0.250 / 0.075 |
| random_smooth | rf | 0.625 / 0.098 | 0.263 / 0.721 | 0.525 / 0.243 | 0.825 / 0.522 | 0.450 / 0.835 |
| random_smooth | mtl | 0.750 / 0.343 | 0.312 / 0.185 | 0.812 / 0.302 | 0.338 / 0.291 | 0.250 / 0.443 |
| random_mnist_noisy | lr | 0.662 / 0.851 | 0.225 / 0.631 | 0.637 / 0.694 | 0.938 / 0.628 | 0.225 / 0.763 |
| random_mnist_noisy | mlp | 0.700 / 0.844 | 0.325 / 0.658 | 0.713 / 0.764 | 0.963 / 0.776 | 0.412 / 0.935 |
| random_mnist_noisy | rf | 0.675 / 0.879 | 0.300 / 0.732 | 0.713 / 0.787 | 0.988 / 0.842 | 0.487 / 0.950 |
| random_mnist_noisy | mtl | 0.700 / 0.863 | 0.325 / 0.801 | 0.738 / 0.798 | 0.975 / 0.831 | 0.275 / 0.941 |
