# Learned vs random probes — colour, probegen, k = 64

Probes learned on seeds 0–15 (960 differentiable models), stopped at epoch 1 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.287 | -0.007 | 0.025 |
| learned | logp | mlp | 0.355 | 0.024 | 0.096 |
| learned | logp | rf | 0.400 | 0.466 | 0.327 |
| learned | logp | mtl | 0.335 | 0.013 | 0.121 |
| learned | entropy | lr | 0.260 | 0.033 | -0.049 |
| learned | entropy | mlp | 0.258 | -0.032 | -0.030 |
| learned | entropy | rf | 0.325 | 0.192 | 0.087 |
| learned | entropy | mtl | 0.225 | 0.155 | 0.087 |
| random_mix | logp | lr | 0.667 | 0.851 | 0.666 |
| random_mix | logp | mlp | 0.807 | 0.883 | 0.756 |
| random_mix | logp | rf | 0.755 | 0.902 | 0.787 |
| random_mix | logp | mtl | 0.790 | 0.898 | 0.705 |
| random_mix | entropy | lr | 0.465 | 0.813 | 0.710 |
| random_mix | entropy | mlp | 0.588 | 0.816 | 0.707 |
| random_mix | entropy | rf | 0.652 | 0.863 | 0.740 |
| random_mix | entropy | mtl | 0.645 | 0.836 | 0.666 |
| random_noise | logp | lr | 0.502 | 0.082 | 0.103 |
| random_noise | logp | mlp | 0.407 | 0.161 | 0.269 |
| random_noise | logp | rf | 0.477 | 0.573 | 0.390 |
| random_noise | logp | mtl | 0.367 | 0.264 | 0.371 |
| random_noise | entropy | lr | 0.292 | 0.028 | -0.084 |
| random_noise | entropy | mlp | 0.330 | 0.069 | 0.015 |
| random_noise | entropy | rf | 0.400 | 0.350 | 0.188 |
| random_noise | entropy | mtl | 0.333 | 0.196 | 0.101 |
| random_mnist | logp | lr | 0.723 | 0.867 | 0.674 |
| random_mnist | logp | mlp | 0.853 | 0.906 | 0.775 |
| random_mnist | logp | rf | 0.755 | 0.907 | 0.770 |
| random_mnist | logp | mtl | 0.830 | 0.917 | 0.713 |
| random_mnist | entropy | lr | 0.475 | 0.849 | 0.724 |
| random_mnist | entropy | mlp | 0.595 | 0.868 | 0.728 |
| random_mnist | entropy | rf | 0.730 | 0.888 | 0.728 |
| random_mnist | entropy | mtl | 0.625 | 0.871 | 0.653 |
| random_smooth | logp | lr | 0.703 | 0.139 | 0.082 |
| random_smooth | logp | mlp | 0.613 | 0.143 | 0.234 |
| random_smooth | logp | rf | 0.640 | 0.574 | 0.390 |
| random_smooth | logp | mtl | 0.575 | 0.373 | 0.426 |
| random_smooth | entropy | lr | 0.323 | 0.115 | 0.025 |
| random_smooth | entropy | mlp | 0.383 | 0.148 | -0.008 |
| random_smooth | entropy | rf | 0.458 | 0.334 | 0.325 |
| random_smooth | entropy | mtl | 0.375 | 0.382 | 0.311 |
| random_mnist_noisy | logp | lr | 0.647 | 0.744 | 0.569 |
| random_mnist_noisy | logp | mlp | 0.740 | 0.856 | 0.711 |
| random_mnist_noisy | logp | rf | 0.685 | 0.876 | 0.760 |
| random_mnist_noisy | logp | mtl | 0.740 | 0.887 | 0.666 |
| random_mnist_noisy | entropy | lr | 0.443 | 0.615 | 0.562 |
| random_mnist_noisy | entropy | mlp | 0.545 | 0.728 | 0.634 |
| random_mnist_noisy | entropy | rf | 0.578 | 0.723 | 0.597 |
| random_mnist_noisy | entropy | mtl | 0.545 | 0.760 | 0.599 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.275 / -0.094 | 0.237 / 0.445 | 0.400 / -0.033 | 0.275 / -0.402 | 0.250 / -0.342 |
| learned | mlp | 0.325 / -0.182 | 0.250 / 0.409 | 0.537 / -0.134 | 0.412 / -0.256 | 0.250 / 0.283 |
| learned | rf | 0.362 / 0.038 | 0.263 / 0.760 | 0.338 / 0.268 | 0.688 / 0.419 | 0.350 / 0.881 |
| learned | mtl | 0.338 / -0.131 | 0.225 / 0.294 | 0.463 / -0.124 | 0.400 / -0.050 | 0.250 / 0.315 |
| random_mix | lr | 0.825 / 0.909 | 0.312 / 0.703 | 0.900 / 0.925 | 0.925 / 0.746 | 0.375 / 0.948 |
| random_mix | mlp | 0.863 / 0.925 | 0.525 / 0.721 | 0.925 / 0.940 | 0.975 / 0.804 | 0.750 / 0.938 |
| random_mix | rf | 0.838 / 0.918 | 0.400 / 0.723 | 0.887 / 0.948 | 1.000 / 0.857 | 0.650 / 0.950 |
| random_mix | mtl | 0.887 / 0.886 | 0.487 / 0.875 | 0.912 / 0.866 | 0.988 / 0.796 | 0.675 / 0.969 |
| random_noise | lr | 0.762 / 0.106 | 0.250 / 0.439 | 0.875 / 0.017 | 0.338 / -0.409 | 0.287 / 0.098 |
| random_noise | mlp | 0.650 / -0.008 | 0.225 / 0.206 | 0.662 / -0.084 | 0.250 / 0.527 | 0.250 / 0.555 |
| random_noise | rf | 0.438 / 0.268 | 0.250 / 0.680 | 0.388 / 0.208 | 0.863 / 0.739 | 0.450 / 0.860 |
| random_noise | mtl | 0.438 / 0.287 | 0.237 / 0.274 | 0.637 / 0.003 | 0.275 / 0.533 | 0.250 / 0.516 |
| random_mnist | lr | 0.800 / 0.929 | 0.388 / 0.717 | 0.863 / 0.942 | 0.938 / 0.830 | 0.625 / 0.965 |
| random_mnist | mlp | 0.825 / 0.960 | 0.650 / 0.709 | 0.925 / 0.958 | 0.963 / 0.858 | 0.900 / 0.957 |
| random_mnist | rf | 0.775 / 0.925 | 0.388 / 0.724 | 0.875 / 0.953 | 1.000 / 0.860 | 0.738 / 0.958 |
| random_mnist | mtl | 0.875 / 0.929 | 0.600 / 0.874 | 0.875 / 0.930 | 0.963 / 0.842 | 0.838 / 0.975 |
| random_smooth | lr | 0.988 / 0.250 | 0.438 / 0.484 | 0.963 / 0.136 | 0.875 / -0.084 | 0.250 / -0.560 |
| random_smooth | mlp | 0.963 / 0.067 | 0.338 / 0.207 | 0.963 / -0.023 | 0.575 / 0.089 | 0.225 / 0.491 |
| random_smooth | rf | 0.762 / 0.242 | 0.500 / 0.855 | 0.588 / 0.153 | 0.838 / 0.672 | 0.512 / 0.840 |
| random_smooth | mtl | 0.925 / 0.462 | 0.300 / 0.539 | 0.900 / 0.090 | 0.500 / 0.314 | 0.250 / 0.413 |
| random_mnist_noisy | lr | 0.838 / 0.895 | 0.312 / 0.602 | 0.812 / 0.679 | 0.963 / 0.713 | 0.312 / 0.922 |
| random_mnist_noisy | mlp | 0.838 / 0.910 | 0.438 / 0.704 | 0.825 / 0.760 | 0.963 / 0.841 | 0.637 / 0.940 |
| random_mnist_noisy | rf | 0.725 / 0.895 | 0.237 / 0.700 | 0.738 / 0.831 | 1.000 / 0.855 | 0.725 / 0.948 |
| random_mnist_noisy | mtl | 0.825 / 0.901 | 0.362 / 0.822 | 0.838 / 0.789 | 0.988 / 0.818 | 0.688 / 0.939 |
