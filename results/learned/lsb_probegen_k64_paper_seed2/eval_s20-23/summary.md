# Learned vs random probes — lsb, probegen, k = 64

Probes learned on seeds 0–15 (1600 differentiable models), stopped at epoch 28 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.838 | 0.696 | 0.600 |
| learned | logp | mlp | 0.845 | 0.812 | 0.759 |
| learned | logp | rf | 0.855 | 0.849 | 0.835 |
| learned | logp | mtl | 0.840 | 0.826 | 0.788 |
| learned | entropy | lr | 0.458 | 0.639 | 0.726 |
| learned | entropy | mlp | 0.502 | 0.658 | 0.733 |
| learned | entropy | rf | 0.662 | 0.833 | 0.837 |
| learned | entropy | mtl | 0.445 | 0.677 | 0.741 |
| random_mix | logp | lr | 0.948 | 0.932 | 0.873 |
| random_mix | logp | mlp | 0.980 | 0.958 | 0.914 |
| random_mix | logp | rf | 0.955 | 0.968 | 0.943 |
| random_mix | logp | mtl | 0.975 | 0.959 | 0.906 |
| random_mix | entropy | lr | 0.603 | 0.881 | 0.872 |
| random_mix | entropy | mlp | 0.708 | 0.898 | 0.879 |
| random_mix | entropy | rf | 0.820 | 0.945 | 0.925 |
| random_mix | entropy | mtl | 0.640 | 0.908 | 0.861 |
| random_noise | logp | lr | 0.772 | 0.606 | 0.530 |
| random_noise | logp | mlp | 0.767 | 0.767 | 0.718 |
| random_noise | logp | rf | 0.787 | 0.801 | 0.806 |
| random_noise | logp | mtl | 0.760 | 0.795 | 0.769 |
| random_noise | entropy | lr | 0.405 | 0.511 | 0.565 |
| random_noise | entropy | mlp | 0.435 | 0.619 | 0.705 |
| random_noise | entropy | rf | 0.627 | 0.810 | 0.827 |
| random_noise | entropy | mtl | 0.435 | 0.597 | 0.667 |
| random_mnist | logp | lr | 0.550 | 0.933 | 0.892 |
| random_mnist | logp | mlp | 0.623 | 0.955 | 0.927 |
| random_mnist | logp | rf | 0.630 | 0.962 | 0.960 |
| random_mnist | logp | mtl | 0.625 | 0.955 | 0.926 |
| random_mnist | entropy | lr | 0.432 | 0.890 | 0.903 |
| random_mnist | entropy | mlp | 0.537 | 0.931 | 0.925 |
| random_mnist | entropy | rf | 0.570 | 0.948 | 0.943 |
| random_mnist | entropy | mtl | 0.527 | 0.945 | 0.902 |
| random_smooth | logp | lr | 0.735 | 0.601 | 0.492 |
| random_smooth | logp | mlp | 0.790 | 0.803 | 0.795 |
| random_smooth | logp | rf | 0.833 | 0.794 | 0.793 |
| random_smooth | logp | mtl | 0.757 | 0.818 | 0.792 |
| random_smooth | entropy | lr | 0.338 | 0.506 | 0.588 |
| random_smooth | entropy | mlp | 0.388 | 0.616 | 0.703 |
| random_smooth | entropy | rf | 0.647 | 0.785 | 0.804 |
| random_smooth | entropy | mtl | 0.393 | 0.561 | 0.670 |
| random_mnist_noisy | logp | lr | 0.995 | 0.929 | 0.871 |
| random_mnist_noisy | logp | mlp | 0.995 | 0.956 | 0.914 |
| random_mnist_noisy | logp | rf | 0.978 | 0.970 | 0.940 |
| random_mnist_noisy | logp | mtl | 0.998 | 0.967 | 0.911 |
| random_mnist_noisy | entropy | lr | 0.752 | 0.885 | 0.873 |
| random_mnist_noisy | entropy | mlp | 0.848 | 0.917 | 0.881 |
| random_mnist_noisy | entropy | rf | 0.912 | 0.933 | 0.916 |
| random_mnist_noisy | entropy | mtl | 0.838 | 0.932 | 0.880 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.938 / 0.151 | 1.000 / 0.766 | 1.000 / 0.547 | 1.000 / -0.113 | 0.250 / -0.008 |
| learned | mlp | 0.975 / 0.252 | 1.000 / 0.857 | 1.000 / 0.656 | 1.000 / 0.312 | 0.250 / -0.400 |
| learned | rf | 0.988 / 0.282 | 1.000 / 0.892 | 1.000 / 0.673 | 0.988 / 0.762 | 0.300 / 0.573 |
| learned | mtl | 0.950 / 0.371 | 1.000 / 0.832 | 1.000 / 0.683 | 1.000 / 0.328 | 0.250 / -0.492 |
| random_mix | lr | 0.863 / 0.902 | 1.000 / 0.821 | 1.000 / 0.933 | 0.988 / 0.176 | 0.887 / 0.528 |
| random_mix | mlp | 0.925 / 0.929 | 1.000 / 0.906 | 0.988 / 0.953 | 1.000 / 0.461 | 0.988 / 0.678 |
| random_mix | rf | 0.838 / 0.913 | 1.000 / 0.874 | 1.000 / 0.946 | 1.000 / 0.710 | 0.938 / 0.905 |
| random_mix | mtl | 0.900 / 0.950 | 1.000 / 0.836 | 1.000 / 0.946 | 1.000 / 0.187 | 0.975 / 0.921 |
| random_noise | lr | 0.988 / 0.212 | 1.000 / 0.716 | 1.000 / 0.348 | 0.625 / -0.038 | 0.250 / 0.397 |
| random_noise | mlp | 0.900 / 0.250 | 1.000 / 0.771 | 1.000 / 0.354 | 0.688 / -0.218 | 0.250 / 0.372 |
| random_noise | rf | 0.688 / 0.333 | 0.988 / 0.881 | 1.000 / 0.371 | 0.938 / 0.760 | 0.325 / 0.564 |
| random_noise | mtl | 0.925 / 0.140 | 1.000 / 0.788 | 1.000 / 0.444 | 0.625 / 0.226 | 0.250 / 0.373 |
| random_mnist | lr | 0.500 / 0.908 | 0.338 / 0.783 | 0.350 / 0.932 | 0.938 / 0.305 | 0.625 / 0.571 |
| random_mnist | mlp | 0.500 / 0.940 | 0.362 / 0.869 | 0.338 / 0.950 | 1.000 / 0.518 | 0.912 / 0.700 |
| random_mnist | rf | 0.525 / 0.921 | 0.562 / 0.855 | 0.312 / 0.935 | 1.000 / 0.749 | 0.750 / 0.863 |
| random_mnist | mtl | 0.575 / 0.893 | 0.400 / 0.815 | 0.300 / 0.919 | 1.000 / 0.301 | 0.850 / 0.966 |
| random_smooth | lr | 0.950 / 0.164 | 1.000 / 0.714 | 1.000 / 0.296 | 0.475 / -0.333 | 0.250 / 0.366 |
| random_smooth | mlp | 0.938 / 0.381 | 1.000 / 0.838 | 0.988 / 0.228 | 0.762 / -0.240 | 0.263 / 0.325 |
| random_smooth | rf | 0.900 / 0.305 | 1.000 / 0.842 | 1.000 / 0.311 | 0.938 / 0.780 | 0.325 / 0.567 |
| random_smooth | mtl | 0.925 / 0.403 | 1.000 / 0.782 | 0.988 / 0.405 | 0.625 / 0.410 | 0.250 / 0.300 |
| random_mnist_noisy | lr | 0.988 / 0.907 | 1.000 / 0.798 | 1.000 / 0.928 | 1.000 / 0.162 | 0.988 / 0.571 |
| random_mnist_noisy | mlp | 0.975 / 0.925 | 1.000 / 0.912 | 1.000 / 0.945 | 1.000 / 0.575 | 1.000 / 0.647 |
| random_mnist_noisy | rf | 0.912 / 0.927 | 1.000 / 0.878 | 1.000 / 0.947 | 1.000 / 0.563 | 0.975 / 0.928 |
| random_mnist_noisy | mtl | 0.988 / 0.878 | 1.000 / 0.882 | 1.000 / 0.939 | 1.000 / 0.625 | 1.000 / 0.955 |
