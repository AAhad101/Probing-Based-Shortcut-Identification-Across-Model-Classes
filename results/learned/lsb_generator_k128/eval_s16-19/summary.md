# Learned vs random probes — lsb, generator, k = 128

Probes learned on seeds 0–15 (1600 differentiable models), stopped at epoch 44 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.845 | 0.805 | 0.711 |
| learned | logp | mlp | 0.850 | 0.845 | 0.795 |
| learned | logp | rf | 0.843 | 0.891 | 0.864 |
| learned | logp | mtl | 0.850 | 0.865 | 0.771 |
| learned | entropy | lr | 0.547 | 0.658 | 0.746 |
| learned | entropy | mlp | 0.525 | 0.729 | 0.808 |
| learned | entropy | rf | 0.703 | 0.865 | 0.838 |
| learned | entropy | mtl | 0.507 | 0.727 | 0.802 |
| random_mix | logp | lr | 0.965 | 0.897 | 0.800 |
| random_mix | logp | mlp | 0.978 | 0.934 | 0.840 |
| random_mix | logp | rf | 0.958 | 0.955 | 0.915 |
| random_mix | logp | mtl | 0.978 | 0.921 | 0.822 |
| random_mix | entropy | lr | 0.703 | 0.849 | 0.845 |
| random_mix | entropy | mlp | 0.740 | 0.873 | 0.852 |
| random_mix | entropy | rf | 0.767 | 0.921 | 0.886 |
| random_mix | entropy | mtl | 0.750 | 0.905 | 0.860 |
| random_noise | logp | lr | 0.772 | 0.545 | 0.510 |
| random_noise | logp | mlp | 0.805 | 0.695 | 0.626 |
| random_noise | logp | rf | 0.797 | 0.850 | 0.830 |
| random_noise | logp | mtl | 0.802 | 0.671 | 0.620 |
| random_noise | entropy | lr | 0.383 | 0.589 | 0.690 |
| random_noise | entropy | mlp | 0.403 | 0.637 | 0.742 |
| random_noise | entropy | rf | 0.575 | 0.780 | 0.795 |
| random_noise | entropy | mtl | 0.405 | 0.620 | 0.728 |
| random_mnist | logp | lr | 0.552 | 0.913 | 0.833 |
| random_mnist | logp | mlp | 0.632 | 0.951 | 0.886 |
| random_mnist | logp | rf | 0.627 | 0.934 | 0.913 |
| random_mnist | logp | mtl | 0.608 | 0.920 | 0.833 |
| random_mnist | entropy | lr | 0.485 | 0.885 | 0.890 |
| random_mnist | entropy | mlp | 0.547 | 0.901 | 0.888 |
| random_mnist | entropy | rf | 0.590 | 0.910 | 0.885 |
| random_mnist | entropy | mtl | 0.557 | 0.906 | 0.872 |
| random_smooth | logp | lr | 0.812 | 0.602 | 0.528 |
| random_smooth | logp | mlp | 0.807 | 0.694 | 0.614 |
| random_smooth | logp | rf | 0.805 | 0.851 | 0.833 |
| random_smooth | logp | mtl | 0.797 | 0.747 | 0.663 |
| random_smooth | entropy | lr | 0.380 | 0.634 | 0.711 |
| random_smooth | entropy | mlp | 0.405 | 0.691 | 0.783 |
| random_smooth | entropy | rf | 0.588 | 0.766 | 0.777 |
| random_smooth | entropy | mtl | 0.415 | 0.657 | 0.767 |
| random_mnist_noisy | logp | lr | 0.988 | 0.896 | 0.802 |
| random_mnist_noisy | logp | mlp | 0.995 | 0.940 | 0.852 |
| random_mnist_noisy | logp | rf | 0.953 | 0.948 | 0.913 |
| random_mnist_noisy | logp | mtl | 0.995 | 0.943 | 0.873 |
| random_mnist_noisy | entropy | lr | 0.797 | 0.866 | 0.875 |
| random_mnist_noisy | entropy | mlp | 0.805 | 0.889 | 0.874 |
| random_mnist_noisy | entropy | rf | 0.877 | 0.906 | 0.872 |
| random_mnist_noisy | entropy | mtl | 0.800 | 0.925 | 0.882 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 1.000 / 0.315 | 1.000 / 0.842 | 1.000 / 0.707 | 1.000 / -0.374 | 0.225 / 0.340 |
| learned | mlp | 1.000 / 0.524 | 1.000 / 0.881 | 1.000 / 0.790 | 1.000 / 0.099 | 0.250 / -0.225 |
| learned | rf | 1.000 / 0.495 | 1.000 / 0.950 | 1.000 / 0.810 | 1.000 / 0.892 | 0.212 / 0.817 |
| learned | mtl | 1.000 / 0.583 | 1.000 / 0.869 | 1.000 / 0.805 | 1.000 / 0.284 | 0.250 / 0.563 |
| random_mix | lr | 0.912 / 0.904 | 0.988 / 0.803 | 1.000 / 0.827 | 1.000 / -0.267 | 0.925 / 0.417 |
| random_mix | mlp | 0.912 / 0.926 | 0.988 / 0.865 | 1.000 / 0.903 | 1.000 / 0.463 | 0.988 / 0.606 |
| random_mix | rf | 0.838 / 0.908 | 0.988 / 0.840 | 0.975 / 0.886 | 1.000 / 0.831 | 0.988 / 0.965 |
| random_mix | mtl | 0.900 / 0.930 | 0.988 / 0.855 | 1.000 / 0.830 | 1.000 / 0.526 | 1.000 / 0.908 |
| random_noise | lr | 0.975 / 0.051 | 1.000 / 0.703 | 1.000 / 0.305 | 0.637 / -0.449 | 0.250 / 0.362 |
| random_noise | mlp | 0.963 / 0.304 | 1.000 / 0.813 | 1.000 / 0.413 | 0.812 / -0.395 | 0.250 / 0.307 |
| random_noise | rf | 0.825 / 0.311 | 1.000 / 0.895 | 0.975 / 0.449 | 1.000 / 0.849 | 0.188 / 0.779 |
| random_noise | mtl | 0.975 / 0.261 | 1.000 / 0.580 | 1.000 / 0.287 | 0.762 / -0.143 | 0.275 / 0.255 |
| random_mnist | lr | 0.412 / 0.903 | 0.300 / 0.783 | 0.438 / 0.762 | 1.000 / -0.177 | 0.613 / 0.867 |
| random_mnist | mlp | 0.463 / 0.933 | 0.425 / 0.890 | 0.375 / 0.866 | 1.000 / 0.399 | 0.900 / 0.962 |
| random_mnist | rf | 0.487 / 0.911 | 0.525 / 0.880 | 0.350 / 0.860 | 1.000 / 0.520 | 0.775 / 0.921 |
| random_mnist | mtl | 0.412 / 0.937 | 0.400 / 0.802 | 0.412 / 0.753 | 1.000 / 0.491 | 0.812 / 0.976 |
| random_smooth | lr | 0.963 / 0.184 | 1.000 / 0.670 | 1.000 / 0.233 | 0.850 / -0.279 | 0.250 / 0.499 |
| random_smooth | mlp | 0.963 / 0.331 | 1.000 / 0.794 | 1.000 / 0.364 | 0.825 / -0.120 | 0.250 / 0.315 |
| random_smooth | rf | 0.887 / 0.315 | 1.000 / 0.882 | 0.988 / 0.416 | 0.988 / 0.829 | 0.163 / 0.800 |
| random_smooth | mtl | 0.963 / 0.327 | 1.000 / 0.771 | 1.000 / 0.472 | 0.775 / 0.085 | 0.250 / 0.250 |
| random_mnist_noisy | lr | 0.950 / 0.889 | 1.000 / 0.847 | 1.000 / 0.801 | 1.000 / -0.255 | 0.988 / 0.500 |
| random_mnist_noisy | mlp | 0.975 / 0.924 | 1.000 / 0.929 | 1.000 / 0.880 | 1.000 / 0.480 | 1.000 / 0.748 |
| random_mnist_noisy | rf | 0.762 / 0.918 | 1.000 / 0.870 | 1.000 / 0.904 | 1.000 / 0.788 | 1.000 / 0.962 |
| random_mnist_noisy | mtl | 0.975 / 0.923 | 1.000 / 0.907 | 1.000 / 0.819 | 1.000 / 0.518 | 1.000 / 0.970 |
