# Learned vs random probes — lsb, generator, k = 16

Probes learned on seeds 0–15 (1600 differentiable models), stopped at epoch 20 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.850 | 0.798 | 0.747 |
| learned | logp | mlp | 0.850 | 0.857 | 0.801 |
| learned | logp | rf | 0.868 | 0.885 | 0.876 |
| learned | logp | mtl | 0.850 | 0.873 | 0.817 |
| learned | entropy | lr | 0.410 | 0.591 | 0.686 |
| learned | entropy | mlp | 0.407 | 0.656 | 0.740 |
| learned | entropy | rf | 0.740 | 0.868 | 0.861 |
| learned | entropy | mtl | 0.425 | 0.670 | 0.729 |
| random_mix | logp | lr | 0.815 | 0.874 | 0.858 |
| random_mix | logp | mlp | 0.935 | 0.916 | 0.886 |
| random_mix | logp | rf | 0.902 | 0.945 | 0.924 |
| random_mix | logp | mtl | 0.910 | 0.939 | 0.891 |
| random_mix | entropy | lr | 0.360 | 0.838 | 0.811 |
| random_mix | entropy | mlp | 0.535 | 0.849 | 0.818 |
| random_mix | entropy | rf | 0.630 | 0.909 | 0.896 |
| random_mix | entropy | mtl | 0.530 | 0.870 | 0.832 |
| random_noise | logp | lr | 0.667 | 0.509 | 0.462 |
| random_noise | logp | mlp | 0.810 | 0.691 | 0.650 |
| random_noise | logp | rf | 0.775 | 0.806 | 0.804 |
| random_noise | logp | mtl | 0.680 | 0.753 | 0.757 |
| random_noise | entropy | lr | 0.370 | 0.281 | 0.399 |
| random_noise | entropy | mlp | 0.375 | 0.639 | 0.725 |
| random_noise | entropy | rf | 0.600 | 0.801 | 0.815 |
| random_noise | entropy | mtl | 0.378 | 0.632 | 0.694 |
| random_mnist | logp | lr | 0.435 | 0.905 | 0.876 |
| random_mnist | logp | mlp | 0.605 | 0.934 | 0.895 |
| random_mnist | logp | rf | 0.613 | 0.951 | 0.937 |
| random_mnist | logp | mtl | 0.600 | 0.936 | 0.895 |
| random_mnist | entropy | lr | 0.360 | 0.814 | 0.830 |
| random_mnist | entropy | mlp | 0.448 | 0.845 | 0.847 |
| random_mnist | entropy | rf | 0.497 | 0.918 | 0.912 |
| random_mnist | entropy | mtl | 0.445 | 0.916 | 0.875 |
| random_smooth | logp | lr | 0.718 | 0.523 | 0.416 |
| random_smooth | logp | mlp | 0.802 | 0.747 | 0.712 |
| random_smooth | logp | rf | 0.820 | 0.792 | 0.778 |
| random_smooth | logp | mtl | 0.750 | 0.761 | 0.779 |
| random_smooth | entropy | lr | 0.302 | 0.384 | 0.482 |
| random_smooth | entropy | mlp | 0.325 | 0.611 | 0.655 |
| random_smooth | entropy | rf | 0.578 | 0.777 | 0.792 |
| random_smooth | entropy | mtl | 0.330 | 0.628 | 0.655 |
| random_mnist_noisy | logp | lr | 0.828 | 0.916 | 0.865 |
| random_mnist_noisy | logp | mlp | 0.950 | 0.936 | 0.887 |
| random_mnist_noisy | logp | rf | 0.900 | 0.957 | 0.932 |
| random_mnist_noisy | logp | mtl | 0.960 | 0.937 | 0.876 |
| random_mnist_noisy | entropy | lr | 0.535 | 0.826 | 0.815 |
| random_mnist_noisy | entropy | mlp | 0.693 | 0.857 | 0.817 |
| random_mnist_noisy | entropy | rf | 0.780 | 0.909 | 0.897 |
| random_mnist_noisy | entropy | mtl | 0.680 | 0.885 | 0.830 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 1.000 / 0.320 | 1.000 / 0.825 | 1.000 / 0.728 | 1.000 / 0.075 | 0.250 / -0.492 |
| learned | mlp | 1.000 / 0.499 | 1.000 / 0.916 | 1.000 / 0.834 | 1.000 / 0.452 | 0.250 / -0.597 |
| learned | rf | 1.000 / 0.637 | 1.000 / 0.924 | 1.000 / 0.809 | 1.000 / 0.781 | 0.338 / 0.574 |
| learned | mtl | 1.000 / 0.602 | 1.000 / 0.930 | 1.000 / 0.865 | 1.000 / 0.471 | 0.250 / -0.493 |
| random_mix | lr | 0.750 / 0.852 | 0.963 / 0.463 | 0.988 / 0.853 | 0.863 / -0.144 | 0.512 / 0.448 |
| random_mix | mlp | 0.887 / 0.842 | 1.000 / 0.725 | 0.988 / 0.859 | 1.000 / 0.179 | 0.800 / 0.449 |
| random_mix | rf | 0.762 / 0.850 | 0.988 / 0.816 | 1.000 / 0.890 | 1.000 / 0.606 | 0.762 / 0.795 |
| random_mix | mtl | 0.887 / 0.850 | 1.000 / 0.762 | 0.975 / 0.920 | 1.000 / 0.290 | 0.688 / 0.907 |
| random_noise | lr | 0.863 / -0.113 | 1.000 / 0.663 | 1.000 / 0.368 | 0.225 / 0.007 | 0.250 / 0.377 |
| random_noise | mlp | 0.875 / 0.092 | 1.000 / 0.820 | 1.000 / 0.220 | 0.925 / -0.365 | 0.250 / 0.301 |
| random_noise | rf | 0.637 / 0.339 | 1.000 / 0.869 | 1.000 / 0.385 | 0.938 / 0.723 | 0.300 / 0.572 |
| random_noise | mtl | 0.850 / 0.042 | 1.000 / 0.722 | 1.000 / 0.395 | 0.300 / -0.030 | 0.250 / 0.375 |
| random_mnist | lr | 0.388 / 0.854 | 0.412 / 0.571 | 0.400 / 0.921 | 0.500 / 0.141 | 0.475 / 0.514 |
| random_mnist | mlp | 0.487 / 0.877 | 0.475 / 0.739 | 0.362 / 0.932 | 0.950 / 0.091 | 0.750 / 0.663 |
| random_mnist | rf | 0.562 / 0.901 | 0.537 / 0.680 | 0.287 / 0.924 | 1.000 / 0.572 | 0.675 / 0.887 |
| random_mnist | mtl | 0.525 / 0.845 | 0.512 / 0.626 | 0.312 / 0.916 | 0.988 / 0.236 | 0.662 / 0.856 |
| random_smooth | lr | 0.975 / 0.236 | 1.000 / 0.622 | 1.000 / 0.226 | 0.362 / -0.601 | 0.250 / 0.428 |
| random_smooth | mlp | 0.938 / 0.343 | 1.000 / 0.767 | 1.000 / 0.108 | 0.825 / 0.004 | 0.250 / 0.300 |
| random_smooth | rf | 0.838 / 0.363 | 1.000 / 0.837 | 1.000 / 0.310 | 0.938 / 0.757 | 0.325 / 0.568 |
| random_smooth | mtl | 0.938 / 0.269 | 1.000 / 0.492 | 1.000 / 0.235 | 0.562 / 0.393 | 0.250 / 0.344 |
| random_mnist_noisy | lr | 0.787 / 0.872 | 1.000 / 0.755 | 0.988 / 0.888 | 0.550 / 0.189 | 0.812 / 0.467 |
| random_mnist_noisy | mlp | 0.863 / 0.881 | 1.000 / 0.806 | 0.975 / 0.907 | 1.000 / 0.616 | 0.912 / 0.485 |
| random_mnist_noisy | rf | 0.762 / 0.898 | 1.000 / 0.785 | 0.988 / 0.924 | 0.875 / 0.471 | 0.875 / 0.880 |
| random_mnist_noisy | mtl | 0.900 / 0.830 | 1.000 / 0.706 | 0.963 / 0.909 | 1.000 / -0.109 | 0.938 / 0.931 |
