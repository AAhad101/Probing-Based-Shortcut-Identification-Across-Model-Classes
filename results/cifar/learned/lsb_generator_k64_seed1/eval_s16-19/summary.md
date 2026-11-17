# Learned vs random probes — lsb, generator, k = 64

Probes learned on seeds 0–7 (800 differentiable models), stopped at epoch 23 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–7 (800 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.865 | 0.838 | 0.795 |
| learned | logp | mlp | 0.885 | 0.782 | 0.780 |
| learned | logp | rf | 0.885 | 0.893 | 0.875 |
| learned | logp | mtl | 0.860 | 0.799 | 0.801 |
| learned | entropy | lr | 0.652 | 0.814 | 0.774 |
| learned | entropy | mlp | 0.685 | 0.854 | 0.849 |
| learned | entropy | rf | 0.730 | 0.920 | 0.913 |
| learned | entropy | mtl | 0.708 | 0.877 | 0.874 |
| random_mix | logp | lr | 0.650 | 0.870 | 0.813 |
| random_mix | logp | mlp | 0.677 | 0.906 | 0.873 |
| random_mix | logp | rf | 0.748 | 0.934 | 0.916 |
| random_mix | logp | mtl | 0.743 | 0.901 | 0.878 |
| random_mix | entropy | lr | 0.527 | 0.799 | 0.810 |
| random_mix | entropy | mlp | 0.578 | 0.849 | 0.842 |
| random_mix | entropy | rf | 0.593 | 0.901 | 0.873 |
| random_mix | entropy | mtl | 0.583 | 0.883 | 0.871 |
| random_noise | logp | lr | 0.650 | 0.838 | 0.767 |
| random_noise | logp | mlp | 0.688 | 0.827 | 0.820 |
| random_noise | logp | rf | 0.682 | 0.892 | 0.880 |
| random_noise | logp | mtl | 0.623 | 0.788 | 0.776 |
| random_noise | entropy | lr | 0.532 | 0.727 | 0.681 |
| random_noise | entropy | mlp | 0.562 | 0.834 | 0.839 |
| random_noise | entropy | rf | 0.555 | 0.892 | 0.883 |
| random_noise | entropy | mtl | 0.547 | 0.816 | 0.812 |
| random_mnist | logp | lr | 0.620 | 0.766 | 0.767 |
| random_mnist | logp | mlp | 0.682 | 0.848 | 0.830 |
| random_mnist | logp | rf | 0.635 | 0.857 | 0.872 |
| random_mnist | logp | mtl | 0.667 | 0.854 | 0.832 |
| random_mnist | entropy | lr | 0.345 | 0.639 | 0.712 |
| random_mnist | entropy | mlp | 0.412 | 0.814 | 0.834 |
| random_mnist | entropy | rf | 0.455 | 0.817 | 0.838 |
| random_mnist | entropy | mtl | 0.420 | 0.795 | 0.794 |
| random_smooth | logp | lr | 0.708 | 0.775 | 0.720 |
| random_smooth | logp | mlp | 0.682 | 0.831 | 0.797 |
| random_smooth | logp | rf | 0.757 | 0.911 | 0.889 |
| random_smooth | logp | mtl | 0.662 | 0.862 | 0.825 |
| random_smooth | entropy | lr | 0.568 | 0.800 | 0.762 |
| random_smooth | entropy | mlp | 0.627 | 0.856 | 0.849 |
| random_smooth | entropy | rf | 0.637 | 0.899 | 0.881 |
| random_smooth | entropy | mtl | 0.578 | 0.856 | 0.846 |
| random_mnist_noisy | logp | lr | 0.675 | 0.857 | 0.816 |
| random_mnist_noisy | logp | mlp | 0.725 | 0.891 | 0.859 |
| random_mnist_noisy | logp | rf | 0.710 | 0.878 | 0.867 |
| random_mnist_noisy | logp | mtl | 0.718 | 0.887 | 0.863 |
| random_mnist_noisy | entropy | lr | 0.448 | 0.743 | 0.778 |
| random_mnist_noisy | entropy | mlp | 0.502 | 0.871 | 0.862 |
| random_mnist_noisy | entropy | rf | 0.555 | 0.861 | 0.863 |
| random_mnist_noisy | entropy | mtl | 0.485 | 0.862 | 0.847 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.738 / 0.855 | 1.000 / 0.915 | 1.000 / 0.928 | 0.713 / -0.248 | 0.875 / 0.720 |
| learned | mlp | 0.750 / 0.331 | 1.000 / 0.936 | 1.000 / 0.953 | 0.775 / -0.043 | 0.900 / 0.711 |
| learned | rf | 0.738 / 0.807 | 1.000 / 0.836 | 1.000 / 0.961 | 0.725 / 0.048 | 0.963 / 0.759 |
| learned | mtl | 0.738 / 0.334 | 1.000 / 0.944 | 1.000 / 0.956 | 0.675 / 0.168 | 0.887 / 0.558 |
| random_mix | lr | 0.512 / 0.837 | 1.000 / 0.890 | 0.875 / 0.832 | 0.575 / 0.038 | 0.287 / 0.472 |
| random_mix | mlp | 0.575 / 0.870 | 1.000 / 0.922 | 0.900 / 0.942 | 0.662 / 0.110 | 0.250 / 0.500 |
| random_mix | rf | 0.625 / 0.871 | 1.000 / 0.860 | 1.000 / 0.972 | 0.463 / 0.288 | 0.650 / 0.452 |
| random_mix | mtl | 0.625 / 0.867 | 1.000 / 0.932 | 0.938 / 0.912 | 0.688 / 0.104 | 0.463 / 0.433 |
| random_noise | lr | 0.450 / 0.868 | 1.000 / 0.920 | 1.000 / 0.917 | 0.325 / 0.357 | 0.475 / 0.605 |
| random_noise | mlp | 0.550 / 0.574 | 1.000 / 0.916 | 1.000 / 0.926 | 0.412 / 0.054 | 0.475 / -0.564 |
| random_noise | rf | 0.550 / 0.749 | 1.000 / 0.845 | 1.000 / 0.924 | 0.338 / 0.105 | 0.525 / 0.485 |
| random_noise | mtl | 0.500 / 0.452 | 1.000 / 0.910 | 1.000 / 0.924 | 0.362 / -0.203 | 0.250 / -0.564 |
| random_mnist | lr | 0.388 / 0.368 | 0.800 / 0.694 | 0.775 / 0.581 | 0.537 / -0.186 | 0.600 / 0.527 |
| random_mnist | mlp | 0.412 / 0.545 | 0.887 / 0.912 | 0.825 / 0.646 | 0.562 / 0.011 | 0.725 / 0.022 |
| random_mnist | rf | 0.338 / 0.627 | 0.963 / 0.823 | 0.963 / 0.638 | 0.412 / -0.169 | 0.500 / -0.346 |
| random_mnist | mtl | 0.463 / 0.442 | 0.900 / 0.925 | 0.887 / 0.733 | 0.463 / -0.009 | 0.625 / 0.091 |
| random_smooth | lr | 0.787 / 0.917 | 1.000 / 0.911 | 1.000 / 0.925 | 0.350 / -0.150 | 0.400 / 0.581 |
| random_smooth | mlp | 0.825 / 0.794 | 1.000 / 0.920 | 1.000 / 0.934 | 0.275 / -0.119 | 0.312 / 0.546 |
| random_smooth | rf | 0.787 / 0.860 | 1.000 / 0.850 | 1.000 / 0.950 | 0.438 / 0.159 | 0.562 / 0.605 |
| random_smooth | mtl | 0.775 / 0.832 | 1.000 / 0.916 | 1.000 / 0.939 | 0.287 / -0.044 | 0.250 / 0.513 |
| random_mnist_noisy | lr | 0.512 / 0.769 | 1.000 / 0.779 | 0.950 / 0.642 | 0.350 / 0.074 | 0.562 / 0.092 |
| random_mnist_noisy | mlp | 0.500 / 0.843 | 1.000 / 0.884 | 0.963 / 0.740 | 0.625 / 0.259 | 0.537 / -0.094 |
| random_mnist_noisy | rf | 0.438 / 0.772 | 1.000 / 0.814 | 0.975 / 0.773 | 0.475 / 0.212 | 0.662 / 0.129 |
| random_mnist_noisy | mtl | 0.525 / 0.841 | 1.000 / 0.916 | 0.975 / 0.855 | 0.512 / 0.228 | 0.575 / -0.471 |
