# Learned vs random probes — lsb, anchored_generator, k = 64

Probes learned on seeds 0–15 (1600 differentiable models), stopped at epoch 16 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.557 | 0.908 | 0.825 |
| learned | logp | mlp | 0.578 | 0.941 | 0.871 |
| learned | logp | rf | 0.618 | 0.933 | 0.913 |
| learned | logp | mtl | 0.570 | 0.893 | 0.791 |
| learned | entropy | lr | 0.500 | 0.833 | 0.883 |
| learned | entropy | mlp | 0.545 | 0.865 | 0.875 |
| learned | entropy | rf | 0.618 | 0.888 | 0.877 |
| learned | entropy | mtl | 0.573 | 0.898 | 0.861 |
| random_mix | logp | lr | 0.960 | 0.882 | 0.784 |
| random_mix | logp | mlp | 0.988 | 0.927 | 0.837 |
| random_mix | logp | rf | 0.958 | 0.952 | 0.916 |
| random_mix | logp | mtl | 0.975 | 0.912 | 0.826 |
| random_mix | entropy | lr | 0.545 | 0.804 | 0.794 |
| random_mix | entropy | mlp | 0.662 | 0.838 | 0.822 |
| random_mix | entropy | rf | 0.720 | 0.911 | 0.884 |
| random_mix | entropy | mtl | 0.618 | 0.891 | 0.859 |
| random_noise | logp | lr | 0.800 | 0.531 | 0.441 |
| random_noise | logp | mlp | 0.820 | 0.691 | 0.637 |
| random_noise | logp | rf | 0.797 | 0.848 | 0.830 |
| random_noise | logp | mtl | 0.767 | 0.702 | 0.666 |
| random_noise | entropy | lr | 0.383 | 0.528 | 0.647 |
| random_noise | entropy | mlp | 0.375 | 0.632 | 0.761 |
| random_noise | entropy | rf | 0.562 | 0.777 | 0.810 |
| random_noise | entropy | mtl | 0.378 | 0.604 | 0.719 |
| random_mnist | logp | lr | 0.583 | 0.874 | 0.807 |
| random_mnist | logp | mlp | 0.618 | 0.933 | 0.873 |
| random_mnist | logp | rf | 0.588 | 0.936 | 0.913 |
| random_mnist | logp | mtl | 0.635 | 0.894 | 0.820 |
| random_mnist | entropy | lr | 0.453 | 0.846 | 0.885 |
| random_mnist | entropy | mlp | 0.552 | 0.867 | 0.864 |
| random_mnist | entropy | rf | 0.540 | 0.905 | 0.883 |
| random_mnist | entropy | mtl | 0.510 | 0.896 | 0.833 |
| random_smooth | logp | lr | 0.755 | 0.515 | 0.429 |
| random_smooth | logp | mlp | 0.815 | 0.738 | 0.651 |
| random_smooth | logp | rf | 0.812 | 0.844 | 0.825 |
| random_smooth | logp | mtl | 0.787 | 0.725 | 0.683 |
| random_smooth | entropy | lr | 0.352 | 0.524 | 0.656 |
| random_smooth | entropy | mlp | 0.403 | 0.649 | 0.769 |
| random_smooth | entropy | rf | 0.585 | 0.777 | 0.786 |
| random_smooth | entropy | mtl | 0.398 | 0.623 | 0.757 |
| random_mnist_noisy | logp | lr | 0.993 | 0.893 | 0.804 |
| random_mnist_noisy | logp | mlp | 0.990 | 0.934 | 0.869 |
| random_mnist_noisy | logp | rf | 0.985 | 0.942 | 0.905 |
| random_mnist_noisy | logp | mtl | 0.995 | 0.929 | 0.818 |
| random_mnist_noisy | entropy | lr | 0.665 | 0.852 | 0.857 |
| random_mnist_noisy | entropy | mlp | 0.780 | 0.865 | 0.855 |
| random_mnist_noisy | entropy | rf | 0.830 | 0.896 | 0.858 |
| random_mnist_noisy | entropy | mtl | 0.748 | 0.897 | 0.867 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.463 / 0.898 | 0.388 / 0.737 | 0.412 / 0.811 | 1.000 / -0.237 | 0.525 / 0.742 |
| learned | mlp | 0.412 / 0.920 | 0.388 / 0.837 | 0.375 / 0.881 | 1.000 / 0.442 | 0.713 / 0.899 |
| learned | rf | 0.537 / 0.896 | 0.375 / 0.801 | 0.325 / 0.790 | 1.000 / 0.781 | 0.850 / 0.946 |
| learned | mtl | 0.450 / 0.903 | 0.400 / 0.677 | 0.362 / 0.700 | 1.000 / 0.460 | 0.637 / 0.887 |
| random_mix | lr | 0.975 / 0.908 | 1.000 / 0.764 | 1.000 / 0.810 | 0.963 / -0.254 | 0.863 / 0.397 |
| random_mix | mlp | 0.975 / 0.923 | 1.000 / 0.890 | 1.000 / 0.854 | 1.000 / 0.350 | 0.963 / 0.619 |
| random_mix | rf | 0.812 / 0.898 | 1.000 / 0.851 | 0.988 / 0.872 | 1.000 / 0.759 | 0.988 / 0.968 |
| random_mix | mtl | 0.975 / 0.938 | 1.000 / 0.831 | 1.000 / 0.763 | 1.000 / 0.323 | 0.900 / 0.925 |
| random_noise | lr | 0.950 / 0.214 | 1.000 / 0.685 | 1.000 / 0.383 | 0.800 / -0.434 | 0.250 / 0.316 |
| random_noise | mlp | 0.912 / 0.348 | 1.000 / 0.776 | 1.000 / 0.447 | 0.938 / -0.420 | 0.250 / 0.281 |
| random_noise | rf | 0.825 / 0.342 | 1.000 / 0.887 | 0.988 / 0.438 | 1.000 / 0.840 | 0.175 / 0.794 |
| random_noise | mtl | 0.925 / 0.313 | 1.000 / 0.786 | 1.000 / 0.340 | 0.662 / -0.384 | 0.250 / 0.286 |
| random_mnist | lr | 0.463 / 0.883 | 0.400 / 0.750 | 0.450 / 0.748 | 1.000 / -0.420 | 0.600 / 0.397 |
| random_mnist | mlp | 0.375 / 0.923 | 0.412 / 0.845 | 0.400 / 0.889 | 1.000 / 0.139 | 0.900 / 0.667 |
| random_mnist | rf | 0.412 / 0.911 | 0.463 / 0.771 | 0.325 / 0.870 | 1.000 / 0.769 | 0.738 / 0.900 |
| random_mnist | mtl | 0.450 / 0.914 | 0.412 / 0.723 | 0.450 / 0.686 | 1.000 / 0.326 | 0.863 / 0.950 |
| random_smooth | lr | 0.963 / 0.071 | 1.000 / 0.733 | 1.000 / 0.186 | 0.562 / -0.520 | 0.250 / 0.246 |
| random_smooth | mlp | 0.963 / 0.329 | 1.000 / 0.854 | 1.000 / 0.495 | 0.863 / -0.457 | 0.250 / 0.242 |
| random_smooth | rf | 0.900 / 0.316 | 0.988 / 0.887 | 0.963 / 0.328 | 0.988 / 0.807 | 0.225 / 0.804 |
| random_smooth | mtl | 0.950 / 0.324 | 1.000 / 0.807 | 1.000 / 0.323 | 0.738 / 0.001 | 0.250 / 0.186 |
| random_mnist_noisy | lr | 0.963 / 0.912 | 1.000 / 0.787 | 1.000 / 0.832 | 1.000 / -0.256 | 1.000 / 0.377 |
| random_mnist_noisy | mlp | 0.975 / 0.933 | 1.000 / 0.868 | 1.000 / 0.895 | 1.000 / 0.457 | 0.975 / 0.484 |
| random_mnist_noisy | rf | 0.938 / 0.920 | 1.000 / 0.783 | 1.000 / 0.869 | 1.000 / 0.623 | 0.988 / 0.941 |
| random_mnist_noisy | mtl | 0.975 / 0.920 | 1.000 / 0.848 | 1.000 / 0.831 | 1.000 / 0.486 | 1.000 / 0.919 |
