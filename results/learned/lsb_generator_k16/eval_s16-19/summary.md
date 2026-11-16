# Learned vs random probes — lsb, generator, k = 16

Probes learned on seeds 0–15 (1600 differentiable models), stopped at epoch 20 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.848 | 0.773 | 0.695 |
| learned | logp | mlp | 0.850 | 0.827 | 0.771 |
| learned | logp | rf | 0.840 | 0.896 | 0.885 |
| learned | logp | mtl | 0.848 | 0.799 | 0.742 |
| learned | entropy | lr | 0.405 | 0.580 | 0.685 |
| learned | entropy | mlp | 0.403 | 0.684 | 0.776 |
| learned | entropy | rf | 0.640 | 0.844 | 0.832 |
| learned | entropy | mtl | 0.412 | 0.701 | 0.759 |
| random_mix | logp | lr | 0.855 | 0.824 | 0.754 |
| random_mix | logp | mlp | 0.925 | 0.874 | 0.811 |
| random_mix | logp | rf | 0.873 | 0.930 | 0.898 |
| random_mix | logp | mtl | 0.927 | 0.832 | 0.781 |
| random_mix | entropy | lr | 0.370 | 0.770 | 0.763 |
| random_mix | entropy | mlp | 0.435 | 0.772 | 0.754 |
| random_mix | entropy | rf | 0.530 | 0.864 | 0.855 |
| random_mix | entropy | mtl | 0.440 | 0.790 | 0.775 |
| random_noise | logp | lr | 0.690 | 0.472 | 0.350 |
| random_noise | logp | mlp | 0.830 | 0.646 | 0.554 |
| random_noise | logp | rf | 0.787 | 0.852 | 0.840 |
| random_noise | logp | mtl | 0.700 | 0.659 | 0.637 |
| random_noise | entropy | lr | 0.335 | 0.284 | 0.397 |
| random_noise | entropy | mlp | 0.370 | 0.650 | 0.758 |
| random_noise | entropy | rf | 0.512 | 0.748 | 0.737 |
| random_noise | entropy | mtl | 0.330 | 0.670 | 0.725 |
| random_mnist | logp | lr | 0.492 | 0.833 | 0.777 |
| random_mnist | logp | mlp | 0.555 | 0.913 | 0.869 |
| random_mnist | logp | rf | 0.555 | 0.931 | 0.906 |
| random_mnist | logp | mtl | 0.512 | 0.864 | 0.823 |
| random_mnist | entropy | lr | 0.343 | 0.762 | 0.780 |
| random_mnist | entropy | mlp | 0.390 | 0.763 | 0.770 |
| random_mnist | entropy | rf | 0.465 | 0.868 | 0.853 |
| random_mnist | entropy | mtl | 0.360 | 0.852 | 0.807 |
| random_smooth | logp | lr | 0.725 | 0.470 | 0.399 |
| random_smooth | logp | mlp | 0.810 | 0.678 | 0.592 |
| random_smooth | logp | rf | 0.785 | 0.835 | 0.817 |
| random_smooth | logp | mtl | 0.755 | 0.682 | 0.677 |
| random_smooth | entropy | lr | 0.323 | 0.557 | 0.664 |
| random_smooth | entropy | mlp | 0.350 | 0.654 | 0.769 |
| random_smooth | entropy | rf | 0.535 | 0.736 | 0.755 |
| random_smooth | entropy | mtl | 0.335 | 0.679 | 0.752 |
| random_mnist_noisy | logp | lr | 0.823 | 0.859 | 0.779 |
| random_mnist_noisy | logp | mlp | 0.930 | 0.904 | 0.849 |
| random_mnist_noisy | logp | rf | 0.895 | 0.937 | 0.896 |
| random_mnist_noisy | logp | mtl | 0.943 | 0.869 | 0.765 |
| random_mnist_noisy | entropy | lr | 0.458 | 0.707 | 0.732 |
| random_mnist_noisy | entropy | mlp | 0.613 | 0.733 | 0.726 |
| random_mnist_noisy | entropy | rf | 0.672 | 0.865 | 0.846 |
| random_mnist_noisy | entropy | mtl | 0.565 | 0.825 | 0.795 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.988 / 0.371 | 1.000 / 0.850 | 1.000 / 0.695 | 1.000 / -0.282 | 0.250 / -0.320 |
| learned | mlp | 1.000 / 0.521 | 1.000 / 0.906 | 1.000 / 0.794 | 1.000 / 0.014 | 0.250 / -0.660 |
| learned | rf | 1.000 / 0.542 | 1.000 / 0.937 | 1.000 / 0.751 | 1.000 / 0.772 | 0.200 / 0.790 |
| learned | mtl | 0.988 / 0.538 | 1.000 / 0.887 | 1.000 / 0.669 | 1.000 / 0.049 | 0.250 / -0.629 |
| random_mix | lr | 0.875 / 0.836 | 1.000 / 0.448 | 1.000 / 0.742 | 0.825 / -0.580 | 0.575 / 0.236 |
| random_mix | mlp | 0.825 / 0.846 | 1.000 / 0.660 | 1.000 / 0.762 | 1.000 / -0.167 | 0.800 / 0.242 |
| random_mix | rf | 0.700 / 0.866 | 0.963 / 0.753 | 0.938 / 0.789 | 1.000 / 0.583 | 0.762 / 0.918 |
| random_mix | mtl | 0.887 / 0.868 | 1.000 / 0.732 | 1.000 / 0.473 | 1.000 / 0.256 | 0.750 / 0.882 |
| random_noise | lr | 0.938 / 0.168 | 1.000 / 0.714 | 1.000 / 0.185 | 0.263 / -0.245 | 0.250 / 0.235 |
| random_noise | mlp | 0.912 / 0.268 | 1.000 / 0.868 | 1.000 / 0.421 | 1.000 / -0.594 | 0.237 / 0.218 |
| random_noise | rf | 0.775 / 0.400 | 0.988 / 0.904 | 0.975 / 0.398 | 1.000 / 0.829 | 0.200 / 0.815 |
| random_noise | mtl | 0.938 / 0.152 | 1.000 / 0.694 | 1.000 / 0.264 | 0.312 / -0.394 | 0.250 / 0.254 |
| random_mnist | lr | 0.562 / 0.835 | 0.412 / 0.523 | 0.350 / 0.664 | 0.688 / -0.281 | 0.450 / 0.310 |
| random_mnist | mlp | 0.438 / 0.851 | 0.362 / 0.712 | 0.250 / 0.801 | 1.000 / 0.134 | 0.725 / 0.576 |
| random_mnist | rf | 0.425 / 0.898 | 0.362 / 0.690 | 0.287 / 0.845 | 0.988 / 0.675 | 0.713 / 0.911 |
| random_mnist | mtl | 0.438 / 0.848 | 0.325 / 0.681 | 0.237 / 0.609 | 1.000 / 0.095 | 0.562 / 0.842 |
| random_smooth | lr | 0.950 / 0.032 | 1.000 / 0.745 | 1.000 / 0.090 | 0.425 / -0.634 | 0.250 / 0.322 |
| random_smooth | mlp | 0.950 / 0.225 | 1.000 / 0.874 | 1.000 / 0.386 | 0.850 / -0.402 | 0.250 / 0.211 |
| random_smooth | rf | 0.775 / 0.295 | 0.975 / 0.884 | 0.975 / 0.249 | 0.988 / 0.765 | 0.212 / 0.807 |
| random_smooth | mtl | 0.938 / 0.291 | 0.988 / 0.549 | 1.000 / 0.211 | 0.600 / -0.188 | 0.250 / 0.249 |
| random_mnist_noisy | lr | 0.762 / 0.878 | 0.988 / 0.764 | 0.975 / 0.694 | 0.637 / -0.008 | 0.750 / 0.215 |
| random_mnist_noisy | mlp | 0.762 / 0.899 | 0.988 / 0.809 | 0.988 / 0.762 | 1.000 / 0.316 | 0.912 / 0.279 |
| random_mnist_noisy | rf | 0.600 / 0.876 | 1.000 / 0.776 | 0.938 / 0.776 | 0.975 / 0.734 | 0.963 / 0.924 |
| random_mnist_noisy | mtl | 0.800 / 0.840 | 1.000 / 0.724 | 1.000 / 0.676 | 1.000 / 0.367 | 0.912 / 0.903 |
