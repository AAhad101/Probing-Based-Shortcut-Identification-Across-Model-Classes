# Learned vs random probes — colour, generator, k = 64

Probes learned on seeds 0–7 (480 differentiable models), stopped at epoch 28 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–7 (800 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.973 | 0.822 | 0.710 |
| learned | logp | mlp | 0.978 | 0.886 | 0.651 |
| learned | logp | rf | 0.965 | 0.893 | 0.721 |
| learned | logp | mtl | 0.975 | 0.893 | 0.650 |
| learned | entropy | lr | 0.745 | 0.710 | 0.459 |
| learned | entropy | mlp | 0.795 | 0.773 | 0.587 |
| learned | entropy | rf | 0.762 | 0.813 | 0.607 |
| learned | entropy | mtl | 0.787 | 0.812 | 0.571 |
| random_mix | logp | lr | 0.695 | 0.786 | 0.737 |
| random_mix | logp | mlp | 0.825 | 0.901 | 0.756 |
| random_mix | logp | rf | 0.748 | 0.897 | 0.753 |
| random_mix | logp | mtl | 0.818 | 0.889 | 0.591 |
| random_mix | entropy | lr | 0.425 | 0.572 | 0.690 |
| random_mix | entropy | mlp | 0.590 | 0.753 | 0.609 |
| random_mix | entropy | rf | 0.555 | 0.785 | 0.641 |
| random_mix | entropy | mtl | 0.585 | 0.779 | 0.503 |
| random_noise | logp | lr | 0.583 | 0.502 | 0.815 |
| random_noise | logp | mlp | 0.642 | 0.686 | 0.294 |
| random_noise | logp | rf | 0.535 | 0.787 | 0.524 |
| random_noise | logp | mtl | 0.585 | 0.772 | 0.497 |
| random_noise | entropy | lr | 0.350 | 0.258 | 0.521 |
| random_noise | entropy | mlp | 0.407 | 0.479 | 0.425 |
| random_noise | entropy | rf | 0.400 | 0.611 | 0.520 |
| random_noise | entropy | mtl | 0.400 | 0.573 | 0.405 |
| random_mnist | logp | lr | 0.535 | 0.847 | 0.813 |
| random_mnist | logp | mlp | 0.698 | 0.882 | 0.611 |
| random_mnist | logp | rf | 0.680 | 0.903 | 0.776 |
| random_mnist | logp | mtl | 0.718 | 0.852 | 0.493 |
| random_mnist | entropy | lr | 0.430 | 0.718 | 0.840 |
| random_mnist | entropy | mlp | 0.550 | 0.841 | 0.596 |
| random_mnist | entropy | rf | 0.568 | 0.838 | 0.721 |
| random_mnist | entropy | mtl | 0.537 | 0.804 | 0.500 |
| random_smooth | logp | lr | 0.877 | 0.741 | 0.708 |
| random_smooth | logp | mlp | 0.902 | 0.885 | 0.629 |
| random_smooth | logp | rf | 0.835 | 0.817 | 0.636 |
| random_smooth | logp | mtl | 0.902 | 0.898 | 0.619 |
| random_smooth | entropy | lr | 0.477 | 0.478 | 0.599 |
| random_smooth | entropy | mlp | 0.630 | 0.730 | 0.461 |
| random_smooth | entropy | rf | 0.547 | 0.708 | 0.579 |
| random_smooth | entropy | mtl | 0.637 | 0.761 | 0.486 |
| random_mnist_noisy | logp | lr | 0.627 | 0.836 | 0.759 |
| random_mnist_noisy | logp | mlp | 0.770 | 0.898 | 0.689 |
| random_mnist_noisy | logp | rf | 0.705 | 0.897 | 0.797 |
| random_mnist_noisy | logp | mtl | 0.782 | 0.858 | 0.474 |
| random_mnist_noisy | entropy | lr | 0.470 | 0.647 | 0.756 |
| random_mnist_noisy | entropy | mlp | 0.608 | 0.821 | 0.639 |
| random_mnist_noisy | entropy | rf | 0.593 | 0.808 | 0.719 |
| random_mnist_noisy | entropy | mtl | 0.593 | 0.811 | 0.491 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.900 / 0.893 | 1.000 / 0.382 | 0.975 / 0.924 | 0.988 / 0.906 | 1.000 / 0.823 |
| learned | mlp | 0.912 / 0.890 | 1.000 / 0.760 | 0.988 / 0.913 | 0.988 / 0.911 | 1.000 / 0.904 |
| learned | rf | 0.900 / 0.895 | 1.000 / 0.790 | 0.975 / 0.878 | 0.963 / 0.886 | 0.988 / 0.836 |
| learned | mtl | 0.912 / 0.880 | 1.000 / 0.773 | 0.975 / 0.896 | 0.988 / 0.905 | 1.000 / 0.900 |
| random_mix | lr | 0.738 / 0.885 | 0.500 / 0.604 | 0.725 / 0.887 | 0.838 / 0.853 | 0.675 / 0.946 |
| random_mix | mlp | 0.750 / 0.922 | 0.775 / 0.846 | 0.762 / 0.920 | 0.912 / 0.916 | 0.925 / 0.957 |
| random_mix | rf | 0.738 / 0.920 | 0.550 / 0.803 | 0.588 / 0.907 | 0.988 / 0.839 | 0.875 / 0.882 |
| random_mix | mtl | 0.775 / 0.919 | 0.700 / 0.849 | 0.750 / 0.887 | 1.000 / 0.903 | 0.863 / 0.939 |
| random_noise | lr | 0.463 / 0.765 | 0.375 / -0.362 | 0.500 / 0.649 | 0.925 / 0.049 | 0.650 / 0.376 |
| random_noise | mlp | 0.475 / 0.823 | 0.525 / 0.695 | 0.575 / 0.830 | 0.863 / 0.819 | 0.775 / 0.642 |
| random_noise | rf | 0.388 / 0.835 | 0.475 / 0.789 | 0.237 / 0.703 | 0.838 / 0.715 | 0.738 / 0.713 |
| random_noise | mtl | 0.388 / 0.815 | 0.388 / 0.698 | 0.550 / 0.847 | 0.912 / 0.796 | 0.688 / 0.664 |
| random_mnist | lr | 0.512 / 0.940 | 0.350 / 0.694 | 0.500 / 0.923 | 0.775 / 0.900 | 0.537 / 0.919 |
| random_mnist | mlp | 0.575 / 0.933 | 0.675 / 0.735 | 0.562 / 0.933 | 0.838 / 0.913 | 0.838 / 0.900 |
| random_mnist | rf | 0.725 / 0.959 | 0.575 / 0.774 | 0.350 / 0.918 | 0.975 / 0.868 | 0.775 / 0.896 |
| random_mnist | mtl | 0.625 / 0.885 | 0.637 / 0.689 | 0.600 / 0.914 | 0.938 / 0.883 | 0.787 / 0.924 |
| random_smooth | lr | 0.900 / 0.808 | 0.738 / 0.414 | 0.887 / 0.891 | 0.975 / 0.656 | 0.887 / 0.743 |
| random_smooth | mlp | 0.887 / 0.854 | 0.812 / 0.854 | 0.875 / 0.912 | 0.988 / 0.882 | 0.950 / 0.911 |
| random_smooth | rf | 0.863 / 0.785 | 0.738 / 0.825 | 0.762 / 0.816 | 0.925 / 0.739 | 0.887 / 0.818 |
| random_smooth | mtl | 0.912 / 0.870 | 0.812 / 0.839 | 0.863 / 0.906 | 0.988 / 0.893 | 0.938 / 0.934 |
| random_mnist_noisy | lr | 0.525 / 0.909 | 0.512 / 0.737 | 0.550 / 0.916 | 0.863 / 0.853 | 0.688 / 0.895 |
| random_mnist_noisy | mlp | 0.562 / 0.933 | 0.713 / 0.814 | 0.662 / 0.937 | 0.950 / 0.896 | 0.963 / 0.867 |
| random_mnist_noisy | rf | 0.700 / 0.920 | 0.562 / 0.881 | 0.338 / 0.899 | 1.000 / 0.893 | 0.925 / 0.880 |
| random_mnist_noisy | mtl | 0.675 / 0.841 | 0.700 / 0.791 | 0.613 / 0.932 | 0.963 / 0.851 | 0.963 / 0.887 |
