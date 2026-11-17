# Learned vs random probes — colour, generator, k = 64

Probes learned on seeds 0–7 (480 differentiable models), stopped at epoch 34 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–7 (800 models, all kinds) with fixed hyperparameters, scored on seeds [16, 17, 18, 19] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.978 | 0.831 | 0.688 |
| learned | logp | mlp | 0.988 | 0.894 | 0.708 |
| learned | logp | rf | 0.983 | 0.896 | 0.698 |
| learned | logp | mtl | 0.980 | 0.894 | 0.707 |
| learned | entropy | lr | 0.725 | 0.691 | 0.562 |
| learned | entropy | mlp | 0.820 | 0.820 | 0.617 |
| learned | entropy | rf | 0.797 | 0.824 | 0.564 |
| learned | entropy | mtl | 0.843 | 0.824 | 0.533 |
| random_mix | logp | lr | 0.838 | 0.804 | 0.746 |
| random_mix | logp | mlp | 0.858 | 0.912 | 0.762 |
| random_mix | logp | rf | 0.820 | 0.910 | 0.815 |
| random_mix | logp | mtl | 0.887 | 0.904 | 0.598 |
| random_mix | entropy | lr | 0.480 | 0.655 | 0.791 |
| random_mix | entropy | mlp | 0.665 | 0.811 | 0.676 |
| random_mix | entropy | rf | 0.632 | 0.875 | 0.726 |
| random_mix | entropy | mtl | 0.642 | 0.835 | 0.558 |
| random_noise | logp | lr | 0.738 | 0.601 | 0.860 |
| random_noise | logp | mlp | 0.725 | 0.747 | 0.375 |
| random_noise | logp | rf | 0.620 | 0.830 | 0.600 |
| random_noise | logp | mtl | 0.690 | 0.824 | 0.626 |
| random_noise | entropy | lr | 0.463 | 0.342 | 0.679 |
| random_noise | entropy | mlp | 0.502 | 0.592 | 0.553 |
| random_noise | entropy | rf | 0.420 | 0.766 | 0.578 |
| random_noise | entropy | mtl | 0.520 | 0.655 | 0.491 |
| random_mnist | logp | lr | 0.655 | 0.848 | 0.802 |
| random_mnist | logp | mlp | 0.820 | 0.917 | 0.754 |
| random_mnist | logp | rf | 0.787 | 0.925 | 0.846 |
| random_mnist | logp | mtl | 0.802 | 0.905 | 0.605 |
| random_mnist | entropy | lr | 0.560 | 0.698 | 0.774 |
| random_mnist | entropy | mlp | 0.672 | 0.846 | 0.673 |
| random_mnist | entropy | rf | 0.595 | 0.883 | 0.791 |
| random_mnist | entropy | mtl | 0.665 | 0.860 | 0.654 |
| random_smooth | logp | lr | 0.948 | 0.763 | 0.715 |
| random_smooth | logp | mlp | 0.948 | 0.871 | 0.653 |
| random_smooth | logp | rf | 0.868 | 0.870 | 0.695 |
| random_smooth | logp | mtl | 0.960 | 0.896 | 0.686 |
| random_smooth | entropy | lr | 0.608 | 0.572 | 0.734 |
| random_smooth | entropy | mlp | 0.688 | 0.786 | 0.491 |
| random_smooth | entropy | rf | 0.680 | 0.780 | 0.631 |
| random_smooth | entropy | mtl | 0.708 | 0.841 | 0.609 |
| random_mnist_noisy | logp | lr | 0.705 | 0.830 | 0.778 |
| random_mnist_noisy | logp | mlp | 0.805 | 0.891 | 0.778 |
| random_mnist_noisy | logp | rf | 0.770 | 0.907 | 0.827 |
| random_mnist_noisy | logp | mtl | 0.828 | 0.888 | 0.593 |
| random_mnist_noisy | entropy | lr | 0.480 | 0.630 | 0.793 |
| random_mnist_noisy | entropy | mlp | 0.620 | 0.804 | 0.680 |
| random_mnist_noisy | entropy | rf | 0.598 | 0.853 | 0.730 |
| random_mnist_noisy | entropy | mtl | 0.625 | 0.819 | 0.558 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.938 / 0.925 | 0.963 / 0.467 | 1.000 / 0.939 | 0.988 / 0.931 | 1.000 / 0.682 |
| learned | mlp | 0.975 / 0.935 | 0.963 / 0.643 | 1.000 / 0.955 | 1.000 / 0.945 | 1.000 / 0.903 |
| learned | rf | 0.963 / 0.899 | 0.963 / 0.711 | 1.000 / 0.928 | 0.988 / 0.911 | 1.000 / 0.901 |
| learned | mtl | 0.950 / 0.927 | 0.963 / 0.656 | 1.000 / 0.937 | 0.988 / 0.942 | 1.000 / 0.927 |
| random_mix | lr | 0.700 / 0.923 | 0.750 / 0.739 | 0.875 / 0.911 | 0.912 / 0.853 | 0.950 / 0.779 |
| random_mix | mlp | 0.725 / 0.947 | 0.825 / 0.852 | 0.887 / 0.911 | 0.875 / 0.905 | 0.975 / 0.923 |
| random_mix | rf | 0.750 / 0.940 | 0.662 / 0.856 | 0.750 / 0.914 | 1.000 / 0.867 | 0.938 / 0.954 |
| random_mix | mtl | 0.787 / 0.925 | 0.825 / 0.852 | 0.900 / 0.876 | 0.963 / 0.886 | 0.963 / 0.950 |
| random_noise | lr | 0.487 / 0.837 | 0.613 / 0.011 | 0.738 / 0.755 | 0.975 / 0.354 | 0.875 / 0.648 |
| random_noise | mlp | 0.475 / 0.756 | 0.575 / 0.569 | 0.750 / 0.894 | 0.925 / 0.847 | 0.900 / 0.826 |
| random_noise | rf | 0.388 / 0.805 | 0.450 / 0.831 | 0.487 / 0.811 | 0.875 / 0.707 | 0.900 / 0.828 |
| random_noise | mtl | 0.400 / 0.790 | 0.625 / 0.599 | 0.637 / 0.890 | 0.912 / 0.846 | 0.875 / 0.814 |
| random_mnist | lr | 0.613 / 0.938 | 0.475 / 0.803 | 0.662 / 0.944 | 0.850 / 0.885 | 0.675 / 0.744 |
| random_mnist | mlp | 0.688 / 0.951 | 0.812 / 0.899 | 0.750 / 0.943 | 0.963 / 0.919 | 0.887 / 0.863 |
| random_mnist | rf | 0.700 / 0.959 | 0.662 / 0.916 | 0.713 / 0.939 | 0.963 / 0.874 | 0.900 / 0.931 |
| random_mnist | mtl | 0.725 / 0.921 | 0.750 / 0.895 | 0.700 / 0.920 | 0.975 / 0.891 | 0.863 / 0.913 |
| random_smooth | lr | 0.938 / 0.893 | 0.900 / 0.468 | 0.938 / 0.898 | 0.975 / 0.694 | 0.988 / 0.763 |
| random_smooth | mlp | 0.925 / 0.904 | 0.900 / 0.824 | 0.925 / 0.936 | 0.988 / 0.788 | 1.000 / 0.862 |
| random_smooth | rf | 0.762 / 0.867 | 0.825 / 0.855 | 0.875 / 0.879 | 0.900 / 0.757 | 0.975 / 0.919 |
| random_smooth | mtl | 0.938 / 0.912 | 0.938 / 0.842 | 0.950 / 0.916 | 0.975 / 0.840 | 1.000 / 0.908 |
| random_mnist_noisy | lr | 0.600 / 0.926 | 0.600 / 0.679 | 0.613 / 0.898 | 0.875 / 0.881 | 0.838 / 0.756 |
| random_mnist_noisy | mlp | 0.662 / 0.937 | 0.825 / 0.856 | 0.613 / 0.936 | 0.963 / 0.883 | 0.963 / 0.820 |
| random_mnist_noisy | rf | 0.713 / 0.939 | 0.662 / 0.874 | 0.588 / 0.925 | 0.988 / 0.882 | 0.900 / 0.911 |
| random_mnist_noisy | mtl | 0.725 / 0.919 | 0.800 / 0.890 | 0.688 / 0.896 | 0.988 / 0.870 | 0.938 / 0.871 |
