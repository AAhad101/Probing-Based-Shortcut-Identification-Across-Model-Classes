# Learned vs random probes — colour, generator, k = 16

Probes learned on seeds 0–15 (960 differentiable models), stopped at epoch 35 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.953 | 0.823 | 0.545 |
| learned | logp | mlp | 0.963 | 0.875 | 0.673 |
| learned | logp | rf | 0.892 | 0.889 | 0.736 |
| learned | logp | mtl | 0.960 | 0.896 | 0.704 |
| learned | entropy | lr | 0.573 | 0.552 | 0.417 |
| learned | entropy | mlp | 0.662 | 0.605 | 0.494 |
| learned | entropy | rf | 0.750 | 0.696 | 0.500 |
| learned | entropy | mtl | 0.680 | 0.635 | 0.416 |
| random_mix | logp | lr | 0.583 | 0.782 | 0.520 |
| random_mix | logp | mlp | 0.675 | 0.839 | 0.665 |
| random_mix | logp | rf | 0.652 | 0.853 | 0.646 |
| random_mix | logp | mtl | 0.662 | 0.845 | 0.590 |
| random_mix | entropy | lr | 0.305 | 0.705 | 0.498 |
| random_mix | entropy | mlp | 0.405 | 0.728 | 0.548 |
| random_mix | entropy | rf | 0.487 | 0.789 | 0.616 |
| random_mix | entropy | mtl | 0.405 | 0.716 | 0.536 |
| random_noise | logp | lr | 0.435 | 0.182 | 0.149 |
| random_noise | logp | mlp | 0.512 | 0.200 | 0.217 |
| random_noise | logp | rf | 0.502 | 0.561 | 0.225 |
| random_noise | logp | mtl | 0.440 | 0.316 | 0.333 |
| random_noise | entropy | lr | 0.295 | 0.134 | 0.104 |
| random_noise | entropy | mlp | 0.345 | 0.160 | 0.206 |
| random_noise | entropy | rf | 0.330 | 0.409 | 0.345 |
| random_noise | entropy | mtl | 0.300 | 0.303 | 0.313 |
| random_mnist | logp | lr | 0.613 | 0.839 | 0.687 |
| random_mnist | logp | mlp | 0.750 | 0.881 | 0.760 |
| random_mnist | logp | rf | 0.677 | 0.901 | 0.729 |
| random_mnist | logp | mtl | 0.748 | 0.899 | 0.661 |
| random_mnist | entropy | lr | 0.357 | 0.804 | 0.705 |
| random_mnist | entropy | mlp | 0.440 | 0.805 | 0.699 |
| random_mnist | entropy | rf | 0.520 | 0.848 | 0.632 |
| random_mnist | entropy | mtl | 0.430 | 0.811 | 0.584 |
| random_smooth | logp | lr | 0.507 | 0.262 | 0.288 |
| random_smooth | logp | mlp | 0.525 | 0.235 | 0.229 |
| random_smooth | logp | rf | 0.598 | 0.560 | 0.219 |
| random_smooth | logp | mtl | 0.527 | 0.335 | 0.282 |
| random_smooth | entropy | lr | 0.285 | 0.086 | 0.129 |
| random_smooth | entropy | mlp | 0.292 | 0.176 | 0.288 |
| random_smooth | entropy | rf | 0.330 | 0.385 | 0.356 |
| random_smooth | entropy | mtl | 0.320 | 0.284 | 0.288 |
| random_mnist_noisy | logp | lr | 0.547 | 0.625 | 0.427 |
| random_mnist_noisy | logp | mlp | 0.620 | 0.807 | 0.681 |
| random_mnist_noisy | logp | rf | 0.580 | 0.873 | 0.723 |
| random_mnist_noisy | logp | mtl | 0.583 | 0.873 | 0.614 |
| random_mnist_noisy | entropy | lr | 0.323 | 0.356 | 0.235 |
| random_mnist_noisy | entropy | mlp | 0.378 | 0.663 | 0.414 |
| random_mnist_noisy | entropy | rf | 0.438 | 0.768 | 0.563 |
| random_mnist_noisy | entropy | mtl | 0.393 | 0.721 | 0.473 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.988 / 0.927 | 0.850 / 0.639 | 1.000 / 0.904 | 0.988 / 0.907 | 0.938 / 0.706 |
| learned | mlp | 0.988 / 0.933 | 0.838 / 0.679 | 1.000 / 0.940 | 0.988 / 0.932 | 1.000 / 0.716 |
| learned | rf | 1.000 / 0.928 | 0.675 / 0.789 | 1.000 / 0.939 | 0.963 / 0.914 | 0.825 / 0.656 |
| learned | mtl | 0.988 / 0.918 | 0.838 / 0.753 | 1.000 / 0.934 | 0.988 / 0.905 | 0.988 / 0.731 |
| random_mix | lr | 0.650 / 0.926 | 0.300 / 0.655 | 0.812 / 0.781 | 0.863 / 0.767 | 0.287 / 0.727 |
| random_mix | mlp | 0.738 / 0.916 | 0.400 / 0.675 | 0.863 / 0.845 | 0.950 / 0.834 | 0.425 / 0.735 |
| random_mix | rf | 0.637 / 0.927 | 0.325 / 0.810 | 0.800 / 0.866 | 1.000 / 0.827 | 0.500 / 0.664 |
| random_mix | mtl | 0.738 / 0.885 | 0.312 / 0.729 | 0.900 / 0.785 | 0.963 / 0.852 | 0.400 / 0.809 |
| random_noise | lr | 0.613 / -0.239 | 0.225 / 0.176 | 0.863 / 0.323 | 0.225 / -0.131 | 0.250 / 0.501 |
| random_noise | mlp | 0.700 / -0.118 | 0.250 / -0.365 | 0.887 / 0.376 | 0.475 / -0.085 | 0.250 / 0.739 |
| random_noise | rf | 0.537 / 0.138 | 0.225 / 0.791 | 0.550 / 0.567 | 0.838 / 0.718 | 0.362 / 0.549 |
| random_noise | mtl | 0.613 / 0.177 | 0.275 / 0.226 | 0.863 / 0.513 | 0.200 / 0.142 | 0.250 / 0.551 |
| random_mnist | lr | 0.700 / 0.936 | 0.275 / 0.746 | 0.887 / 0.880 | 0.825 / 0.726 | 0.375 / 0.702 |
| random_mnist | mlp | 0.738 / 0.936 | 0.500 / 0.811 | 0.950 / 0.918 | 0.950 / 0.783 | 0.613 / 0.714 |
| random_mnist | rf | 0.700 / 0.951 | 0.350 / 0.852 | 0.925 / 0.927 | 0.975 / 0.819 | 0.438 / 0.770 |
| random_mnist | mtl | 0.800 / 0.916 | 0.388 / 0.855 | 0.950 / 0.922 | 0.963 / 0.804 | 0.637 / 0.931 |
| random_smooth | lr | 0.838 / -0.057 | 0.212 / 0.088 | 0.900 / 0.386 | 0.338 / 0.158 | 0.250 / 0.649 |
| random_smooth | mlp | 0.875 / -0.076 | 0.225 / -0.375 | 0.963 / 0.424 | 0.312 / 0.029 | 0.250 / 0.739 |
| random_smooth | rf | 0.738 / 0.182 | 0.225 / 0.783 | 0.688 / 0.546 | 0.900 / 0.703 | 0.438 / 0.554 |
| random_smooth | mtl | 0.838 / 0.261 | 0.225 / 0.229 | 0.938 / 0.592 | 0.388 / 0.494 | 0.250 / 0.691 |
| random_mnist_noisy | lr | 0.600 / 0.886 | 0.225 / 0.761 | 0.762 / 0.798 | 0.900 / 0.588 | 0.250 / 0.028 |
| random_mnist_noisy | mlp | 0.637 / 0.870 | 0.338 / 0.790 | 0.787 / 0.867 | 0.975 / 0.725 | 0.362 / 0.632 |
| random_mnist_noisy | rf | 0.575 / 0.899 | 0.275 / 0.852 | 0.675 / 0.871 | 0.963 / 0.822 | 0.412 / 0.651 |
| random_mnist_noisy | mtl | 0.650 / 0.877 | 0.250 / 0.833 | 0.825 / 0.895 | 0.950 / 0.838 | 0.237 / 0.628 |
