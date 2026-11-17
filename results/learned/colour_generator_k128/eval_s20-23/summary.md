# Learned vs random probes — colour, generator, k = 128

Probes learned on seeds 0–15 (960 differentiable models), stopped at epoch 28 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 1.000 | 0.895 | 0.658 |
| learned | logp | mlp | 1.000 | 0.950 | 0.823 |
| learned | logp | rf | 1.000 | 0.939 | 0.827 |
| learned | logp | mtl | 1.000 | 0.937 | 0.752 |
| learned | entropy | lr | 0.940 | 0.799 | 0.596 |
| learned | entropy | mlp | 0.948 | 0.871 | 0.642 |
| learned | entropy | rf | 0.953 | 0.870 | 0.663 |
| learned | entropy | mtl | 0.938 | 0.844 | 0.561 |
| random_mix | logp | lr | 0.718 | 0.862 | 0.643 |
| random_mix | logp | mlp | 0.800 | 0.906 | 0.721 |
| random_mix | logp | rf | 0.750 | 0.896 | 0.715 |
| random_mix | logp | mtl | 0.775 | 0.912 | 0.687 |
| random_mix | entropy | lr | 0.440 | 0.782 | 0.632 |
| random_mix | entropy | mlp | 0.535 | 0.824 | 0.673 |
| random_mix | entropy | rf | 0.698 | 0.876 | 0.699 |
| random_mix | entropy | mtl | 0.575 | 0.818 | 0.601 |
| random_noise | logp | lr | 0.573 | 0.271 | 0.247 |
| random_noise | logp | mlp | 0.502 | 0.234 | 0.281 |
| random_noise | logp | rf | 0.540 | 0.561 | 0.252 |
| random_noise | logp | mtl | 0.448 | 0.371 | 0.319 |
| random_noise | entropy | lr | 0.333 | 0.116 | 0.166 |
| random_noise | entropy | mlp | 0.357 | 0.123 | 0.162 |
| random_noise | entropy | rf | 0.325 | 0.367 | 0.297 |
| random_noise | entropy | mtl | 0.338 | 0.308 | 0.243 |
| random_mnist | logp | lr | 0.782 | 0.871 | 0.654 |
| random_mnist | logp | mlp | 0.843 | 0.912 | 0.710 |
| random_mnist | logp | rf | 0.767 | 0.912 | 0.734 |
| random_mnist | logp | mtl | 0.830 | 0.911 | 0.689 |
| random_mnist | entropy | lr | 0.573 | 0.842 | 0.621 |
| random_mnist | entropy | mlp | 0.650 | 0.868 | 0.643 |
| random_mnist | entropy | rf | 0.718 | 0.887 | 0.689 |
| random_mnist | entropy | mtl | 0.685 | 0.831 | 0.512 |
| random_smooth | logp | lr | 0.645 | 0.282 | 0.252 |
| random_smooth | logp | mlp | 0.635 | 0.292 | 0.233 |
| random_smooth | logp | rf | 0.665 | 0.615 | 0.276 |
| random_smooth | logp | mtl | 0.640 | 0.434 | 0.283 |
| random_smooth | entropy | lr | 0.307 | 0.248 | 0.337 |
| random_smooth | entropy | mlp | 0.310 | 0.297 | 0.305 |
| random_smooth | entropy | rf | 0.403 | 0.368 | 0.233 |
| random_smooth | entropy | mtl | 0.333 | 0.318 | 0.273 |
| random_mnist_noisy | logp | lr | 0.725 | 0.806 | 0.527 |
| random_mnist_noisy | logp | mlp | 0.735 | 0.886 | 0.638 |
| random_mnist_noisy | logp | rf | 0.688 | 0.877 | 0.664 |
| random_mnist_noisy | logp | mtl | 0.693 | 0.874 | 0.636 |
| random_mnist_noisy | entropy | lr | 0.463 | 0.707 | 0.536 |
| random_mnist_noisy | entropy | mlp | 0.570 | 0.813 | 0.583 |
| random_mnist_noisy | entropy | rf | 0.562 | 0.823 | 0.570 |
| random_mnist_noisy | entropy | mtl | 0.530 | 0.770 | 0.456 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 1.000 / 0.937 | 1.000 / 0.852 | 1.000 / 0.907 | 1.000 / 0.932 | 1.000 / 0.847 |
| learned | mlp | 1.000 / 0.955 | 1.000 / 0.906 | 1.000 / 0.973 | 1.000 / 0.953 | 1.000 / 0.891 |
| learned | rf | 1.000 / 0.934 | 1.000 / 0.897 | 1.000 / 0.969 | 1.000 / 0.955 | 1.000 / 0.855 |
| learned | mtl | 1.000 / 0.947 | 1.000 / 0.895 | 1.000 / 0.939 | 1.000 / 0.945 | 1.000 / 0.919 |
| random_mix | lr | 0.850 / 0.940 | 0.412 / 0.749 | 0.925 / 0.910 | 0.925 / 0.878 | 0.475 / 0.712 |
| random_mix | mlp | 0.825 / 0.931 | 0.525 / 0.800 | 0.950 / 0.942 | 0.938 / 0.907 | 0.762 / 0.840 |
| random_mix | rf | 0.838 / 0.946 | 0.450 / 0.807 | 0.900 / 0.929 | 0.975 / 0.904 | 0.588 / 0.657 |
| random_mix | mtl | 0.863 / 0.900 | 0.500 / 0.857 | 0.950 / 0.903 | 0.925 / 0.926 | 0.637 / 0.902 |
| random_noise | lr | 0.863 / 0.047 | 0.312 / 0.705 | 0.925 / 0.359 | 0.512 / 0.003 | 0.250 / -0.069 |
| random_noise | mlp | 0.787 / 0.119 | 0.237 / -0.052 | 0.863 / 0.450 | 0.375 / 0.086 | 0.250 / 0.733 |
| random_noise | rf | 0.562 / 0.197 | 0.300 / 0.744 | 0.613 / 0.538 | 0.887 / 0.732 | 0.338 / 0.567 |
| random_noise | mtl | 0.688 / 0.354 | 0.250 / 0.463 | 0.787 / 0.621 | 0.263 / 0.312 | 0.250 / 0.727 |
| random_mnist | lr | 0.825 / 0.933 | 0.500 / 0.816 | 0.950 / 0.922 | 0.938 / 0.896 | 0.700 / 0.738 |
| random_mnist | mlp | 0.838 / 0.962 | 0.675 / 0.794 | 0.963 / 0.965 | 0.975 / 0.908 | 0.762 / 0.877 |
| random_mnist | rf | 0.738 / 0.956 | 0.463 / 0.819 | 0.963 / 0.952 | 0.975 / 0.914 | 0.700 / 0.876 |
| random_mnist | mtl | 0.825 / 0.941 | 0.675 / 0.902 | 0.963 / 0.929 | 0.938 / 0.847 | 0.750 / 0.865 |
| random_smooth | lr | 1.000 / 0.168 | 0.287 / 0.618 | 0.975 / 0.408 | 0.713 / 0.258 | 0.250 / -0.414 |
| random_smooth | mlp | 0.988 / 0.275 | 0.300 / -0.081 | 1.000 / 0.503 | 0.637 / 0.353 | 0.250 / 0.743 |
| random_smooth | rf | 0.812 / 0.389 | 0.275 / 0.840 | 0.800 / 0.548 | 0.912 / 0.748 | 0.525 / 0.497 |
| random_smooth | mtl | 0.975 / 0.567 | 0.325 / 0.643 | 0.988 / 0.544 | 0.662 / 0.626 | 0.250 / 0.031 |
| random_mnist_noisy | lr | 0.938 / 0.916 | 0.350 / 0.731 | 0.900 / 0.916 | 0.963 / 0.748 | 0.475 / 0.623 |
| random_mnist_noisy | mlp | 0.900 / 0.950 | 0.412 / 0.838 | 0.900 / 0.935 | 0.950 / 0.861 | 0.512 / 0.622 |
| random_mnist_noisy | rf | 0.762 / 0.938 | 0.350 / 0.786 | 0.812 / 0.903 | 0.988 / 0.881 | 0.525 / 0.632 |
| random_mnist_noisy | mtl | 0.875 / 0.931 | 0.312 / 0.792 | 0.900 / 0.883 | 0.988 / 0.865 | 0.388 / 0.641 |
