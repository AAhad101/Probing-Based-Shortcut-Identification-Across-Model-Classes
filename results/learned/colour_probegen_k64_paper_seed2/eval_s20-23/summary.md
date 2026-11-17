# Learned vs random probes — colour, probegen, k = 64

Probes learned on seeds 0–15 (960 differentiable models), stopped at epoch 11 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.333 | 0.109 | 0.088 |
| learned | logp | mlp | 0.330 | 0.208 | 0.322 |
| learned | logp | rf | 0.440 | 0.494 | 0.269 |
| learned | logp | mtl | 0.325 | 0.260 | 0.313 |
| learned | entropy | lr | 0.260 | 0.066 | 0.185 |
| learned | entropy | mlp | 0.260 | 0.129 | 0.266 |
| learned | entropy | rf | 0.328 | 0.317 | 0.183 |
| learned | entropy | mtl | 0.263 | 0.341 | 0.260 |
| random_mix | logp | lr | 0.665 | 0.845 | 0.631 |
| random_mix | logp | mlp | 0.740 | 0.892 | 0.743 |
| random_mix | logp | rf | 0.708 | 0.900 | 0.732 |
| random_mix | logp | mtl | 0.760 | 0.898 | 0.680 |
| random_mix | entropy | lr | 0.395 | 0.816 | 0.696 |
| random_mix | entropy | mlp | 0.517 | 0.821 | 0.662 |
| random_mix | entropy | rf | 0.573 | 0.867 | 0.671 |
| random_mix | entropy | mtl | 0.480 | 0.821 | 0.583 |
| random_noise | logp | lr | 0.550 | 0.229 | 0.202 |
| random_noise | logp | mlp | 0.512 | 0.240 | 0.292 |
| random_noise | logp | rf | 0.517 | 0.564 | 0.238 |
| random_noise | logp | mtl | 0.407 | 0.375 | 0.404 |
| random_noise | entropy | lr | 0.292 | 0.141 | 0.256 |
| random_noise | entropy | mlp | 0.330 | 0.189 | 0.314 |
| random_noise | entropy | rf | 0.340 | 0.407 | 0.260 |
| random_noise | entropy | mtl | 0.355 | 0.325 | 0.317 |
| random_mnist | logp | lr | 0.728 | 0.859 | 0.642 |
| random_mnist | logp | mlp | 0.810 | 0.900 | 0.699 |
| random_mnist | logp | rf | 0.770 | 0.902 | 0.717 |
| random_mnist | logp | mtl | 0.825 | 0.908 | 0.668 |
| random_mnist | entropy | lr | 0.465 | 0.815 | 0.678 |
| random_mnist | entropy | mlp | 0.588 | 0.836 | 0.697 |
| random_mnist | entropy | rf | 0.670 | 0.884 | 0.706 |
| random_mnist | entropy | mtl | 0.618 | 0.811 | 0.517 |
| random_smooth | logp | lr | 0.660 | 0.251 | 0.223 |
| random_smooth | logp | mlp | 0.603 | 0.268 | 0.308 |
| random_smooth | logp | rf | 0.655 | 0.600 | 0.264 |
| random_smooth | logp | mtl | 0.568 | 0.383 | 0.356 |
| random_smooth | entropy | lr | 0.323 | 0.208 | 0.308 |
| random_smooth | entropy | mlp | 0.347 | 0.227 | 0.277 |
| random_smooth | entropy | rf | 0.388 | 0.404 | 0.325 |
| random_smooth | entropy | mtl | 0.340 | 0.339 | 0.330 |
| random_mnist_noisy | logp | lr | 0.667 | 0.733 | 0.446 |
| random_mnist_noisy | logp | mlp | 0.700 | 0.851 | 0.593 |
| random_mnist_noisy | logp | rf | 0.647 | 0.864 | 0.642 |
| random_mnist_noisy | logp | mtl | 0.700 | 0.835 | 0.539 |
| random_mnist_noisy | entropy | lr | 0.390 | 0.481 | 0.294 |
| random_mnist_noisy | entropy | mlp | 0.497 | 0.671 | 0.369 |
| random_mnist_noisy | entropy | rf | 0.547 | 0.804 | 0.555 |
| random_mnist_noisy | entropy | mtl | 0.475 | 0.729 | 0.423 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 0.300 / -0.248 | 0.300 / 0.626 | 0.487 / 0.347 | 0.325 / -0.561 | 0.250 / 0.062 |
| learned | mlp | 0.438 / -0.009 | 0.250 / -0.127 | 0.525 / 0.379 | 0.188 / -0.552 | 0.250 / 0.559 |
| learned | rf | 0.425 / 0.104 | 0.300 / 0.812 | 0.512 / 0.375 | 0.613 / 0.528 | 0.350 / 0.544 |
| learned | mtl | 0.400 / 0.095 | 0.263 / 0.344 | 0.512 / 0.397 | 0.188 / 0.002 | 0.263 / 0.413 |
| random_mix | lr | 0.863 / 0.938 | 0.263 / 0.762 | 0.912 / 0.909 | 0.925 / 0.807 | 0.362 / 0.709 |
| random_mix | mlp | 0.812 / 0.946 | 0.388 / 0.822 | 0.912 / 0.943 | 0.900 / 0.826 | 0.688 / 0.731 |
| random_mix | rf | 0.762 / 0.951 | 0.338 / 0.861 | 0.925 / 0.930 | 0.975 / 0.861 | 0.537 / 0.674 |
| random_mix | mtl | 0.812 / 0.931 | 0.425 / 0.882 | 0.975 / 0.891 | 0.963 / 0.812 | 0.625 / 0.888 |
| random_noise | lr | 0.738 / 0.076 | 0.237 / 0.417 | 0.975 / 0.359 | 0.537 / 0.053 | 0.263 / 0.485 |
| random_noise | mlp | 0.738 / 0.085 | 0.250 / 0.179 | 0.850 / 0.313 | 0.475 / 0.160 | 0.250 / 0.710 |
| random_noise | rf | 0.463 / 0.199 | 0.263 / 0.745 | 0.637 / 0.531 | 0.863 / 0.745 | 0.362 / 0.574 |
| random_noise | mtl | 0.550 / 0.417 | 0.237 / 0.374 | 0.775 / 0.484 | 0.225 / 0.169 | 0.250 / 0.738 |
| random_mnist | lr | 0.838 / 0.928 | 0.450 / 0.756 | 0.963 / 0.919 | 0.875 / 0.857 | 0.512 / 0.747 |
| random_mnist | mlp | 0.787 / 0.939 | 0.625 / 0.729 | 0.938 / 0.952 | 0.963 / 0.914 | 0.738 / 0.930 |
| random_mnist | rf | 0.713 / 0.954 | 0.512 / 0.786 | 0.938 / 0.937 | 0.988 / 0.887 | 0.700 / 0.874 |
| random_mnist | mtl | 0.812 / 0.900 | 0.625 / 0.866 | 0.950 / 0.924 | 0.925 / 0.886 | 0.812 / 0.916 |
| random_smooth | lr | 0.988 / 0.033 | 0.388 / 0.610 | 0.950 / 0.381 | 0.725 / 0.121 | 0.250 / -0.058 |
| random_smooth | mlp | 0.975 / 0.087 | 0.250 / -0.013 | 0.988 / 0.311 | 0.550 / 0.325 | 0.250 / 0.735 |
| random_smooth | rf | 0.812 / 0.360 | 0.325 / 0.829 | 0.713 / 0.547 | 0.950 / 0.729 | 0.475 / 0.501 |
| random_smooth | mtl | 0.975 / 0.426 | 0.263 / 0.622 | 0.988 / 0.486 | 0.362 / 0.336 | 0.250 / 0.471 |
| random_mnist_noisy | lr | 0.787 / 0.906 | 0.312 / 0.739 | 0.887 / 0.823 | 0.963 / 0.705 | 0.388 / 0.497 |
| random_mnist_noisy | mlp | 0.800 / 0.906 | 0.412 / 0.789 | 0.838 / 0.879 | 0.988 / 0.880 | 0.463 / 0.590 |
| random_mnist_noisy | rf | 0.675 / 0.931 | 0.300 / 0.753 | 0.762 / 0.857 | 1.000 / 0.898 | 0.500 / 0.629 |
| random_mnist_noisy | mtl | 0.750 / 0.894 | 0.350 / 0.779 | 0.838 / 0.826 | 1.000 / 0.783 | 0.562 / 0.628 |
