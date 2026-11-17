# Learned vs random probes — lsb, generator, k = 128

Probes learned on seeds 0–15 (1600 differentiable models), stopped at epoch 44 on seeds [16, 17, 18, 19]. Heads fitted on seeds 0–15 (1600 models, all kinds) with fixed hyperparameters, scored on seeds [20, 21, 22, 23] (400 models). Mapping chance = 0.25; within-ρ = mean reliance Spearman inside each ρ level.

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.855 | 0.838 | 0.762 |
| learned | logp | mlp | 0.850 | 0.867 | 0.823 |
| learned | logp | rf | 0.865 | 0.878 | 0.874 |
| learned | logp | mtl | 0.850 | 0.893 | 0.821 |
| learned | entropy | lr | 0.552 | 0.644 | 0.730 |
| learned | entropy | mlp | 0.595 | 0.737 | 0.820 |
| learned | entropy | rf | 0.752 | 0.868 | 0.874 |
| learned | entropy | mtl | 0.570 | 0.732 | 0.779 |
| random_mix | logp | lr | 0.985 | 0.938 | 0.869 |
| random_mix | logp | mlp | 0.985 | 0.959 | 0.910 |
| random_mix | logp | rf | 0.970 | 0.970 | 0.952 |
| random_mix | logp | mtl | 0.993 | 0.961 | 0.922 |
| random_mix | entropy | lr | 0.705 | 0.895 | 0.887 |
| random_mix | entropy | mlp | 0.777 | 0.923 | 0.902 |
| random_mix | entropy | rf | 0.838 | 0.950 | 0.936 |
| random_mix | entropy | mtl | 0.738 | 0.935 | 0.899 |
| random_noise | logp | lr | 0.743 | 0.623 | 0.533 |
| random_noise | logp | mlp | 0.797 | 0.793 | 0.766 |
| random_noise | logp | rf | 0.790 | 0.798 | 0.801 |
| random_noise | logp | mtl | 0.755 | 0.754 | 0.693 |
| random_noise | entropy | lr | 0.422 | 0.507 | 0.579 |
| random_noise | entropy | mlp | 0.460 | 0.625 | 0.698 |
| random_noise | entropy | rf | 0.652 | 0.806 | 0.823 |
| random_noise | entropy | mtl | 0.460 | 0.595 | 0.670 |
| random_mnist | logp | lr | 0.595 | 0.946 | 0.885 |
| random_mnist | logp | mlp | 0.650 | 0.972 | 0.939 |
| random_mnist | logp | rf | 0.640 | 0.967 | 0.959 |
| random_mnist | logp | mtl | 0.627 | 0.963 | 0.924 |
| random_mnist | entropy | lr | 0.535 | 0.906 | 0.907 |
| random_mnist | entropy | mlp | 0.578 | 0.947 | 0.928 |
| random_mnist | entropy | rf | 0.598 | 0.957 | 0.944 |
| random_mnist | entropy | mtl | 0.593 | 0.954 | 0.901 |
| random_smooth | logp | lr | 0.782 | 0.653 | 0.560 |
| random_smooth | logp | mlp | 0.807 | 0.755 | 0.713 |
| random_smooth | logp | rf | 0.833 | 0.796 | 0.794 |
| random_smooth | logp | mtl | 0.780 | 0.794 | 0.716 |
| random_smooth | entropy | lr | 0.420 | 0.544 | 0.647 |
| random_smooth | entropy | mlp | 0.422 | 0.628 | 0.717 |
| random_smooth | entropy | rf | 0.672 | 0.802 | 0.817 |
| random_smooth | entropy | mtl | 0.415 | 0.608 | 0.696 |
| random_mnist_noisy | logp | lr | 0.998 | 0.937 | 0.867 |
| random_mnist_noisy | logp | mlp | 0.998 | 0.963 | 0.910 |
| random_mnist_noisy | logp | rf | 0.973 | 0.966 | 0.945 |
| random_mnist_noisy | logp | mtl | 0.998 | 0.970 | 0.913 |
| random_mnist_noisy | entropy | lr | 0.845 | 0.893 | 0.880 |
| random_mnist_noisy | entropy | mlp | 0.915 | 0.923 | 0.887 |
| random_mnist_noisy | entropy | rf | 0.932 | 0.942 | 0.923 |
| random_mnist_noisy | entropy | mtl | 0.897 | 0.939 | 0.893 |

## By target kind (logp; mapping acc / reliance Spearman)

| Probes | Head | cnn | lr | mlp | resnet_linear | svm |
|---|---|---|---|---|---|---|
| learned | lr | 1.000 / 0.276 | 1.000 / 0.792 | 1.000 / 0.821 | 1.000 / 0.164 | 0.275 / -0.018 |
| learned | mlp | 1.000 / 0.409 | 1.000 / 0.923 | 1.000 / 0.869 | 1.000 / 0.420 | 0.250 / -0.393 |
| learned | rf | 0.988 / 0.469 | 1.000 / 0.945 | 1.000 / 0.854 | 1.000 / 0.719 | 0.338 / 0.584 |
| learned | mtl | 1.000 / 0.485 | 1.000 / 0.936 | 1.000 / 0.876 | 1.000 / 0.556 | 0.250 / 0.486 |
| random_mix | lr | 0.963 / 0.908 | 1.000 / 0.813 | 1.000 / 0.947 | 1.000 / 0.321 | 0.963 / 0.554 |
| random_mix | mlp | 0.925 / 0.923 | 1.000 / 0.890 | 1.000 / 0.963 | 1.000 / 0.719 | 1.000 / 0.637 |
| random_mix | rf | 0.887 / 0.917 | 1.000 / 0.864 | 1.000 / 0.947 | 1.000 / 0.689 | 0.963 / 0.923 |
| random_mix | mtl | 0.975 / 0.906 | 1.000 / 0.896 | 1.000 / 0.952 | 1.000 / 0.389 | 0.988 / 0.943 |
| random_noise | lr | 0.950 / 0.153 | 1.000 / 0.743 | 1.000 / 0.461 | 0.512 / -0.087 | 0.250 / 0.424 |
| random_noise | mlp | 0.863 / 0.158 | 1.000 / 0.862 | 1.000 / 0.454 | 0.875 / -0.210 | 0.250 / 0.399 |
| random_noise | rf | 0.713 / 0.305 | 1.000 / 0.867 | 1.000 / 0.399 | 0.938 / 0.732 | 0.300 / 0.567 |
| random_noise | mtl | 0.887 / 0.093 | 1.000 / 0.684 | 1.000 / 0.432 | 0.625 / 0.449 | 0.263 / 0.364 |
| random_mnist | lr | 0.537 / 0.917 | 0.400 / 0.774 | 0.325 / 0.940 | 1.000 / 0.059 | 0.713 / 0.898 |
| random_mnist | mlp | 0.575 / 0.941 | 0.425 / 0.912 | 0.350 / 0.956 | 1.000 / 0.586 | 0.900 / 0.967 |
| random_mnist | rf | 0.562 / 0.907 | 0.537 / 0.930 | 0.362 / 0.937 | 1.000 / 0.495 | 0.738 / 0.921 |
| random_mnist | mtl | 0.550 / 0.916 | 0.412 / 0.821 | 0.362 / 0.915 | 0.950 / 0.337 | 0.863 / 0.974 |
| random_smooth | lr | 0.975 / 0.308 | 1.000 / 0.636 | 1.000 / 0.280 | 0.688 / -0.087 | 0.250 / 0.533 |
| random_smooth | mlp | 0.963 / 0.458 | 1.000 / 0.751 | 1.000 / 0.344 | 0.825 / 0.357 | 0.250 / 0.420 |
| random_smooth | rf | 0.963 / 0.385 | 0.988 / 0.879 | 1.000 / 0.303 | 0.875 / 0.744 | 0.338 / 0.568 |
| random_smooth | mtl | 0.988 / 0.406 | 1.000 / 0.784 | 0.988 / 0.498 | 0.675 / – | 0.250 / 0.351 |
| random_mnist_noisy | lr | 1.000 / 0.915 | 1.000 / 0.815 | 1.000 / 0.951 | 1.000 / 0.275 | 0.988 / 0.575 |
| random_mnist_noisy | mlp | 0.988 / 0.952 | 1.000 / 0.916 | 1.000 / 0.970 | 1.000 / 0.716 | 1.000 / 0.715 |
| random_mnist_noisy | rf | 0.863 / 0.926 | 1.000 / 0.912 | 1.000 / 0.950 | 1.000 / 0.616 | 1.000 / 0.895 |
| random_mnist_noisy | mtl | 0.988 / 0.917 | 1.000 / 0.922 | 1.000 / 0.958 | 1.000 / 0.600 | 1.000 / 0.968 |
