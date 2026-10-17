# Stage 3 — mini detector

Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Headline: cue-agnostic probes (noise + mnist), logp, LR.

## colour — main ρ grid (400 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.522 | -0.177 | -0.279 | -0.026 | 0.176 |
| noise | logp | mlp | 0.378 | 0.089 | -0.020 | 0.006 | 0.171 |
| noise | centred | lr | 0.532 | -0.129 | -0.189 | -0.027 | 0.176 |
| noise | centred | mlp | 0.450 | 0.102 | 0.020 | -0.015 | 0.173 |
| noise | entropy | lr | 0.273 | 0.028 | 0.087 | -0.064 | 0.177 |
| noise | entropy | mlp | 0.312 | 0.126 | 0.139 | -0.027 | 0.170 |
| mnist | logp | lr | 0.618 | 0.846 | 0.767 | 0.744 | 0.084 |
| mnist | logp | mlp | 0.665 | 0.841 | 0.778 | 0.811 | 0.069 |
| mnist | centred | lr | 0.615 | 0.810 | 0.767 | 0.691 | 0.097 |
| mnist | centred | mlp | 0.677 | 0.813 | 0.761 | 0.766 | 0.077 |
| mnist | entropy | lr | 0.430 | 0.827 | 0.809 | 0.761 | 0.080 |
| mnist | entropy | mlp | 0.470 | 0.840 | 0.807 | 0.790 | 0.074 |
| cued | logp | lr | 1.000 | 0.957 | 0.851 | 0.930 | 0.044 |
| cued | logp | mlp | 1.000 | 0.976 | 0.899 | 0.967 | 0.029 |
| cued | centred | lr | 1.000 | 0.868 | 0.757 | 0.808 | 0.076 |
| cued | centred | mlp | 1.000 | 0.928 | 0.834 | 0.915 | 0.048 |
| cued | entropy | lr | 0.993 | 0.873 | 0.552 | 0.723 | 0.081 |
| cued | entropy | mlp | 0.990 | 0.895 | 0.636 | 0.786 | 0.070 |
| agnostic ⭐ | logp | lr | 0.615 | 0.842 | 0.759 | 0.739 | 0.085 |
| agnostic | logp | mlp | 0.660 | 0.841 | 0.774 | 0.808 | 0.069 |
| agnostic | centred | lr | 0.620 | 0.811 | 0.763 | 0.693 | 0.096 |
| agnostic | centred | mlp | 0.670 | 0.815 | 0.773 | 0.778 | 0.076 |
| agnostic | entropy | lr | 0.420 | 0.820 | 0.815 | 0.765 | 0.079 |
| agnostic | entropy | mlp | 0.443 | 0.847 | 0.804 | 0.794 | 0.072 |
| all | logp | lr | 1.000 | 0.949 | 0.838 | 0.922 | 0.046 |
| all | logp | mlp | 1.000 | 0.966 | 0.871 | 0.961 | 0.030 |
| all | centred | lr | 1.000 | 0.861 | 0.764 | 0.782 | 0.081 |
| all | centred | mlp | 1.000 | 0.912 | 0.804 | 0.894 | 0.053 |
| all | entropy | lr | 0.975 | 0.921 | 0.798 | 0.869 | 0.056 |
| all | entropy | mlp | 0.980 | 0.936 | 0.839 | 0.903 | 0.049 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.738 | 0.860 |
| lr | 0.312 | 0.809 |
| mlp | 0.812 | 0.919 |
| resnet_linear | 0.700 | 0.733 |
| svm | 0.512 | 0.567 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.600 | 0.623 |
| 0.98 | 0.562 | 0.702 |
| 0.99 | 0.625 | 0.792 |
| 0.995 | 0.688 | 0.874 |
| 0.998 | 0.600 | 0.806 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.523 | 0.537 | -0.066 | -0.077 |
| noise | centred | 0.529 | 0.600 | -0.071 | -0.068 |
| noise | entropy | 0.271 | 0.263 | 0.017 | -0.048 |
| mnist | logp | 0.646 | 0.725 | 0.859 | 0.793 |
| mnist | centred | 0.646 | 0.750 | 0.821 | 0.715 |
| mnist | entropy | 0.438 | 0.463 | 0.780 | 0.655 |
| cued | logp | 1.000 | 1.000 | 0.884 | 0.812 |
| cued | centred | 1.000 | 1.000 | 0.868 | 0.779 |
| cued | entropy | 0.952 | 0.750 | 0.807 | 0.676 |
| agnostic | logp | 0.671 | 0.713 | 0.860 | 0.795 |
| agnostic | centred | 0.667 | 0.787 | 0.818 | 0.712 |
| agnostic | entropy | 0.398 | 0.512 | 0.773 | 0.655 |
| all | logp | 0.996 | 1.000 | 0.883 | 0.795 |
| all | centred | 0.998 | 1.000 | 0.872 | 0.804 |
| all | entropy | 0.946 | 0.738 | 0.866 | 0.798 |

## lsb — main ρ grid (400 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.802 | 0.309 | 0.238 | -0.024 | 0.226 |
| noise | logp | mlp | 0.748 | 0.709 | 0.675 | 0.446 | 0.152 |
| noise | centred | lr | 0.818 | 0.349 | 0.305 | -0.024 | 0.227 |
| noise | centred | mlp | 0.767 | 0.645 | 0.645 | 0.333 | 0.163 |
| noise | entropy | lr | 0.378 | 0.381 | 0.430 | 0.208 | 0.198 |
| noise | entropy | mlp | 0.390 | 0.425 | 0.497 | 0.235 | 0.194 |
| mnist | logp | lr | 0.530 | 0.894 | 0.854 | 0.804 | 0.086 |
| mnist | logp | mlp | 0.593 | 0.929 | 0.883 | 0.872 | 0.066 |
| mnist | centred | lr | 0.570 | 0.837 | 0.838 | 0.716 | 0.105 |
| mnist | centred | mlp | 0.625 | 0.921 | 0.883 | 0.867 | 0.067 |
| mnist | entropy | lr | 0.432 | 0.879 | 0.871 | 0.753 | 0.098 |
| mnist | entropy | mlp | 0.517 | 0.903 | 0.875 | 0.824 | 0.083 |
| cued | logp | lr | 1.000 | 0.930 | 0.851 | 0.896 | 0.064 |
| cued | logp | mlp | 1.000 | 0.970 | 0.924 | 0.969 | 0.034 |
| cued | centred | lr | 1.000 | 0.902 | 0.820 | 0.836 | 0.078 |
| cued | centred | mlp | 1.000 | 0.963 | 0.917 | 0.947 | 0.044 |
| cued | entropy | lr | 0.963 | 0.875 | 0.727 | 0.744 | 0.101 |
| cued | entropy | mlp | 0.953 | 0.918 | 0.820 | 0.844 | 0.074 |
| agnostic ⭐ | logp | lr | 0.820 | 0.912 | 0.851 | 0.851 | 0.077 |
| agnostic | logp | mlp | 0.835 | 0.939 | 0.892 | 0.896 | 0.060 |
| agnostic | centred | lr | 0.865 | 0.875 | 0.834 | 0.793 | 0.090 |
| agnostic | centred | mlp | 0.870 | 0.931 | 0.880 | 0.880 | 0.064 |
| agnostic | entropy | lr | 0.448 | 0.854 | 0.838 | 0.702 | 0.106 |
| agnostic | entropy | mlp | 0.517 | 0.865 | 0.824 | 0.752 | 0.094 |
| all | logp | lr | 1.000 | 0.930 | 0.857 | 0.897 | 0.064 |
| all | logp | mlp | 1.000 | 0.967 | 0.919 | 0.949 | 0.040 |
| all | centred | lr | 1.000 | 0.908 | 0.836 | 0.861 | 0.072 |
| all | centred | mlp | 0.998 | 0.961 | 0.911 | 0.941 | 0.045 |
| all | entropy | lr | 0.943 | 0.925 | 0.857 | 0.862 | 0.072 |
| all | entropy | mlp | 0.948 | 0.954 | 0.905 | 0.917 | 0.055 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.625 | 0.869 |
| lr | 0.938 | 0.795 |
| mlp | 0.838 | 0.911 |
| resnet_linear | 1.000 | -0.386 |
| svm | 0.700 | 0.582 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.825 | 0.824 |
| 0.98 | 0.838 | 0.914 |
| 0.99 | 0.812 | 0.936 |
| 0.995 | 0.825 | 0.882 |
| 0.998 | 0.800 | 0.700 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.798 | 0.787 | 0.331 | 0.031 |
| noise | centred | 0.804 | 0.800 | 0.297 | 0.015 |
| noise | entropy | 0.360 | 0.438 | 0.380 | 0.174 |
| mnist | logp | 0.531 | 0.613 | 0.902 | 0.839 |
| mnist | centred | 0.531 | 0.613 | 0.885 | 0.793 |
| mnist | entropy | 0.510 | 0.650 | 0.887 | 0.763 |
| cued | logp | 1.000 | 1.000 | 0.919 | 0.864 |
| cued | centred | 1.000 | 1.000 | 0.887 | 0.801 |
| cued | entropy | 0.919 | 0.738 | 0.849 | 0.745 |
| agnostic | logp | 0.863 | 0.875 | 0.928 | 0.886 |
| agnostic | centred | 0.875 | 0.887 | 0.914 | 0.868 |
| agnostic | entropy | 0.473 | 0.588 | 0.883 | 0.754 |
| all | logp | 1.000 | 1.000 | 0.929 | 0.888 |
| all | centred | 1.000 | 1.000 | 0.921 | 0.874 |
| all | entropy | 0.919 | 0.738 | 0.929 | 0.877 |

![reliance scatter](reliance_scatter.png)

