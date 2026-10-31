# Detector — cumulative: cumulative tiers: 0, 0+1, 0+1+2

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/cumulative.json`; the expensive heads (rf, mtl) only run on groups marked heavy. Headline (⭐): tier0, logp, LR.

## colour — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.729 | 0.865 | 0.721 | 0.762 | 0.081 |
| tier0 | logp | mlp | 0.777 | 0.891 | 0.777 | 0.839 | 0.063 |
| tier0 | centred | lr | 0.697 | 0.839 | 0.719 | 0.692 | 0.095 |
| tier0 | centred | mlp | 0.814 | 0.866 | 0.742 | 0.791 | 0.072 |
| tier0 | entropy | lr | 0.518 | 0.820 | 0.779 | 0.722 | 0.088 |
| tier0 | entropy | mlp | 0.574 | 0.853 | 0.733 | 0.796 | 0.073 |
| tier0-1 | logp | lr | 0.999 | 0.924 | 0.764 | 0.872 | 0.057 |
| tier0-1 | logp | mlp | 0.999 | 0.958 | 0.868 | 0.936 | 0.040 |
| tier0-1 | centred | lr | 0.998 | 0.868 | 0.717 | 0.765 | 0.079 |
| tier0-1 | centred | mlp | 1.000 | 0.916 | 0.787 | 0.868 | 0.057 |
| tier0-1 | entropy | lr | 0.927 | 0.912 | 0.777 | 0.848 | 0.063 |
| tier0-1 | entropy | mlp | 0.937 | 0.934 | 0.804 | 0.893 | 0.051 |
| tier0-2 | logp | lr | 1.000 | 0.956 | 0.820 | 0.931 | 0.041 |
| tier0-2 | logp | mlp | 1.000 | 0.933 | 0.790 | 0.891 | 0.042 |
| tier0-2 | centred | lr | 1.000 | 0.903 | 0.744 | 0.832 | 0.066 |
| tier0-2 | centred | mlp | 1.000 | 0.940 | 0.789 | 0.897 | 0.050 |
| tier0-2 | entropy | lr | 0.994 | 0.955 | 0.830 | 0.906 | 0.048 |
| tier0-2 | entropy | mlp | 0.995 | 0.968 | 0.874 | 0.942 | 0.037 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.775 | 0.923 |
| lr | 0.428 | 0.736 |
| mlp | 0.863 | 0.908 |
| resnet_linear | 0.944 | 0.888 |
| svm | 0.637 | 0.797 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.672 | 0.530 |
| 0.98 | 0.722 | 0.667 |
| 0.99 | 0.725 | 0.756 |
| 0.995 | 0.787 | 0.845 |
| 0.998 | 0.741 | 0.807 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.749 | 0.887 | 0.860 | 0.757 |
| tier0 | centred | 0.728 | 0.903 | 0.855 | 0.739 |
| tier0 | entropy | 0.533 | 0.644 | 0.803 | 0.662 |
| tier0-1 | logp | 1.000 | 1.000 | 0.890 | 0.815 |
| tier0-1 | centred | 0.999 | 1.000 | 0.875 | 0.778 |
| tier0-1 | entropy | 0.912 | 0.841 | 0.897 | 0.800 |
| tier0-2 | logp | 0.999 | 1.000 | 0.902 | 0.840 |
| tier0-2 | centred | 1.000 | 1.000 | 0.892 | 0.817 |
| tier0-2 | entropy | 0.982 | 0.912 | 0.931 | 0.874 |

## lsb — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.982 | 0.949 | 0.887 | 0.913 | 0.058 |
| tier0 | logp | mlp | 0.979 | 0.974 | 0.938 | 0.950 | 0.041 |
| tier0 | centred | lr | 0.988 | 0.926 | 0.868 | 0.855 | 0.075 |
| tier0 | centred | mlp | 0.982 | 0.964 | 0.925 | 0.932 | 0.049 |
| tier0 | entropy | lr | 0.819 | 0.934 | 0.903 | 0.862 | 0.072 |
| tier0 | entropy | mlp | 0.835 | 0.960 | 0.915 | 0.925 | 0.051 |
| tier0-1 | logp | lr | 0.988 | 0.958 | 0.894 | 0.929 | 0.052 |
| tier0-1 | logp | mlp | 0.985 | 0.981 | 0.944 | 0.961 | 0.036 |
| tier0-1 | centred | lr | 0.993 | 0.935 | 0.877 | 0.874 | 0.071 |
| tier0-1 | centred | mlp | 0.989 | 0.967 | 0.932 | 0.942 | 0.044 |
| tier0-1 | entropy | lr | 0.851 | 0.942 | 0.919 | 0.874 | 0.069 |
| tier0-1 | entropy | mlp | 0.866 | 0.964 | 0.926 | 0.931 | 0.048 |
| tier0-2 | logp | lr | 0.999 | 0.967 | 0.903 | 0.948 | 0.044 |
| tier0-2 | logp | mlp | 0.998 | 0.990 | 0.960 | 0.984 | 0.023 |
| tier0-2 | centred | lr | 1.000 | 0.952 | 0.885 | 0.919 | 0.056 |
| tier0-2 | centred | mlp | 0.999 | 0.981 | 0.941 | 0.965 | 0.035 |
| tier0-2 | entropy | lr | 0.992 | 0.967 | 0.922 | 0.934 | 0.048 |
| tier0-2 | entropy | mlp | 0.992 | 0.983 | 0.953 | 0.968 | 0.031 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.925 | 0.881 |
| lr | 1.000 | 0.853 |
| mlp | 0.997 | 0.938 |
| resnet_linear | 1.000 | 0.109 |
| svm | 0.988 | 0.876 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.95 | 0.975 | 0.868 |
| 0.98 | 0.975 | 0.937 |
| 0.99 | 0.984 | 0.948 |
| 0.995 | 0.994 | 0.904 |
| 0.998 | 0.981 | 0.777 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.969 | 0.978 | 0.947 | 0.908 |
| tier0 | centred | 0.984 | 0.991 | 0.934 | 0.873 |
| tier0 | entropy | 0.813 | 0.756 | 0.936 | 0.863 |
| tier0-1 | logp | 0.977 | 0.991 | 0.951 | 0.919 |
| tier0-1 | centred | 0.989 | 0.994 | 0.941 | 0.891 |
| tier0-1 | entropy | 0.846 | 0.822 | 0.943 | 0.879 |
| tier0-2 | logp | 0.997 | 1.000 | 0.953 | 0.924 |
| tier0-2 | centred | 0.998 | 1.000 | 0.945 | 0.900 |
| tier0-2 | entropy | 0.980 | 0.928 | 0.961 | 0.926 |

![reliance scatter](reliance_scatter.png)

