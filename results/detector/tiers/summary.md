# Detector — tiers: each tier alone: 0 no knowledge, 1 knows the cue type, 2 knows the cues

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/tiers.json`; the expensive heads (rf, mtl) only run on groups marked heavy. Headline (⭐): tier0, logp, LR.

## colour — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.729 | 0.865 | 0.721 | 0.762 | 0.081 |
| tier0 | logp | mlp | 0.777 | 0.891 | 0.777 | 0.839 | 0.063 |
| tier0 | logp | rf | 0.719 | 0.902 | 0.837 | 0.841 | 0.066 |
| tier0 | logp | mtl | 0.787 | 0.905 | 0.743 | 0.864 | 0.058 |
| tier0 | centred | lr | 0.697 | 0.839 | 0.719 | 0.692 | 0.095 |
| tier0 | centred | mlp | 0.814 | 0.866 | 0.742 | 0.791 | 0.072 |
| tier0 | centred | rf | 0.734 | 0.911 | 0.848 | 0.842 | 0.067 |
| tier0 | centred | mtl | 0.796 | 0.895 | 0.733 | 0.839 | 0.063 |
| tier0 | entropy | lr | 0.518 | 0.820 | 0.779 | 0.722 | 0.088 |
| tier0 | entropy | mlp | 0.574 | 0.853 | 0.733 | 0.796 | 0.073 |
| tier0 | entropy | rf | 0.658 | 0.883 | 0.821 | 0.815 | 0.071 |
| tier0 | entropy | mtl | 0.587 | 0.843 | 0.689 | 0.788 | 0.074 |
| tier1 | logp | lr | 0.999 | 0.918 | 0.751 | 0.853 | 0.062 |
| tier1 | logp | mlp | 0.999 | 0.962 | 0.862 | 0.943 | 0.038 |
| tier1 | centred | lr | 0.998 | 0.857 | 0.701 | 0.738 | 0.085 |
| tier1 | centred | mlp | 0.999 | 0.939 | 0.831 | 0.907 | 0.048 |
| tier1 | entropy | lr | 0.934 | 0.898 | 0.765 | 0.822 | 0.069 |
| tier1 | entropy | mlp | 0.943 | 0.936 | 0.801 | 0.895 | 0.049 |
| tier2 | logp | lr | 1.000 | 0.958 | 0.823 | 0.924 | 0.044 |
| tier2 | logp | mlp | 1.000 | 0.987 | 0.938 | 0.978 | 0.022 |
| tier2 | centred | lr | 1.000 | 0.902 | 0.746 | 0.808 | 0.072 |
| tier2 | centred | mlp | 1.000 | 0.961 | 0.853 | 0.935 | 0.041 |
| tier2 | entropy | lr | 0.995 | 0.948 | 0.813 | 0.888 | 0.053 |
| tier2 | entropy | mlp | 0.991 | 0.967 | 0.868 | 0.944 | 0.035 |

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
| tier1 | logp | 0.999 | 1.000 | 0.892 | 0.809 |
| tier1 | centred | 0.999 | 1.000 | 0.870 | 0.770 |
| tier1 | entropy | 0.909 | 0.822 | 0.875 | 0.767 |
| tier2 | logp | 0.997 | 0.997 | 0.903 | 0.827 |
| tier2 | centred | 1.000 | 1.000 | 0.885 | 0.799 |
| tier2 | entropy | 0.976 | 0.884 | 0.916 | 0.847 |

## lsb — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.982 | 0.949 | 0.887 | 0.913 | 0.058 |
| tier0 | logp | mlp | 0.979 | 0.974 | 0.938 | 0.950 | 0.041 |
| tier0 | logp | rf | 0.969 | 0.974 | 0.951 | 0.937 | 0.045 |
| tier0 | logp | mtl | 0.979 | 0.972 | 0.924 | 0.947 | 0.042 |
| tier0 | centred | lr | 0.988 | 0.926 | 0.868 | 0.855 | 0.075 |
| tier0 | centred | mlp | 0.982 | 0.964 | 0.925 | 0.932 | 0.049 |
| tier0 | centred | rf | 0.974 | 0.971 | 0.946 | 0.929 | 0.048 |
| tier0 | centred | mtl | 0.973 | 0.960 | 0.913 | 0.927 | 0.049 |
| tier0 | entropy | lr | 0.819 | 0.934 | 0.903 | 0.862 | 0.072 |
| tier0 | entropy | mlp | 0.835 | 0.960 | 0.915 | 0.925 | 0.051 |
| tier0 | entropy | rf | 0.880 | 0.961 | 0.938 | 0.911 | 0.056 |
| tier0 | entropy | mtl | 0.834 | 0.961 | 0.916 | 0.929 | 0.050 |
| tier1 | logp | lr | 0.909 | 0.949 | 0.892 | 0.908 | 0.059 |
| tier1 | logp | mlp | 0.930 | 0.978 | 0.937 | 0.960 | 0.036 |
| tier1 | centred | lr | 0.932 | 0.927 | 0.874 | 0.851 | 0.077 |
| tier1 | centred | mlp | 0.943 | 0.965 | 0.922 | 0.939 | 0.045 |
| tier1 | entropy | lr | 0.653 | 0.913 | 0.910 | 0.806 | 0.086 |
| tier1 | entropy | mlp | 0.708 | 0.959 | 0.922 | 0.919 | 0.051 |
| tier2 | logp | lr | 1.000 | 0.965 | 0.902 | 0.943 | 0.048 |
| tier2 | logp | mlp | 1.000 | 0.990 | 0.959 | 0.985 | 0.022 |
| tier2 | centred | lr | 1.000 | 0.949 | 0.878 | 0.913 | 0.060 |
| tier2 | centred | mlp | 1.000 | 0.982 | 0.945 | 0.969 | 0.034 |
| tier2 | entropy | lr | 0.980 | 0.956 | 0.904 | 0.913 | 0.057 |
| tier2 | entropy | mlp | 0.988 | 0.983 | 0.949 | 0.971 | 0.029 |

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
| tier1 | logp | 0.924 | 0.981 | 0.944 | 0.897 |
| tier1 | centred | 0.939 | 0.997 | 0.929 | 0.865 |
| tier1 | entropy | 0.667 | 0.744 | 0.911 | 0.801 |
| tier2 | logp | 0.997 | 1.000 | 0.945 | 0.908 |
| tier2 | centred | 0.999 | 1.000 | 0.941 | 0.896 |
| tier2 | entropy | 0.971 | 0.922 | 0.950 | 0.911 |

![reliance scatter](reliance_scatter.png)

