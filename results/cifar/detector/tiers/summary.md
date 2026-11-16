# Detector — tiers: each tier alone: 0 no knowledge, 1 knows the cue type, 2 knows the cues

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/tiers.json`; the expensive heads (rf, mtl) only run on groups marked heavy. Headline (⭐): tier0, logp, LR.

## colour — main ρ grid (800 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.916 | 0.859 | 0.721 | 0.676 | 0.088 |
| tier0 | logp | mlp | 0.924 | 0.909 | 0.723 | 0.787 | 0.068 |
| tier0 | logp | rf | 0.879 | 0.906 | 0.792 | 0.695 | 0.089 |
| tier0 | logp | mtl | 0.911 | 0.906 | 0.690 | 0.785 | 0.070 |
| tier0 | centred | lr | 0.934 | 0.827 | 0.716 | 0.607 | 0.094 |
| tier0 | centred | mlp | 0.941 | 0.853 | 0.666 | 0.651 | 0.084 |
| tier0 | centred | rf | 0.892 | 0.912 | 0.800 | 0.693 | 0.089 |
| tier0 | centred | mtl | 0.940 | 0.878 | 0.618 | 0.723 | 0.078 |
| tier0 | entropy | lr | 0.669 | 0.807 | 0.698 | 0.585 | 0.100 |
| tier0 | entropy | mlp | 0.739 | 0.859 | 0.654 | 0.697 | 0.083 |
| tier0 | entropy | rf | 0.672 | 0.872 | 0.726 | 0.643 | 0.097 |
| tier0 | entropy | mtl | 0.759 | 0.851 | 0.538 | 0.692 | 0.082 |
| tier1 | logp | lr | 1.000 | 0.960 | 0.847 | 0.838 | 0.063 |
| tier1 | logp | mlp | 1.000 | 0.982 | 0.882 | 0.956 | 0.031 |
| tier1 | centred | lr | 1.000 | 0.895 | 0.737 | 0.742 | 0.077 |
| tier1 | centred | mlp | 1.000 | 0.949 | 0.776 | 0.880 | 0.049 |
| tier1 | entropy | lr | 0.978 | 0.958 | 0.690 | 0.867 | 0.056 |
| tier1 | entropy | mlp | 0.980 | 0.970 | 0.780 | 0.938 | 0.035 |
| tier2 | logp | lr | 1.000 | 0.970 | 0.876 | 0.855 | 0.059 |
| tier2 | logp | mlp | 1.000 | 0.988 | 0.890 | 0.977 | 0.023 |
| tier2 | centred | lr | 1.000 | 0.937 | 0.749 | 0.834 | 0.063 |
| tier2 | centred | mlp | 1.000 | 0.970 | 0.793 | 0.934 | 0.038 |
| tier2 | entropy | lr | 0.998 | 0.979 | 0.828 | 0.948 | 0.034 |
| tier2 | entropy | mlp | 0.998 | 0.987 | 0.881 | 0.974 | 0.023 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.844 | 0.920 |
| lr | 0.900 | 0.838 |
| mlp | 0.912 | 0.913 |
| resnet_linear | 0.950 | 0.915 |
| svm | 0.975 | 0.797 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.6 | 0.838 | 0.607 |
| 0.8 | 0.900 | 0.829 |
| 0.9 | 0.950 | 0.812 |
| 0.95 | 0.944 | 0.787 |
| 0.98 | 0.950 | 0.570 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.892 | 0.988 | 0.756 | 0.434 |
| tier0 | centred | 0.892 | 0.994 | 0.790 | 0.465 |
| tier0 | entropy | 0.659 | 0.550 | 0.837 | 0.631 |
| tier1 | logp | 1.000 | 1.000 | 0.726 | 0.249 |
| tier1 | centred | 1.000 | 1.000 | 0.809 | 0.532 |
| tier1 | entropy | 0.904 | 0.562 | 0.957 | 0.828 |
| tier2 | logp | 0.999 | 1.000 | 0.736 | 0.197 |
| tier2 | centred | 0.999 | 1.000 | 0.823 | 0.557 |
| tier2 | entropy | 0.928 | 0.600 | 0.966 | 0.934 |

## lsb — main ρ grid (800 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.830 | 0.883 | 0.842 | 0.796 | 0.097 |
| tier0 | logp | mlp | 0.871 | 0.876 | 0.863 | 0.956 | 0.034 |
| tier0 | logp | rf | 0.874 | 0.891 | 0.890 | 0.967 | 0.032 |
| tier0 | logp | mtl | 0.841 | 0.891 | 0.880 | 0.965 | 0.034 |
| tier0 | centred | lr | 0.831 | 0.855 | 0.855 | 0.758 | 0.110 |
| tier0 | centred | mlp | 0.863 | 0.872 | 0.865 | 0.927 | 0.047 |
| tier0 | centred | rf | 0.892 | 0.889 | 0.885 | 0.957 | 0.039 |
| tier0 | centred | mtl | 0.849 | 0.874 | 0.863 | 0.930 | 0.050 |
| tier0 | entropy | lr | 0.666 | 0.844 | 0.826 | 0.932 | 0.050 |
| tier0 | entropy | mlp | 0.706 | 0.853 | 0.842 | 0.961 | 0.036 |
| tier0 | entropy | rf | 0.749 | 0.899 | 0.897 | 0.957 | 0.035 |
| tier0 | entropy | mtl | 0.726 | 0.831 | 0.813 | 0.943 | 0.042 |
| tier1 | logp | lr | 0.696 | 0.842 | 0.832 | 0.758 | 0.114 |
| tier1 | logp | mlp | 0.733 | 0.825 | 0.810 | 0.870 | 0.067 |
| tier1 | centred | lr | 0.709 | 0.797 | 0.836 | 0.689 | 0.123 |
| tier1 | centred | mlp | 0.764 | 0.807 | 0.827 | 0.767 | 0.089 |
| tier1 | entropy | lr | 0.440 | 0.807 | 0.834 | 0.639 | 0.145 |
| tier1 | entropy | mlp | 0.549 | 0.763 | 0.775 | 0.729 | 0.100 |
| tier2 | logp | lr | 0.848 | 0.895 | 0.872 | 0.900 | 0.068 |
| tier2 | logp | mlp | 0.829 | 0.866 | 0.858 | 0.977 | 0.026 |
| tier2 | centred | lr | 0.840 | 0.901 | 0.890 | 0.890 | 0.072 |
| tier2 | centred | mlp | 0.836 | 0.866 | 0.857 | 0.967 | 0.032 |
| tier2 | entropy | lr | 0.679 | 0.869 | 0.859 | 0.958 | 0.040 |
| tier2 | entropy | mlp | 0.745 | 0.847 | 0.836 | 0.974 | 0.030 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.438 | 0.705 |
| lr | 1.000 | 0.712 |
| mlp | 0.956 | 0.885 |
| resnet_linear | 0.869 | 0.169 |
| svm | 0.887 | 0.407 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.6 | 0.731 | 0.791 |
| 0.8 | 0.831 | 0.885 |
| 0.9 | 0.863 | 0.877 |
| 0.95 | 0.844 | 0.859 |
| 0.98 | 0.881 | 0.797 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.839 | 0.894 | 0.886 | 0.786 |
| tier0 | centred | 0.835 | 0.894 | 0.862 | 0.753 |
| tier0 | entropy | 0.686 | 0.731 | 0.848 | 0.930 |
| tier1 | logp | 0.719 | 0.800 | 0.854 | 0.744 |
| tier1 | centred | 0.728 | 0.831 | 0.795 | 0.668 |
| tier1 | entropy | 0.475 | 0.550 | 0.807 | 0.650 |
| tier2 | logp | 0.839 | 0.894 | 0.894 | 0.790 |
| tier2 | centred | 0.854 | 0.912 | 0.896 | 0.791 |
| tier2 | entropy | 0.680 | 0.681 | 0.870 | 0.956 |

![reliance scatter](reliance_scatter.png)

