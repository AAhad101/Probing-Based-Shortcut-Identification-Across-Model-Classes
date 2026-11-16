# Detector — tiers: each tier alone: 0 no knowledge, 1 knows the cue type, 2 knows the cues

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/tiers.json`; the expensive heads (rf, mtl) only run on groups marked heavy. Headline (⭐): tier0, logp, LR.

## colour — main ρ grid (480 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.938 | 0.932 | 0.747 | 0.839 | 0.060 |
| tier0 | logp | mlp | 0.925 | 0.940 | 0.795 | 0.858 | 0.057 |
| tier0 | logp | rf | 0.852 | 0.925 | 0.795 | 0.764 | 0.078 |
| tier0 | logp | mtl | 0.912 | 0.940 | 0.752 | 0.872 | 0.054 |
| tier0 | centred | lr | 0.954 | 0.913 | 0.750 | 0.792 | 0.068 |
| tier0 | centred | mlp | 0.919 | 0.922 | 0.785 | 0.815 | 0.066 |
| tier0 | centred | rf | 0.873 | 0.925 | 0.791 | 0.774 | 0.076 |
| tier0 | centred | mtl | 0.925 | 0.928 | 0.726 | 0.839 | 0.060 |
| tier0 | entropy | lr | 0.681 | 0.888 | 0.708 | 0.743 | 0.079 |
| tier0 | entropy | mlp | 0.727 | 0.894 | 0.691 | 0.756 | 0.078 |
| tier0 | entropy | rf | 0.679 | 0.888 | 0.738 | 0.682 | 0.092 |
| tier0 | entropy | mtl | 0.735 | 0.891 | 0.680 | 0.770 | 0.072 |
| tier1 | logp | lr | 1.000 | 0.967 | 0.852 | 0.900 | 0.050 |
| tier1 | logp | mlp | 1.000 | 0.982 | 0.876 | 0.951 | 0.035 |
| tier1 | centred | lr | 1.000 | 0.926 | 0.763 | 0.820 | 0.064 |
| tier1 | centred | mlp | 1.000 | 0.962 | 0.824 | 0.903 | 0.046 |
| tier1 | entropy | lr | 0.994 | 0.956 | 0.706 | 0.859 | 0.060 |
| tier1 | entropy | mlp | 0.994 | 0.967 | 0.765 | 0.935 | 0.038 |
| tier2 | logp | lr | 1.000 | 0.972 | 0.883 | 0.884 | 0.055 |
| tier2 | logp | mlp | 1.000 | 0.985 | 0.877 | 0.966 | 0.029 |
| tier2 | centred | lr | 1.000 | 0.952 | 0.809 | 0.877 | 0.053 |
| tier2 | centred | mlp | 1.000 | 0.967 | 0.845 | 0.913 | 0.044 |
| tier2 | entropy | lr | 0.996 | 0.977 | 0.800 | 0.938 | 0.038 |
| tier2 | entropy | mlp | 0.998 | 0.981 | 0.816 | 0.955 | 0.032 |

### colour — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.887 | 0.926 |
| mlp | 0.938 | 0.923 |
| resnet_linear | 0.988 | 0.909 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.6 | 0.844 | 0.660 |
| 0.8 | 0.906 | 0.827 |
| 0.9 | 0.958 | 0.860 |
| 0.95 | 0.979 | 0.841 |
| 0.98 | 1.000 | 0.548 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.872 | 0.969 | 0.863 | 0.655 |
| tier0 | centred | 0.873 | 0.990 | 0.892 | 0.764 |
| tier0 | entropy | 0.655 | 0.417 | 0.881 | 0.784 |
| tier1 | logp | 1.000 | 1.000 | 0.850 | 0.627 |
| tier1 | centred | 1.000 | 1.000 | 0.915 | 0.791 |
| tier1 | entropy | 0.910 | 0.542 | 0.953 | 0.817 |
| tier2 | logp | 1.000 | 1.000 | 0.902 | 0.732 |
| tier2 | centred | 1.000 | 1.000 | 0.897 | 0.747 |
| tier2 | entropy | 0.917 | 0.542 | 0.964 | 0.964 |

## lsb — main ρ grid (480 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| tier0 ⭐ | logp | lr | 0.796 | 0.832 | 0.746 | 0.858 | 0.055 |
| tier0 | logp | mlp | 0.785 | 0.858 | 0.814 | 0.935 | 0.035 |
| tier0 | logp | rf | 0.869 | 0.844 | 0.810 | 0.930 | 0.041 |
| tier0 | logp | mtl | 0.798 | 0.851 | 0.803 | 0.935 | 0.037 |
| tier0 | centred | lr | 0.833 | 0.770 | 0.734 | 0.676 | 0.095 |
| tier0 | centred | mlp | 0.810 | 0.791 | 0.748 | 0.822 | 0.062 |
| tier0 | centred | rf | 0.848 | 0.847 | 0.814 | 0.911 | 0.046 |
| tier0 | centred | mtl | 0.815 | 0.815 | 0.776 | 0.849 | 0.055 |
| tier0 | entropy | lr | 0.667 | 0.810 | 0.772 | 0.842 | 0.069 |
| tier0 | entropy | mlp | 0.673 | 0.835 | 0.792 | 0.911 | 0.047 |
| tier0 | entropy | rf | 0.690 | 0.852 | 0.818 | 0.912 | 0.044 |
| tier0 | entropy | mtl | 0.679 | 0.820 | 0.764 | 0.895 | 0.052 |
| tier1 | logp | lr | 0.640 | 0.749 | 0.735 | 0.634 | 0.105 |
| tier1 | logp | mlp | 0.621 | 0.701 | 0.657 | 0.656 | 0.089 |
| tier1 | centred | lr | 0.669 | 0.698 | 0.746 | 0.525 | 0.118 |
| tier1 | centred | mlp | 0.656 | 0.694 | 0.719 | 0.546 | 0.105 |
| tier1 | entropy | lr | 0.367 | 0.631 | 0.632 | 0.355 | 0.155 |
| tier1 | entropy | mlp | 0.496 | 0.666 | 0.660 | 0.454 | 0.123 |
| tier2 | logp | lr | 0.775 | 0.813 | 0.773 | 0.891 | 0.055 |
| tier2 | logp | mlp | 0.787 | 0.813 | 0.783 | 0.952 | 0.036 |
| tier2 | centred | lr | 0.771 | 0.804 | 0.778 | 0.874 | 0.054 |
| tier2 | centred | mlp | 0.785 | 0.793 | 0.736 | 0.903 | 0.048 |
| tier2 | entropy | lr | 0.690 | 0.815 | 0.780 | 0.920 | 0.047 |
| tier2 | entropy | mlp | 0.692 | 0.804 | 0.775 | 0.955 | 0.033 |

### lsb — headline setting by target and by ρ

| Target | Mapping acc | Reliance Spearman |
|---|---|---|
| cnn | 0.531 | 0.723 |
| mlp | 0.969 | 0.879 |
| resnet_linear | 0.887 | 0.131 |

| ρ | Mapping acc | Reliance Spearman |
|---|---|---|
| 0.6 | 0.625 | 0.607 |
| 0.8 | 0.812 | 0.811 |
| 0.9 | 0.833 | 0.782 |
| 0.95 | 0.844 | 0.791 |
| 0.98 | 0.865 | 0.737 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| tier0 | logp | 0.806 | 0.875 | 0.822 | 0.839 |
| tier0 | centred | 0.823 | 0.865 | 0.791 | 0.734 |
| tier0 | entropy | 0.691 | 0.719 | 0.824 | 0.843 |
| tier1 | logp | 0.693 | 0.833 | 0.769 | 0.725 |
| tier1 | centred | 0.689 | 0.802 | 0.707 | 0.539 |
| tier1 | entropy | 0.451 | 0.500 | 0.699 | 0.416 |
| tier2 | logp | 0.806 | 0.917 | 0.820 | 0.842 |
| tier2 | centred | 0.795 | 0.896 | 0.805 | 0.847 |
| tier2 | entropy | 0.731 | 0.760 | 0.831 | 0.929 |

![reliance scatter](reliance_scatter.png)

