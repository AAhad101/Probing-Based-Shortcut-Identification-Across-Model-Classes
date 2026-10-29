# Detector — types: each probe type alone

Development seeds only (locked test seeds 16–19 excluded). Leave-one-seed-out CV (test folds only contain unseen architectures). Mapping chance = 0.25. Reliance = acc A − acc B. *Within-ρ* = mean Spearman inside each ρ level (does the detector rank models beyond just recovering ρ?). Groups: `configs/probe_groups/types.json`; the expensive heads (rf, mtl) only run on groups marked heavy.

## colour — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.603 | 0.175 | 0.183 | -0.072 | 0.177 |
| noise | logp | mlp | 0.434 | 0.118 | 0.132 | -0.021 | 0.178 |
| noise | centred | lr | 0.644 | 0.214 | 0.194 | 0.023 | 0.172 |
| noise | centred | mlp | 0.484 | 0.161 | 0.156 | -0.022 | 0.177 |
| noise | entropy | lr | 0.295 | 0.150 | 0.165 | -0.005 | 0.174 |
| noise | entropy | mlp | 0.334 | 0.326 | 0.243 | 0.067 | 0.165 |
| mnist | logp | lr | 0.671 | 0.856 | 0.695 | 0.752 | 0.083 |
| mnist | logp | mlp | 0.772 | 0.927 | 0.785 | 0.893 | 0.052 |
| mnist | centred | lr | 0.645 | 0.823 | 0.703 | 0.655 | 0.099 |
| mnist | centred | mlp | 0.794 | 0.908 | 0.808 | 0.858 | 0.061 |
| mnist | entropy | lr | 0.484 | 0.820 | 0.766 | 0.714 | 0.090 |
| mnist | entropy | mlp | 0.597 | 0.868 | 0.741 | 0.814 | 0.069 |
| smooth | logp | lr | 0.699 | 0.262 | 0.168 | -0.043 | 0.172 |
| smooth | logp | mlp | 0.560 | 0.208 | 0.245 | 0.025 | 0.174 |
| smooth | centred | lr | 0.739 | 0.269 | 0.211 | 0.068 | 0.166 |
| smooth | centred | mlp | 0.626 | 0.205 | 0.190 | -0.002 | 0.176 |
| smooth | entropy | lr | 0.284 | 0.179 | 0.206 | 0.009 | 0.174 |
| smooth | entropy | mlp | 0.346 | 0.352 | 0.292 | 0.140 | 0.156 |
| mnist_noisy | logp | lr | 0.631 | 0.736 | 0.530 | 0.484 | 0.120 |
| mnist_noisy | logp | mlp | 0.671 | 0.800 | 0.615 | 0.666 | 0.092 |
| mnist_noisy | centred | lr | 0.628 | 0.685 | 0.465 | 0.388 | 0.131 |
| mnist_noisy | centred | mlp | 0.695 | 0.807 | 0.627 | 0.662 | 0.095 |
| mnist_noisy | entropy | lr | 0.401 | 0.577 | 0.534 | 0.414 | 0.129 |
| mnist_noisy | entropy | mlp | 0.474 | 0.746 | 0.637 | 0.624 | 0.099 |
| rand_tint | logp | lr | 0.999 | 0.918 | 0.751 | 0.853 | 0.062 |
| rand_tint | logp | mlp | 0.999 | 0.962 | 0.862 | 0.943 | 0.038 |
| rand_tint | centred | lr | 0.998 | 0.857 | 0.701 | 0.738 | 0.085 |
| rand_tint | centred | mlp | 0.999 | 0.939 | 0.831 | 0.907 | 0.048 |
| rand_tint | entropy | lr | 0.934 | 0.898 | 0.765 | 0.822 | 0.069 |
| rand_tint | entropy | mlp | 0.943 | 0.936 | 0.801 | 0.895 | 0.049 |
| cued | logp | lr | 1.000 | 0.953 | 0.815 | 0.908 | 0.050 |
| cued | logp | mlp | 1.000 | 0.985 | 0.929 | 0.976 | 0.025 |
| cued | logp | rf | 1.000 | 0.987 | 0.946 | 0.970 | 0.029 |
| cued | logp | mtl | 1.000 | 0.988 | 0.930 | 0.980 | 0.022 |
| cued | centred | lr | 1.000 | 0.900 | 0.729 | 0.786 | 0.078 |
| cued | centred | mlp | 1.000 | 0.966 | 0.871 | 0.943 | 0.038 |
| cued | centred | rf | 1.000 | 0.971 | 0.924 | 0.929 | 0.044 |
| cued | centred | mtl | 1.000 | 0.959 | 0.837 | 0.932 | 0.041 |
| cued | entropy | lr | 0.984 | 0.895 | 0.573 | 0.688 | 0.086 |
| cued | entropy | mlp | 0.984 | 0.943 | 0.743 | 0.888 | 0.049 |
| cued | entropy | rf | 0.999 | 0.958 | 0.810 | 0.837 | 0.062 |
| cued | entropy | mtl | 0.984 | 0.940 | 0.724 | 0.877 | 0.051 |
| cue_only | logp | lr | 1.000 | 0.867 | 0.716 | 0.742 | 0.086 |
| cue_only | logp | mlp | 1.000 | 0.908 | 0.774 | 0.839 | 0.063 |
| cue_only | centred | lr | 1.000 | 0.827 | 0.701 | 0.667 | 0.099 |
| cue_only | centred | mlp | 1.000 | 0.909 | 0.776 | 0.854 | 0.062 |
| cue_only | entropy | lr | 0.867 | 0.630 | 0.464 | 0.428 | 0.127 |
| cue_only | entropy | mlp | 0.938 | 0.750 | 0.544 | 0.617 | 0.102 |
| cue_partial | logp | lr | 0.968 | 0.876 | 0.735 | 0.780 | 0.077 |
| cue_partial | logp | mlp | 0.961 | 0.929 | 0.803 | 0.890 | 0.053 |
| cue_partial | centred | lr | 0.971 | 0.839 | 0.715 | 0.686 | 0.096 |
| cue_partial | centred | mlp | 0.971 | 0.917 | 0.772 | 0.874 | 0.058 |
| cue_partial | entropy | lr | 0.739 | 0.849 | 0.809 | 0.752 | 0.085 |
| cue_partial | entropy | mlp | 0.770 | 0.903 | 0.770 | 0.854 | 0.061 |

### colour — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.554 | 0.562 | 0.285 | 0.084 |
| noise | centred | 0.587 | 0.616 | 0.275 | 0.063 |
| noise | entropy | 0.307 | 0.366 | 0.219 | 0.046 |
| mnist | logp | 0.701 | 0.847 | 0.859 | 0.750 |
| mnist | centred | 0.685 | 0.831 | 0.854 | 0.725 |
| mnist | entropy | 0.489 | 0.516 | 0.802 | 0.644 |
| smooth | logp | 0.701 | 0.781 | 0.345 | 0.149 |
| smooth | centred | 0.741 | 0.828 | 0.338 | 0.150 |
| smooth | entropy | 0.324 | 0.403 | 0.277 | 0.091 |
| mnist_noisy | logp | 0.671 | 0.784 | 0.725 | 0.488 |
| mnist_noisy | centred | 0.660 | 0.775 | 0.680 | 0.425 |
| mnist_noisy | entropy | 0.406 | 0.419 | 0.567 | 0.379 |
| rand_tint | logp | 0.999 | 1.000 | 0.892 | 0.809 |
| rand_tint | centred | 0.999 | 1.000 | 0.870 | 0.770 |
| rand_tint | entropy | 0.909 | 0.822 | 0.875 | 0.767 |
| cued | logp | 1.000 | 1.000 | 0.657 | 0.076 |
| cued | centred | 1.000 | 1.000 | 0.869 | 0.752 |
| cued | entropy | 0.948 | 0.812 | 0.829 | 0.667 |
| cue_only | logp | 0.999 | 1.000 | 0.826 | 0.679 |
| cue_only | centred | 0.999 | 1.000 | 0.836 | 0.693 |
| cue_only | entropy | 0.836 | 0.728 | 0.666 | 0.455 |
| cue_partial | logp | 0.968 | 0.997 | 0.871 | 0.768 |
| cue_partial | centred | 0.968 | 1.000 | 0.860 | 0.731 |
| cue_partial | entropy | 0.733 | 0.744 | 0.826 | 0.693 |

## lsb — main ρ grid (1600 models)

| Probes | Variant | Head | Mapping acc | Reliance Spearman | within-ρ | R² | MAE |
|---|---|---|---|---|---|---|---|
| noise | logp | lr | 0.803 | 0.561 | 0.499 | 0.240 | 0.186 |
| noise | logp | mlp | 0.796 | 0.687 | 0.675 | 0.418 | 0.153 |
| noise | centred | lr | 0.822 | 0.568 | 0.498 | 0.245 | 0.187 |
| noise | centred | mlp | 0.806 | 0.644 | 0.603 | 0.368 | 0.163 |
| noise | entropy | lr | 0.393 | 0.494 | 0.542 | 0.274 | 0.185 |
| noise | entropy | mlp | 0.417 | 0.557 | 0.622 | 0.348 | 0.169 |
| mnist | logp | lr | 0.566 | 0.937 | 0.883 | 0.886 | 0.067 |
| mnist | logp | mlp | 0.627 | 0.970 | 0.925 | 0.945 | 0.043 |
| mnist | centred | lr | 0.569 | 0.919 | 0.861 | 0.840 | 0.080 |
| mnist | centred | mlp | 0.648 | 0.958 | 0.907 | 0.923 | 0.052 |
| mnist | entropy | lr | 0.514 | 0.904 | 0.902 | 0.791 | 0.090 |
| mnist | entropy | mlp | 0.563 | 0.956 | 0.913 | 0.912 | 0.054 |
| smooth | logp | lr | 0.822 | 0.652 | 0.588 | 0.396 | 0.161 |
| smooth | logp | mlp | 0.805 | 0.740 | 0.719 | 0.540 | 0.135 |
| smooth | centred | lr | 0.828 | 0.634 | 0.557 | 0.366 | 0.164 |
| smooth | centred | mlp | 0.814 | 0.709 | 0.667 | 0.481 | 0.144 |
| smooth | entropy | lr | 0.396 | 0.520 | 0.586 | 0.276 | 0.186 |
| smooth | entropy | mlp | 0.432 | 0.597 | 0.662 | 0.360 | 0.173 |
| mnist_noisy | logp | lr | 0.981 | 0.934 | 0.875 | 0.882 | 0.068 |
| mnist_noisy | logp | mlp | 0.974 | 0.968 | 0.927 | 0.940 | 0.043 |
| mnist_noisy | centred | lr | 0.986 | 0.911 | 0.868 | 0.815 | 0.086 |
| mnist_noisy | centred | mlp | 0.986 | 0.956 | 0.906 | 0.919 | 0.051 |
| mnist_noisy | entropy | lr | 0.776 | 0.900 | 0.881 | 0.798 | 0.088 |
| mnist_noisy | entropy | mlp | 0.854 | 0.950 | 0.904 | 0.902 | 0.058 |
| rand_lsb | logp | lr | 0.909 | 0.949 | 0.892 | 0.908 | 0.059 |
| rand_lsb | logp | mlp | 0.930 | 0.978 | 0.937 | 0.960 | 0.036 |
| rand_lsb | centred | lr | 0.932 | 0.927 | 0.874 | 0.851 | 0.077 |
| rand_lsb | centred | mlp | 0.943 | 0.965 | 0.922 | 0.939 | 0.045 |
| rand_lsb | entropy | lr | 0.653 | 0.913 | 0.910 | 0.806 | 0.086 |
| rand_lsb | entropy | mlp | 0.708 | 0.959 | 0.922 | 0.919 | 0.051 |
| cued | logp | lr | 1.000 | 0.962 | 0.889 | 0.934 | 0.052 |
| cued | logp | mlp | 1.000 | 0.993 | 0.964 | 0.989 | 0.018 |
| cued | logp | rf | 1.000 | 0.993 | 0.968 | 0.985 | 0.024 |
| cued | logp | mtl | 1.000 | 0.990 | 0.959 | 0.989 | 0.019 |
| cued | centred | lr | 1.000 | 0.946 | 0.876 | 0.895 | 0.065 |
| cued | centred | mlp | 1.000 | 0.985 | 0.943 | 0.975 | 0.029 |
| cued | centred | rf | 1.000 | 0.984 | 0.954 | 0.957 | 0.039 |
| cued | centred | mtl | 1.000 | 0.981 | 0.940 | 0.970 | 0.032 |
| cued | entropy | lr | 0.963 | 0.913 | 0.791 | 0.800 | 0.089 |
| cued | entropy | mlp | 0.969 | 0.969 | 0.911 | 0.943 | 0.042 |
| cued | entropy | rf | 0.989 | 0.978 | 0.934 | 0.935 | 0.048 |
| cued | entropy | mtl | 0.966 | 0.965 | 0.906 | 0.938 | 0.045 |
| cue_only | logp | lr | 0.932 | 0.779 | 0.750 | 0.610 | 0.120 |
| cue_only | logp | mlp | 0.834 | 0.768 | 0.760 | 0.575 | 0.125 |
| cue_only | centred | lr | 0.937 | 0.771 | 0.776 | 0.601 | 0.123 |
| cue_only | centred | mlp | 0.873 | 0.759 | 0.756 | 0.570 | 0.130 |
| cue_only | entropy | lr | 0.496 | 0.548 | 0.629 | 0.259 | 0.191 |
| cue_only | entropy | mlp | 0.547 | 0.636 | 0.727 | 0.372 | 0.163 |
| cue_partial | logp | lr | 0.993 | 0.951 | 0.895 | 0.909 | 0.060 |
| cue_partial | logp | mlp | 0.998 | 0.981 | 0.939 | 0.965 | 0.034 |
| cue_partial | centred | lr | 0.996 | 0.933 | 0.878 | 0.873 | 0.072 |
| cue_partial | centred | mlp | 0.999 | 0.975 | 0.928 | 0.955 | 0.038 |
| cue_partial | entropy | lr | 0.858 | 0.900 | 0.893 | 0.801 | 0.090 |
| cue_partial | entropy | mlp | 0.899 | 0.966 | 0.925 | 0.935 | 0.046 |

### lsb — ρ = 1.0 included (LR head, extra analysis)

| Probes | Variant | Mapping acc | Mapping acc at ρ=1 | Reliance Spearman | R² |
|---|---|---|---|---|---|
| noise | logp | 0.799 | 0.822 | 0.526 | 0.183 |
| noise | centred | 0.815 | 0.822 | 0.507 | 0.141 |
| noise | entropy | 0.411 | 0.516 | 0.481 | 0.275 |
| mnist | logp | 0.576 | 0.725 | 0.932 | 0.876 |
| mnist | centred | 0.573 | 0.703 | 0.925 | 0.857 |
| mnist | entropy | 0.524 | 0.653 | 0.910 | 0.805 |
| smooth | logp | 0.824 | 0.828 | 0.633 | 0.381 |
| smooth | centred | 0.825 | 0.831 | 0.617 | 0.357 |
| smooth | entropy | 0.395 | 0.459 | 0.476 | 0.252 |
| mnist_noisy | logp | 0.976 | 0.988 | 0.930 | 0.860 |
| mnist_noisy | centred | 0.982 | 1.000 | 0.921 | 0.844 |
| mnist_noisy | entropy | 0.764 | 0.722 | 0.903 | 0.804 |
| rand_lsb | logp | 0.924 | 0.981 | 0.944 | 0.897 |
| rand_lsb | centred | 0.939 | 0.997 | 0.929 | 0.865 |
| rand_lsb | entropy | 0.667 | 0.744 | 0.911 | 0.801 |
| cued | logp | 0.999 | 1.000 | 0.940 | 0.889 |
| cued | centred | 0.997 | 0.997 | 0.933 | 0.874 |
| cued | entropy | 0.917 | 0.787 | 0.878 | 0.792 |
| cue_only | logp | 0.895 | 0.909 | 0.788 | 0.628 |
| cue_only | centred | 0.912 | 0.925 | 0.771 | 0.607 |
| cue_only | entropy | 0.515 | 0.522 | 0.555 | 0.298 |
| cue_partial | logp | 0.991 | 1.000 | 0.940 | 0.894 |
| cue_partial | centred | 0.992 | 1.000 | 0.935 | 0.879 |
| cue_partial | entropy | 0.857 | 0.841 | 0.898 | 0.809 |

