# CelebA out-of-zoo test: unseen backbone (scored once, post-hoc design)

Detector fitted on all 6080 dev models of the main zoo (fixed hyperparameters, meta/chosen_hparams.json) and applied to 480 models on backbone(s) ['convnext_t'] that no detector ever saw (heads lr/svm/mlp, seeds [16, 17, 18, 19], main ρ grid). Mean reliance by ρ: {'0.7': 0.030627336787049597, '0.9': 0.1552420364834289, '0.95': 0.21793144724431865, '0.98': 0.27044883552790794, '0.99': 0.2948211358121329}. Baselines: chance 0.125, ρ-only reliance Spearman 0.809. Direct-audit rows need no training (see audit/summary.md). Run 2026-11-20 15:07.

| probes | variant | head | mapping acc | attribute acc | reliance Spearman | within-ρ | R² |
|---|---|---|---|---|---|---|---|
| tier0 | logp | lr | 0.967 | 0.967 | 0.895 | 0.644 | 0.615 |
| tier0 | logp | mlp | 0.954 | 0.954 | 0.955 | 0.757 | 0.906 |
| tier0 | logp | rf | 0.944 | 0.946 | 0.950 | 0.737 | 0.863 |
| tier0 | logp | mtl | 0.969 | 0.969 | 0.940 | 0.757 | 0.859 |
| tier0 | entropy | lr | 0.910 | 0.912 | 0.871 | 0.591 | 0.727 |
| tier0 | entropy | mlp | 0.923 | 0.925 | 0.911 | 0.668 | 0.819 |
| tier0 | entropy | rf | 0.938 | 0.940 | 0.897 | 0.632 | 0.693 |
| tier0 | entropy | mtl | 0.925 | 0.927 | 0.902 | 0.638 | 0.786 |
| random | logp | lr | 0.190 | 0.267 | -0.218 | -0.004 | -0.017 |
| random | logp | mlp | 0.206 | 0.275 | -0.126 | 0.021 | -0.343 |
| random | logp | rf | 0.173 | 0.242 | 0.046 | 0.244 | -0.055 |
| random | logp | mtl | 0.237 | 0.294 | -0.098 | 0.052 | -0.679 |
| random | entropy | lr | 0.231 | 0.308 | -0.026 | 0.263 | -0.061 |
| random | entropy | mlp | 0.150 | 0.242 | 0.006 | 0.263 | -0.171 |
| random | entropy | rf | 0.173 | 0.256 | 0.054 | 0.216 | -0.027 |
| random | entropy | mtl | 0.177 | 0.246 | -0.106 | 0.019 | -0.363 |
| tier1 | logp | lr | 0.977 | 0.977 | 0.912 | 0.688 | 0.735 |
| tier1 | logp | mlp | 0.983 | 0.983 | 0.968 | 0.766 | 0.939 |
| tier1 | logp | rf | 0.981 | 0.981 | 0.965 | 0.757 | 0.901 |
| tier1 | logp | mtl | 0.983 | 0.983 | 0.962 | 0.755 | 0.938 |
| tier1 | entropy | lr | 0.952 | 0.952 | 0.907 | 0.607 | 0.833 |
| tier1 | entropy | mlp | 0.938 | 0.938 | 0.937 | 0.719 | 0.891 |
| tier1 | entropy | rf | 0.946 | 0.948 | 0.947 | 0.728 | 0.834 |
| tier1 | entropy | mtl | 0.950 | 0.950 | 0.930 | 0.748 | 0.871 |
| tier2 | logp | lr | 0.998 | 0.998 | 0.890 | 0.586 | 0.673 |
| tier2 | logp | mlp | 0.998 | 0.998 | 0.960 | 0.704 | 0.865 |
| tier2 | logp | rf | 0.977 | 0.977 | 0.957 | 0.695 | 0.894 |
| tier2 | logp | mtl | 0.998 | 0.998 | 0.955 | 0.688 | 0.860 |
| tier2 | entropy | lr | 0.923 | 0.925 | 0.903 | 0.592 | 0.814 |
| tier2 | entropy | mlp | 0.940 | 0.942 | 0.919 | 0.574 | 0.827 |
| tier2 | entropy | rf | 0.929 | 0.929 | 0.933 | 0.642 | 0.815 |
| tier2 | entropy | mtl | 0.919 | 0.921 | 0.896 | 0.594 | 0.799 |
| audit_tier2 | direct | gap | 0.844 | 0.844 | 0.899 | 0.700 | -3.875 |
| audit_tier2 | direct | rho | 0.844 | 0.844 | 0.937 | 0.700 | 0.895 |
| audit_faces_all | direct | gap | 0.944 | 0.944 | 0.954 | 0.784 | -2.394 |
| audit_faces_all | direct | rho | 0.944 | 0.944 | 0.964 | 0.784 | 0.901 |

## By model kind (mapping acc / reliance Spearman)

| probes | variant | head | convnext_t_lr | convnext_t_mlp | convnext_t_svm |
|---|---|---|---|---|---|
| tier0 | logp | lr | 0.956 / 0.866 | 0.950 / 0.913 | 0.994 / 0.938 |
| tier0 | logp | mlp | 0.931 / 0.927 | 0.944 / 0.957 | 0.988 / 0.972 |
| tier0 | logp | rf | 0.925 / 0.939 | 0.956 / 0.942 | 0.950 / 0.972 |
| tier0 | logp | mtl | 0.944 / 0.887 | 0.969 / 0.947 | 0.994 / 0.974 |
| tier0 | entropy | lr | 0.875 / 0.817 | 0.894 / 0.876 | 0.963 / 0.905 |
| tier0 | entropy | mlp | 0.906 / 0.864 | 0.900 / 0.903 | 0.963 / 0.956 |
| tier0 | entropy | rf | 0.956 / 0.877 | 0.912 / 0.865 | 0.944 / 0.927 |
| tier0 | entropy | mtl | 0.912 / 0.850 | 0.900 / 0.901 | 0.963 / 0.946 |
| random | logp | lr | 0.175 / -0.173 | 0.219 / -0.308 | 0.175 / -0.079 |
| random | logp | mlp | 0.200 / -0.086 | 0.194 / -0.254 | 0.225 / -0.008 |
| random | logp | rf | 0.206 / -0.001 | 0.194 / -0.113 | 0.119 / 0.136 |
| random | logp | mtl | 0.237 / -0.023 | 0.263 / -0.201 | 0.212 / -0.046 |
| random | entropy | lr | 0.175 / -0.053 | 0.256 / -0.163 | 0.263 / -0.040 |
| random | entropy | mlp | 0.125 / -0.071 | 0.113 / -0.194 | 0.212 / 0.069 |
| random | entropy | rf | 0.206 / 0.035 | 0.181 / -0.147 | 0.131 / 0.094 |
| random | entropy | mtl | 0.125 / -0.100 | 0.150 / -0.226 | 0.256 / 0.019 |
| tier1 | logp | lr | 0.994 / 0.888 | 0.975 / 0.935 | 0.963 / 0.937 |
| tier1 | logp | mlp | 0.988 / 0.960 | 0.969 / 0.965 | 0.994 / 0.974 |
| tier1 | logp | rf | 0.981 / 0.963 | 0.981 / 0.954 | 0.981 / 0.975 |
| tier1 | logp | mtl | 0.994 / 0.945 | 0.975 / 0.961 | 0.981 / 0.978 |
| tier1 | entropy | lr | 0.938 / 0.893 | 0.944 / 0.884 | 0.975 / 0.932 |
| tier1 | entropy | mlp | 0.925 / 0.913 | 0.931 / 0.928 | 0.956 / 0.961 |
| tier1 | entropy | rf | 0.969 / 0.935 | 0.894 / 0.941 | 0.975 / 0.962 |
| tier1 | entropy | mtl | 0.950 / 0.905 | 0.950 / 0.926 | 0.950 / 0.953 |
| tier2 | logp | lr | 0.994 / 0.863 | 1.000 / 0.899 | 1.000 / 0.930 |
| tier2 | logp | mlp | 0.994 / 0.957 | 1.000 / 0.957 | 1.000 / 0.975 |
| tier2 | logp | rf | 0.975 / 0.950 | 0.963 / 0.945 | 0.994 / 0.974 |
| tier2 | logp | mtl | 0.994 / 0.945 | 1.000 / 0.957 | 1.000 / 0.975 |
| tier2 | entropy | lr | 0.919 / 0.896 | 0.906 / 0.883 | 0.944 / 0.915 |
| tier2 | entropy | mlp | 0.931 / 0.906 | 0.919 / 0.897 | 0.969 / 0.945 |
| tier2 | entropy | rf | 0.956 / 0.918 | 0.906 / 0.911 | 0.925 / 0.966 |
| tier2 | entropy | mtl | 0.900 / 0.861 | 0.906 / 0.891 | 0.950 / 0.921 |
| audit_tier2 | direct | gap | 0.825 / 0.864 | 0.812 / 0.892 | 0.894 / 0.938 |
| audit_tier2 | direct | rho | 0.825 / 0.917 | 0.812 / 0.936 | 0.894 / 0.955 |
| audit_faces_all | direct | gap | 0.925 / 0.941 | 0.950 / 0.957 | 0.956 / 0.976 |
| audit_faces_all | direct | rho | 0.925 / 0.958 | 0.950 / 0.970 | 0.956 / 0.975 |
