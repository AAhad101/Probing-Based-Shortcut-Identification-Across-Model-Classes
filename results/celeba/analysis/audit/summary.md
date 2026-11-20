# CelebA direct-audit baseline (post-hoc; no meta-classifier, nothing fitted)

An auditor with tier-2 knowledge (target labels + candidate attributes of the probes) measures each model directly: for every candidate mapping, the gap in true-class probability between probes where the attribute agrees with the class and probes where it disagrees (celeba/audit.py). Mapping = largest gap. Reliance: `gap` = the largest gap (ρ unknown), `rho` = (ρ − 1/2) × gap with the TRUE ρ (oracle). Probe sets: audit_tier2 = faces_conflict (64 faces, the tier-2 meta-classifier's input); audit_faces_all = all four face types (256 faces, labelled). Run 2026-11-20 15:08.

## dev seeds (6080 models)

| probes | variant | head | mapping acc | attribute acc | reliance Spearman | within-ρ | R² |
|---|---|---|---|---|---|---|---|
| audit_tier2 | direct | gap | 0.869 | 0.871 | 0.909 | 0.744 | -3.242 |
| audit_tier2 | direct | rho | 0.869 | 0.871 | 0.936 | 0.744 | 0.884 |
| audit_faces_all | direct | gap | 0.955 | 0.955 | 0.952 | 0.838 | -2.242 |
| audit_faces_all | direct | rho | 0.955 | 0.955 | 0.963 | 0.838 | 0.905 |

By model kind (mapping acc / reliance Spearman):

| probes | variant | head | clip_b32_lr | clip_b32_mlp | clip_b32_svm | resnet50_ft | resnet50_lr | resnet50_mlp | resnet50_svm | vit_b16_lr | vit_b16_mlp | vit_b16_svm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| audit_tier2 | direct | gap | 0.850 / 0.858 | 0.847 / 0.876 | 0.934 / 0.949 | 0.816 / 0.936 | 0.838 / 0.890 | 0.880 / 0.925 | 0.911 / 0.940 | 0.850 / 0.874 | 0.848 / 0.883 | 0.892 / 0.934 |
| audit_tier2 | direct | rho | 0.850 / 0.903 | 0.847 / 0.915 | 0.934 / 0.959 | 0.816 / 0.947 | 0.838 / 0.929 | 0.880 / 0.943 | 0.911 / 0.953 | 0.850 / 0.912 | 0.848 / 0.920 | 0.892 / 0.954 |
| audit_faces_all | direct | gap | 0.963 / 0.960 | 0.955 / 0.968 | 0.961 / 0.977 | 0.938 / 0.945 | 0.923 / 0.932 | 0.964 / 0.938 | 0.959 / 0.962 | 0.950 / 0.948 | 0.958 / 0.957 | 0.969 / 0.972 |
| audit_faces_all | direct | rho | 0.963 / 0.972 | 0.955 / 0.979 | 0.961 / 0.983 | 0.938 / 0.946 | 0.923 / 0.952 | 0.964 / 0.944 | 0.959 / 0.964 | 0.950 / 0.963 | 0.958 / 0.968 | 0.969 / 0.969 |

## test seeds (1600 models)

| probes | variant | head | mapping acc | attribute acc | reliance Spearman | within-ρ | R² |
|---|---|---|---|---|---|---|---|
| audit_tier2 | direct | gap | 0.869 | 0.872 | 0.903 | 0.738 | -3.169 |
| audit_tier2 | direct | rho | 0.869 | 0.872 | 0.932 | 0.738 | 0.875 |
| audit_faces_all | direct | gap | 0.949 | 0.949 | 0.940 | 0.810 | -2.097 |
| audit_faces_all | direct | rho | 0.949 | 0.949 | 0.951 | 0.810 | 0.877 |

By model kind (mapping acc / reliance Spearman):

| probes | variant | head | clip_b32_lr | clip_b32_mlp | clip_b32_svm | resnet50_ft | resnet50_lr | resnet50_mlp | resnet50_svm | vit_b16_lr | vit_b16_mlp | vit_b16_svm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| audit_tier2 | direct | gap | 0.869 / 0.844 | 0.844 / 0.859 | 0.906 / 0.945 | 0.881 / 0.945 | 0.831 / 0.876 | 0.863 / 0.893 | 0.925 / 0.925 | 0.831 / 0.870 | 0.838 / 0.879 | 0.900 / 0.926 |
| audit_tier2 | direct | rho | 0.869 / 0.893 | 0.844 / 0.906 | 0.906 / 0.952 | 0.881 / 0.952 | 0.831 / 0.919 | 0.863 / 0.931 | 0.925 / 0.949 | 0.831 / 0.912 | 0.838 / 0.919 | 0.900 / 0.947 |
| audit_faces_all | direct | gap | 0.981 / 0.960 | 0.925 / 0.962 | 0.944 / 0.981 | 0.963 / 0.953 | 0.906 / 0.928 | 0.956 / 0.922 | 0.975 / 0.958 | 0.956 / 0.946 | 0.919 / 0.947 | 0.969 / 0.972 |
| audit_faces_all | direct | rho | 0.981 / 0.974 | 0.925 / 0.973 | 0.944 / 0.985 | 0.963 / 0.954 | 0.906 / 0.951 | 0.956 / 0.931 | 0.975 / 0.963 | 0.956 / 0.964 | 0.919 / 0.962 | 0.969 / 0.973 |

