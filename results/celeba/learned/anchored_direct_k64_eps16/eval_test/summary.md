# CelebA learned probes `anchored_direct_k64_eps16` — seeds [16, 17, 18, 19] (post-hoc)

Detector heads fitted on 5760 dev head models (seeds 0-15), scored on 1440 models of seeds 16-19 with the CelebA chosen hyperparameters. learned_init = the probes before training; faces / tier0 = fixed probes. Mapping chance 0.125. Run 2026-11-29 22:32.

| probes | variant | head | mapping acc | reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.996 | 0.945 | 0.804 |
| learned | logp | mlp | 0.994 | 0.984 | 0.900 |
| learned | logp | rf | 0.990 | 0.981 | 0.887 |
| learned | logp | mtl | 0.995 | 0.981 | 0.900 |
| learned | entropy | lr | 0.978 | 0.925 | 0.718 |
| learned | entropy | mlp | 0.982 | 0.967 | 0.847 |
| learned | entropy | rf | 0.990 | 0.965 | 0.806 |
| learned | entropy | mtl | 0.981 | 0.963 | 0.817 |
| learned_init | logp | lr | 0.988 | 0.916 | 0.761 |
| learned_init | logp | mlp | 0.987 | 0.979 | 0.890 |
| learned_init | logp | rf | 0.980 | 0.977 | 0.869 |
| learned_init | logp | mtl | 0.989 | 0.979 | 0.874 |
| learned_init | entropy | lr | 0.944 | 0.912 | 0.708 |
| learned_init | entropy | mlp | 0.955 | 0.962 | 0.808 |
| learned_init | entropy | rf | 0.965 | 0.963 | 0.824 |
| learned_init | entropy | mtl | 0.953 | 0.958 | 0.798 |
| faces | logp | lr | 0.988 | 0.916 | 0.761 |
| faces | logp | mlp | 0.987 | 0.978 | 0.877 |
| faces | logp | rf | 0.979 | 0.977 | 0.872 |
| faces | logp | mtl | 0.988 | 0.979 | 0.876 |
| faces | entropy | lr | 0.944 | 0.912 | 0.708 |
| faces | entropy | mlp | 0.953 | 0.962 | 0.811 |
| faces | entropy | rf | 0.966 | 0.963 | 0.823 |
| faces | entropy | mtl | 0.955 | 0.957 | 0.800 |
| tier0 | logp | lr | 0.990 | 0.918 | 0.765 |
| tier0 | logp | mlp | 0.991 | 0.967 | 0.854 |
| tier0 | logp | rf | 0.987 | 0.978 | 0.870 |
| tier0 | logp | mtl | 0.990 | 0.977 | 0.883 |
| tier0 | entropy | lr | 0.954 | 0.919 | 0.732 |
| tier0 | entropy | mlp | 0.960 | 0.963 | 0.818 |
| tier0 | entropy | rf | 0.964 | 0.960 | 0.811 |
| tier0 | entropy | mtl | 0.963 | 0.959 | 0.795 |

## By model kind (logp, mtl head; mapping acc / reliance Spearman)

| probes | clip_b32_lr | clip_b32_mlp | clip_b32_svm | resnet50_lr | resnet50_mlp | resnet50_svm | vit_b16_lr | vit_b16_mlp | vit_b16_svm |
|---|---|---|---|---|---|---|---|---|---|
| learned | 0.981 / 0.972 | 0.994 / 0.979 | 1.000 / 0.991 | 0.994 / 0.953 | 1.000 / 0.968 | 1.000 / 0.976 | 1.000 / 0.970 | 0.988 / 0.975 | 1.000 / 0.986 |
| learned_init | 0.994 / 0.970 | 0.988 / 0.976 | 1.000 / 0.991 | 0.950 / 0.933 | 0.988 / 0.967 | 0.994 / 0.980 | 1.000 / 0.966 | 0.988 / 0.974 | 1.000 / 0.985 |
| faces | 0.994 / 0.969 | 0.988 / 0.976 | 1.000 / 0.991 | 0.944 / 0.932 | 0.988 / 0.969 | 0.994 / 0.980 | 1.000 / 0.967 | 0.988 / 0.975 | 0.994 / 0.985 |
| tier0 | 1.000 / 0.964 | 1.000 / 0.981 | 1.000 / 0.990 | 0.931 / 0.926 | 0.994 / 0.967 | 0.988 / 0.973 | 1.000 / 0.968 | 0.994 / 0.979 | 1.000 / 0.982 |
