# CelebA learned probes `generator_k64` — seeds [16, 17, 18, 19] (post-hoc)

Detector heads fitted on 5760 dev head models (seeds 0-15), scored on 1440 models of seeds 16-19 with the CelebA chosen hyperparameters. learned_init = the probes before training; faces / tier0 = fixed probes. Mapping chance 0.125. Run 2026-11-29 23:30.

| probes | variant | head | mapping acc | reliance Spearman | within-ρ |
|---|---|---|---|---|---|
| learned | logp | lr | 0.956 | 0.821 | 0.671 |
| learned | logp | mlp | 0.960 | 0.940 | 0.785 |
| learned | logp | rf | 0.928 | 0.927 | 0.768 |
| learned | logp | mtl | 0.956 | 0.936 | 0.802 |
| learned | entropy | lr | 0.822 | 0.694 | 0.500 |
| learned | entropy | mlp | 0.872 | 0.877 | 0.680 |
| learned | entropy | rf | 0.892 | 0.877 | 0.733 |
| learned | entropy | mtl | 0.882 | 0.861 | 0.659 |
| learned_init | logp | lr | 0.306 | 0.130 | 0.219 |
| learned_init | logp | mlp | 0.311 | 0.198 | 0.250 |
| learned_init | logp | rf | 0.322 | 0.306 | 0.284 |
| learned_init | logp | mtl | 0.254 | 0.292 | 0.326 |
| learned_init | entropy | lr | 0.279 | 0.134 | 0.227 |
| learned_init | entropy | mlp | 0.343 | 0.265 | 0.329 |
| learned_init | entropy | rf | 0.299 | 0.288 | 0.284 |
| learned_init | entropy | mtl | 0.258 | 0.297 | 0.338 |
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
| learned | 0.963 / 0.890 | 0.994 / 0.968 | 0.994 / 0.980 | 0.875 / 0.751 | 0.963 / 0.927 | 0.919 / 0.942 | 0.944 / 0.908 | 0.975 / 0.944 | 0.981 / 0.973 |
| learned_init | 0.163 / 0.111 | 0.225 / 0.322 | 0.237 / 0.308 | 0.306 / 0.375 | 0.344 / 0.330 | 0.119 / -0.154 | 0.300 / 0.250 | 0.331 / 0.414 | 0.263 / 0.188 |
| faces | 0.994 / 0.969 | 0.988 / 0.976 | 1.000 / 0.991 | 0.944 / 0.932 | 0.988 / 0.969 | 0.994 / 0.980 | 1.000 / 0.967 | 0.988 / 0.975 | 0.994 / 0.985 |
| tier0 | 1.000 / 0.964 | 1.000 / 0.981 | 1.000 / 0.990 | 0.931 / 0.926 | 0.994 / 0.967 | 0.988 / 0.973 | 1.000 / 0.968 | 0.994 / 0.979 | 1.000 / 0.982 |
