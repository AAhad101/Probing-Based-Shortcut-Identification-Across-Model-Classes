# CelebA test seeds — 95 % bootstrap intervals (post-hoc, from saved predictions)

Two-stage seed bootstrap (detector/bootstrap.py, 2000 replicates, rng key 40) over the 1600 test models (seeds [16, 17, 18, 19]); same replicates for every setting, so differences are paired. Nothing refitted, test seeds not re-scored. With only 4 test seeds the intervals are wide. A difference is called clear when its interval excludes 0.

| probes | variant | head | mapping acc | reliance Spearman | within-ρ Spearman |
|---|---|---|---|---|---|
| tier0 | logp | lr | 0.991 [0.986, 0.996] | 0.912 [0.884, 0.939] | 0.777 [0.717, 0.828] |
| tier0 | logp | mlp | 0.992 [0.986, 0.997] | 0.968 [0.949, 0.979] | 0.876 [0.848, 0.902] |
| tier0 | logp | rf | 0.986 [0.978, 0.994] | 0.978 [0.969, 0.984] | 0.878 [0.854, 0.901] |
| tier0 | logp | mtl | 0.991 [0.986, 0.996] | 0.951 [0.918, 0.971] | 0.848 [0.812, 0.885] |
| tier0 | centred | lr | 0.990 [0.984, 0.995] | 0.511 [0.448, 0.564] | 0.620 [0.575, 0.662] |
| tier0 | centred | mlp | 0.992 [0.986, 0.997] | 0.949 [0.928, 0.966] | 0.877 [0.836, 0.905] |
| tier0 | centred | rf | 0.984 [0.974, 0.992] | 0.978 [0.969, 0.984] | 0.878 [0.855, 0.901] |
| tier0 | centred | mtl | 0.989 [0.982, 0.994] | 0.940 [0.925, 0.954] | 0.860 [0.826, 0.888] |
| tier0 | entropy | lr | 0.958 [0.926, 0.983] | 0.914 [0.885, 0.936] | 0.734 [0.669, 0.793] |
| tier0 | entropy | mlp | 0.962 [0.931, 0.986] | 0.963 [0.939, 0.976] | 0.835 [0.783, 0.873] |
| tier0 | entropy | rf | 0.963 [0.944, 0.982] | 0.960 [0.949, 0.969] | 0.820 [0.779, 0.856] |
| tier0 | entropy | mtl | 0.968 [0.942, 0.989] | 0.962 [0.936, 0.975] | 0.823 [0.777, 0.860] |
| tier1 | logp | lr | 0.994 [0.988, 0.999] | 0.910 [0.887, 0.931] | 0.782 [0.742, 0.820] |
| tier1 | logp | mlp | 0.993 [0.985, 0.999] | 0.976 [0.971, 0.981] | 0.872 [0.837, 0.905] |
| tier1 | logp | rf | 0.987 [0.979, 0.994] | 0.977 [0.970, 0.983] | 0.867 [0.841, 0.893] |
| tier1 | logp | mtl | 0.995 [0.990, 0.999] | 0.977 [0.968, 0.984] | 0.871 [0.835, 0.906] |
| tier1 | centred | lr | 0.995 [0.990, 0.999] | 0.466 [0.392, 0.528] | 0.610 [0.571, 0.641] |
| tier1 | centred | mlp | 0.994 [0.988, 0.999] | 0.972 [0.966, 0.978] | 0.891 [0.866, 0.916] |
| tier1 | centred | rf | 0.986 [0.978, 0.993] | 0.977 [0.970, 0.983] | 0.867 [0.841, 0.894] |
| tier1 | centred | mtl | 0.994 [0.986, 0.999] | 0.963 [0.953, 0.972] | 0.830 [0.788, 0.871] |
| tier1 | entropy | lr | 0.959 [0.936, 0.976] | 0.910 [0.883, 0.930] | 0.723 [0.678, 0.767] |
| tier1 | entropy | mlp | 0.961 [0.934, 0.980] | 0.956 [0.932, 0.970] | 0.802 [0.759, 0.842] |
| tier1 | entropy | rf | 0.975 [0.960, 0.986] | 0.960 [0.949, 0.967] | 0.820 [0.789, 0.850] |
| tier1 | entropy | mtl | 0.963 [0.936, 0.981] | 0.954 [0.929, 0.967] | 0.802 [0.761, 0.842] |
| tier2 | logp | lr | 0.997 [0.991, 1.000] | 0.896 [0.864, 0.924] | 0.745 [0.695, 0.796] |
| tier2 | logp | mlp | 0.994 [0.987, 1.000] | 0.980 [0.976, 0.984] | 0.898 [0.870, 0.923] |
| tier2 | logp | rf | 0.984 [0.975, 0.993] | 0.977 [0.972, 0.981] | 0.870 [0.838, 0.897] |
| tier2 | logp | mtl | 0.995 [0.989, 0.999] | 0.978 [0.971, 0.985] | 0.888 [0.850, 0.925] |
| tier2 | centred | lr | 0.996 [0.989, 1.000] | 0.497 [0.421, 0.560] | 0.602 [0.559, 0.638] |
| tier2 | centred | mlp | 0.994 [0.987, 1.000] | 0.975 [0.968, 0.981] | 0.892 [0.857, 0.920] |
| tier2 | centred | rf | 0.985 [0.975, 0.994] | 0.977 [0.972, 0.981] | 0.869 [0.838, 0.897] |
| tier2 | centred | mtl | 0.996 [0.991, 1.000] | 0.971 [0.957, 0.981] | 0.862 [0.806, 0.905] |
| tier2 | entropy | lr | 0.959 [0.927, 0.981] | 0.902 [0.873, 0.927] | 0.700 [0.631, 0.761] |
| tier2 | entropy | mlp | 0.963 [0.934, 0.984] | 0.957 [0.936, 0.971] | 0.823 [0.770, 0.867] |
| tier2 | entropy | rf | 0.972 [0.963, 0.981] | 0.960 [0.951, 0.968] | 0.834 [0.786, 0.874] |
| tier2 | entropy | mtl | 0.966 [0.938, 0.987] | 0.956 [0.934, 0.969] | 0.819 [0.768, 0.862] |
| audit_tier2 | direct | gap | 0.869 [0.842, 0.890] | 0.903 [0.892, 0.913] | 0.738 [0.708, 0.763] |
| audit_tier2 | direct | rho | 0.869 [0.842, 0.890] | 0.932 [0.923, 0.939] | 0.738 [0.708, 0.763] |
| audit_faces_all | direct | gap | 0.949 [0.929, 0.968] | 0.940 [0.931, 0.947] | 0.810 [0.783, 0.832] |
| audit_faces_all | direct | rho | 0.949 [0.929, 0.968] | 0.951 [0.943, 0.959] | 0.810 [0.783, 0.832] |

## Paired differences

| comparison | metric | estimate [95 % CI] | share > 0 |
|---|---|---|---|
| tier0 lr: logp - entropy | mapping_acc | 0.033 [0.009, 0.064] | 1.00 |
| tier0 lr: logp - entropy | reliance_spearman | -0.001 [-0.015, 0.013] | 0.45 |
| tier0 lr: logp - entropy | reliance_within_rho | 0.044 [0.012, 0.078] | 0.99 |
| tier0 mlp: logp - entropy | mapping_acc | 0.030 [0.007, 0.059] | 1.00 |
| tier0 mlp: logp - entropy | reliance_spearman | 0.004 [-0.002, 0.014] | 0.92 |
| tier0 mlp: logp - entropy | reliance_within_rho | 0.042 [0.007, 0.079] | 0.99 |
| tier0 rf: logp - entropy | mapping_acc | 0.023 [0.009, 0.036] | 1.00 |
| tier0 rf: logp - entropy | reliance_spearman | 0.018 [0.014, 0.022] | 1.00 |
| tier0 rf: logp - entropy | reliance_within_rho | 0.059 [0.039, 0.083] | 1.00 |
| tier0 mtl: logp - entropy | mapping_acc | 0.023 [0.003, 0.048] | 0.99 |
| tier0 mtl: logp - entropy | reliance_spearman | -0.010 [-0.024, -0.001] | 0.02 |
| tier0 mtl: logp - entropy | reliance_within_rho | 0.025 [-0.013, 0.057] | 0.90 |
| tier0 logp: mlp - lr | mapping_acc | 0.001 [-0.002, 0.003] | 0.56 |
| tier0 logp: mlp - lr | reliance_spearman | 0.055 [0.039, 0.070] | 1.00 |
| tier0 logp: mlp - lr | reliance_within_rho | 0.099 [0.060, 0.141] | 1.00 |
| tier0 logp: rf - lr | mapping_acc | -0.005 [-0.014, 0.003] | 0.09 |
| tier0 logp: rf - lr | reliance_spearman | 0.065 [0.043, 0.087] | 1.00 |
| tier0 logp: rf - lr | reliance_within_rho | 0.101 [0.059, 0.147] | 1.00 |
| tier0 logp: mtl - lr | mapping_acc | 0.000 [-0.003, 0.003] | 0.41 |
| tier0 logp: mtl - lr | reliance_spearman | 0.039 [0.024, 0.051] | 1.00 |
| tier0 logp: mtl - lr | reliance_within_rho | 0.071 [0.028, 0.108] | 1.00 |
| tier0 logp: rf - mlp | mapping_acc | -0.006 [-0.014, 0.002] | 0.08 |
| tier0 logp: rf - mlp | reliance_spearman | 0.010 [0.003, 0.021] | 1.00 |
| tier0 logp: rf - mlp | reliance_within_rho | 0.002 [-0.021, 0.027] | 0.58 |
| tier0 logp: mtl - mlp | mapping_acc | -0.001 [-0.005, 0.003] | 0.32 |
| tier0 logp: mtl - mlp | reliance_spearman | -0.016 [-0.034, -0.007] | 0.00 |
| tier0 logp: mtl - mlp | reliance_within_rho | -0.028 [-0.045, -0.013] | 0.00 |
| tier0 logp: mtl - rf | mapping_acc | 0.005 [-0.003, 0.014] | 0.86 |
| tier0 logp: mtl - rf | reliance_spearman | -0.026 [-0.053, -0.011] | 0.00 |
| tier0 logp: mtl - rf | reliance_within_rho | -0.030 [-0.066, 0.001] | 0.03 |
| tier1 lr: logp - entropy | mapping_acc | 0.036 [0.021, 0.056] | 1.00 |
| tier1 lr: logp - entropy | reliance_spearman | 0.000 [-0.010, 0.012] | 0.53 |
| tier1 lr: logp - entropy | reliance_within_rho | 0.059 [0.029, 0.090] | 1.00 |
| tier1 mlp: logp - entropy | mapping_acc | 0.032 [0.016, 0.053] | 1.00 |
| tier1 mlp: logp - entropy | reliance_spearman | 0.020 [0.008, 0.041] | 1.00 |
| tier1 mlp: logp - entropy | reliance_within_rho | 0.070 [0.038, 0.105] | 1.00 |
| tier1 rf: logp - entropy | mapping_acc | 0.012 [0.001, 0.024] | 0.98 |
| tier1 rf: logp - entropy | reliance_spearman | 0.018 [0.013, 0.023] | 1.00 |
| tier1 rf: logp - entropy | reliance_within_rho | 0.047 [0.032, 0.063] | 1.00 |
| tier1 mtl: logp - entropy | mapping_acc | 0.032 [0.016, 0.056] | 1.00 |
| tier1 mtl: logp - entropy | reliance_spearman | 0.023 [0.014, 0.040] | 1.00 |
| tier1 mtl: logp - entropy | reliance_within_rho | 0.070 [0.039, 0.099] | 1.00 |
| tier1 logp: mlp - lr | mapping_acc | -0.001 [-0.007, 0.003] | 0.25 |
| tier1 logp: mlp - lr | reliance_spearman | 0.065 [0.047, 0.086] | 1.00 |
| tier1 logp: mlp - lr | reliance_within_rho | 0.090 [0.056, 0.121] | 1.00 |
| tier1 logp: rf - lr | mapping_acc | -0.008 [-0.014, -0.001] | 0.01 |
| tier1 logp: rf - lr | reliance_spearman | 0.067 [0.050, 0.085] | 1.00 |
| tier1 logp: rf - lr | reliance_within_rho | 0.085 [0.058, 0.115] | 1.00 |
| tier1 logp: mtl - lr | mapping_acc | 0.001 [-0.002, 0.004] | 0.43 |
| tier1 logp: mtl - lr | reliance_spearman | 0.067 [0.049, 0.083] | 1.00 |
| tier1 logp: mtl - lr | reliance_within_rho | 0.089 [0.057, 0.117] | 1.00 |
| tier1 logp: rf - mlp | mapping_acc | -0.006 [-0.013, 0.001] | 0.04 |
| tier1 logp: rf - mlp | reliance_spearman | 0.001 [-0.003, 0.005] | 0.75 |
| tier1 logp: rf - mlp | reliance_within_rho | -0.005 [-0.030, 0.022] | 0.38 |
| tier1 logp: mtl - mlp | mapping_acc | 0.002 [-0.002, 0.007] | 0.70 |
| tier1 logp: mtl - mlp | reliance_spearman | 0.001 [-0.005, 0.005] | 0.68 |
| tier1 logp: mtl - mlp | reliance_within_rho | -0.001 [-0.011, 0.009] | 0.41 |
| tier1 logp: mtl - rf | mapping_acc | 0.008 [0.003, 0.014] | 1.00 |
| tier1 logp: mtl - rf | reliance_spearman | -0.000 [-0.004, 0.003] | 0.44 |
| tier1 logp: mtl - rf | reliance_within_rho | 0.005 [-0.023, 0.028] | 0.61 |
| tier2 lr: logp - entropy | mapping_acc | 0.038 [0.019, 0.065] | 1.00 |
| tier2 lr: logp - entropy | reliance_spearman | -0.006 [-0.019, 0.006] | 0.18 |
| tier2 lr: logp - entropy | reliance_within_rho | 0.045 [0.010, 0.083] | 0.99 |
| tier2 mlp: logp - entropy | mapping_acc | 0.032 [0.014, 0.056] | 1.00 |
| tier2 mlp: logp - entropy | reliance_spearman | 0.023 [0.011, 0.042] | 1.00 |
| tier2 mlp: logp - entropy | reliance_within_rho | 0.075 [0.039, 0.111] | 1.00 |
| tier2 rf: logp - entropy | mapping_acc | 0.012 [0.004, 0.021] | 1.00 |
| tier2 rf: logp - entropy | reliance_spearman | 0.017 [0.012, 0.022] | 1.00 |
| tier2 rf: logp - entropy | reliance_within_rho | 0.036 [0.017, 0.058] | 1.00 |
| tier2 mtl: logp - entropy | mapping_acc | 0.029 [0.011, 0.054] | 1.00 |
| tier2 mtl: logp - entropy | reliance_spearman | 0.023 [0.014, 0.038] | 1.00 |
| tier2 mtl: logp - entropy | reliance_within_rho | 0.069 [0.045, 0.094] | 1.00 |
| tier2 logp: mlp - lr | mapping_acc | -0.002 [-0.008, 0.001] | 0.10 |
| tier2 logp: mlp - lr | reliance_spearman | 0.084 [0.060, 0.113] | 1.00 |
| tier2 logp: mlp - lr | reliance_within_rho | 0.153 [0.113, 0.186] | 1.00 |
| tier2 logp: rf - lr | mapping_acc | -0.012 [-0.019, -0.007] | 0.00 |
| tier2 logp: rf - lr | reliance_spearman | 0.081 [0.056, 0.108] | 1.00 |
| tier2 logp: rf - lr | reliance_within_rho | 0.125 [0.090, 0.159] | 1.00 |
| tier2 logp: mtl - lr | mapping_acc | -0.002 [-0.006, 0.001] | 0.09 |
| tier2 logp: mtl - lr | reliance_spearman | 0.082 [0.060, 0.107] | 1.00 |
| tier2 logp: mtl - lr | reliance_within_rho | 0.143 [0.107, 0.173] | 1.00 |
| tier2 logp: rf - mlp | mapping_acc | -0.010 [-0.018, -0.002] | 0.00 |
| tier2 logp: rf - mlp | reliance_spearman | -0.003 [-0.007, 0.000] | 0.03 |
| tier2 logp: rf - mlp | reliance_within_rho | -0.028 [-0.052, -0.004] | 0.01 |
| tier2 logp: mtl - mlp | mapping_acc | 0.001 [-0.004, 0.006] | 0.54 |
| tier2 logp: mtl - mlp | reliance_spearman | -0.002 [-0.007, 0.002] | 0.25 |
| tier2 logp: mtl - mlp | reliance_within_rho | -0.009 [-0.026, 0.005] | 0.13 |
| tier2 logp: mtl - rf | mapping_acc | 0.011 [0.005, 0.017] | 1.00 |
| tier2 logp: mtl - rf | reliance_spearman | 0.001 [-0.003, 0.006] | 0.74 |
| tier2 logp: mtl - rf | reliance_within_rho | 0.018 [-0.006, 0.043] | 0.92 |
| tier2 lr - direct audit tier2 (gap) | mapping_acc | 0.128 [0.109, 0.152] | 1.00 |
| tier2 lr - direct audit tier2 (gap) | reliance_spearman | -0.007 [-0.037, 0.021] | 0.38 |
| tier2 lr - direct audit tier2 (gap) | reliance_within_rho | 0.007 [-0.035, 0.060] | 0.63 |
| tier0 lr - direct audit all faces (gap) | mapping_acc | 0.042 [0.024, 0.061] | 1.00 |
| tier0 lr - direct audit all faces (gap) | reliance_spearman | -0.027 [-0.057, -0.000] | 0.03 |
| tier0 lr - direct audit all faces (gap) | reliance_within_rho | -0.033 [-0.105, 0.032] | 0.25 |
| tier2 lr - direct audit tier2 (rho) | mapping_acc | 0.128 [0.109, 0.152] | 1.00 |
| tier2 lr - direct audit tier2 (rho) | reliance_spearman | -0.036 [-0.068, -0.007] | 0.00 |
| tier2 lr - direct audit tier2 (rho) | reliance_within_rho | 0.007 [-0.035, 0.060] | 0.63 |
| tier0 lr - direct audit all faces (rho) | mapping_acc | 0.042 [0.024, 0.061] | 1.00 |
| tier0 lr - direct audit all faces (rho) | reliance_spearman | -0.039 [-0.071, -0.010] | 0.00 |
| tier0 lr - direct audit all faces (rho) | reliance_within_rho | -0.033 [-0.105, 0.032] | 0.25 |
| tier2 mlp - direct audit tier2 (gap) | mapping_acc | 0.126 [0.104, 0.151] | 1.00 |
| tier2 mlp - direct audit tier2 (gap) | reliance_spearman | 0.078 [0.068, 0.087] | 1.00 |
| tier2 mlp - direct audit tier2 (gap) | reliance_within_rho | 0.160 [0.132, 0.189] | 1.00 |
| tier0 mlp - direct audit all faces (gap) | mapping_acc | 0.042 [0.024, 0.061] | 1.00 |
| tier0 mlp - direct audit all faces (gap) | reliance_spearman | 0.028 [0.007, 0.043] | 1.00 |
| tier0 mlp - direct audit all faces (gap) | reliance_within_rho | 0.066 [0.032, 0.103] | 1.00 |
| tier2 mlp - direct audit tier2 (rho) | mapping_acc | 0.126 [0.104, 0.151] | 1.00 |
| tier2 mlp - direct audit tier2 (rho) | reliance_spearman | 0.049 [0.041, 0.057] | 1.00 |
| tier2 mlp - direct audit tier2 (rho) | reliance_within_rho | 0.160 [0.132, 0.189] | 1.00 |
| tier0 mlp - direct audit all faces (rho) | mapping_acc | 0.042 [0.024, 0.061] | 1.00 |
| tier0 mlp - direct audit all faces (rho) | reliance_spearman | 0.016 [-0.007, 0.033] | 0.92 |
| tier0 mlp - direct audit all faces (rho) | reliance_within_rho | 0.066 [0.032, 0.103] | 1.00 |
| tier2 rf - direct audit tier2 (gap) | mapping_acc | 0.116 [0.096, 0.139] | 1.00 |
| tier2 rf - direct audit tier2 (gap) | reliance_spearman | 0.074 [0.065, 0.085] | 1.00 |
| tier2 rf - direct audit tier2 (gap) | reliance_within_rho | 0.132 [0.103, 0.165] | 1.00 |
| tier0 rf - direct audit all faces (gap) | mapping_acc | 0.037 [0.021, 0.054] | 1.00 |
| tier0 rf - direct audit all faces (gap) | reliance_spearman | 0.038 [0.026, 0.050] | 1.00 |
| tier0 rf - direct audit all faces (gap) | reliance_within_rho | 0.068 [0.033, 0.105] | 1.00 |
| tier2 rf - direct audit tier2 (rho) | mapping_acc | 0.116 [0.096, 0.139] | 1.00 |
| tier2 rf - direct audit tier2 (rho) | reliance_spearman | 0.045 [0.037, 0.054] | 1.00 |
| tier2 rf - direct audit tier2 (rho) | reliance_within_rho | 0.132 [0.103, 0.165] | 1.00 |
| tier0 rf - direct audit all faces (rho) | mapping_acc | 0.037 [0.021, 0.054] | 1.00 |
| tier0 rf - direct audit all faces (rho) | reliance_spearman | 0.026 [0.012, 0.039] | 1.00 |
| tier0 rf - direct audit all faces (rho) | reliance_within_rho | 0.068 [0.033, 0.105] | 1.00 |
| tier2 mtl - direct audit tier2 (gap) | mapping_acc | 0.126 [0.106, 0.151] | 1.00 |
| tier2 mtl - direct audit tier2 (gap) | reliance_spearman | 0.076 [0.065, 0.087] | 1.00 |
| tier2 mtl - direct audit tier2 (gap) | reliance_within_rho | 0.151 [0.117, 0.187] | 1.00 |
| tier0 mtl - direct audit all faces (gap) | mapping_acc | 0.042 [0.023, 0.062] | 1.00 |
| tier0 mtl - direct audit all faces (gap) | reliance_spearman | 0.012 [-0.025, 0.035] | 0.76 |
| tier0 mtl - direct audit all faces (gap) | reliance_within_rho | 0.038 [-0.007, 0.084] | 0.95 |
| tier2 mtl - direct audit tier2 (rho) | mapping_acc | 0.126 [0.106, 0.151] | 1.00 |
| tier2 mtl - direct audit tier2 (rho) | reliance_spearman | 0.047 [0.037, 0.056] | 1.00 |
| tier2 mtl - direct audit tier2 (rho) | reliance_within_rho | 0.151 [0.117, 0.187] | 1.00 |
| tier0 mtl - direct audit all faces (rho) | mapping_acc | 0.042 [0.023, 0.062] | 1.00 |
| tier0 mtl - direct audit all faces (rho) | reliance_spearman | 0.000 [-0.039, 0.025] | 0.53 |
| tier0 mtl - direct audit all faces (rho) | reliance_within_rho | 0.038 [-0.007, 0.084] | 0.95 |
