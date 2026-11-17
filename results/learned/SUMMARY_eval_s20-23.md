# Learned probes: all runs (eval_s20-23)

41 runs. Mapping chance = 0.25. Heads use the fixed hyperparameters from results/final/chosen_hparams.json, fitted on seeds 0-15 (all 5 model kinds) and scored on the evaluation seeds of `eval_s20-23`. For eval_s16-19 these seeds also chose the stopping epoch, so learned probes are slightly favoured there; the clean test is eval_s20-23.

## Runs

| run | best epoch | validation score |
|---|---|---|
| colour_direct_k128 | 48 | 0.626 |
| colour_direct_k16 | 19 | 0.428 |
| colour_direct_k64 | 48 | 0.585 |
| colour_direct_k64_noquant | 48 | 0.583 |
| colour_direct_k64_seed1 | 15 | 0.440 |
| colour_direct_k64_seed2 | 48 | 0.579 |
| colour_generator_k128 | 28 | 0.930 |
| colour_generator_k16 | 35 | 0.874 |
| colour_generator_k64 | 31 | 0.896 |
| colour_generator_k64_noquant | 42 | 0.898 |
| colour_generator_k64_paperhead | 0 | 0.107 |
| colour_generator_k64_paperhead_nostop | 20 | 0.138 |
| colour_generator_k64_paperhead_nostop_nowd | 41 | 0.884 |
| colour_generator_k64_seed1 | 45 | 0.907 |
| colour_generator_k64_seed2 | 35 | 0.914 |
| colour_probegen_k64 | 49 | 0.896 |
| colour_probegen_k64_paper | 2 | 0.180 |
| colour_probegen_k64_paper_nostop | 2 | 0.172 |
| colour_probegen_k64_paper_nostop_nowd | 44 | 0.540 |
| colour_probegen_k64_paper_seed1 | 1 | 0.138 |
| colour_probegen_k64_paper_seed2 | 11 | 0.184 |
| lsb_direct_k128 | 31 | 0.786 |
| lsb_direct_k16 | 40 | 0.797 |
| lsb_direct_k64 | 37 | 0.793 |
| lsb_direct_k64_noquant | 19 | 0.786 |
| lsb_direct_k64_seed1 | 38 | 0.791 |
| lsb_direct_k64_seed2 | 39 | 0.799 |
| lsb_generator_k128 | 44 | 0.818 |
| lsb_generator_k16 | 20 | 0.813 |
| lsb_generator_k64 | 8 | 0.800 |
| lsb_generator_k64_neural | 20 | 0.926 |
| lsb_generator_k64_neural_seed1 | 5 | 0.911 |
| lsb_generator_k64_neural_seed2 | 7 | 0.893 |
| lsb_generator_k64_noquant | 37 | 0.816 |
| lsb_generator_k64_paperhead | 31 | 0.823 |
| lsb_generator_k64_seed1 | 11 | 0.811 |
| lsb_generator_k64_seed2 | 32 | 0.818 |
| lsb_probegen_k64 | 37 | 0.821 |
| lsb_probegen_k64_paper | 43 | 0.809 |
| lsb_probegen_k64_paper_seed1 | 37 | 0.822 |
| lsb_probegen_k64_paper_seed2 | 28 | 0.809 |

## Main runs: learned vs random probes (logp descriptor)

**colour / generator** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.983 ± 0.003 | 0.665 | 0.728 (mnist) | 0.818 ± 0.045 |
| lr | reliance ρ | 0.860 ± 0.021 | 0.845 | 0.859 (mnist) | 0.763 ± 0.038 |
| lr | within-ρ | 0.589 ± 0.015 | 0.631 | 0.642 (mnist) | 0.519 ± 0.093 |
| mlp | mapping acc | 0.985 ± 0.003 | 0.740 | 0.810 (mnist) | 0.859 ± 0.043 |
| mlp | reliance ρ | 0.907 ± 0.012 | 0.892 | 0.900 (mnist) | 0.817 ± 0.042 |
| mlp | within-ρ | 0.741 ± 0.004 | 0.743 | 0.699 (mnist) | 0.592 ± 0.069 |
| rf | mapping acc | 0.964 ± 0.007 | 0.708 | 0.770 (mnist) | 0.905 ± 0.031 |
| rf | reliance ρ | 0.917 ± 0.013 | 0.900 | 0.902 (mnist) | 0.858 ± 0.044 |
| rf | within-ρ | 0.792 ± 0.027 | 0.732 | 0.717 (mnist) | 0.662 ± 0.111 |
| mtl | mapping acc | 0.987 ± 0.001 | 0.760 | 0.825 (mnist) | 0.862 ± 0.040 |
| mtl | reliance ρ | 0.909 ± 0.014 | 0.898 | 0.908 (mnist) | 0.776 ± 0.017 |
| mtl | within-ρ | 0.669 ± 0.010 | 0.680 | 0.668 (mnist) | 0.452 ± 0.044 |

**colour / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.668 ± 0.033 | 0.665 | 0.728 (mnist) | 0.321 ± 0.010 |
| lr | reliance ρ | 0.350 ± 0.134 | 0.845 | 0.859 (mnist) | 0.246 ± 0.031 |
| lr | within-ρ | 0.194 ± 0.113 | 0.631 | 0.642 (mnist) | 0.066 ± 0.111 |
| mlp | mapping acc | 0.677 ± 0.026 | 0.740 | 0.810 (mnist) | 0.337 ± 0.011 |
| mlp | reliance ρ | 0.350 ± 0.093 | 0.892 | 0.900 (mnist) | 0.276 ± 0.041 |
| mlp | within-ρ | 0.181 ± 0.059 | 0.743 | 0.699 (mnist) | 0.070 ± 0.114 |
| rf | mapping acc | 0.612 ± 0.037 | 0.708 | 0.770 (mnist) | 0.428 ± 0.041 |
| rf | reliance ρ | 0.606 ± 0.022 | 0.900 | 0.902 (mnist) | 0.461 ± 0.037 |
| rf | within-ρ | 0.229 ± 0.032 | 0.732 | 0.717 (mnist) | 0.225 ± 0.047 |
| mtl | mapping acc | 0.636 ± 0.079 | 0.760 | 0.825 (mnist) | 0.331 ± 0.030 |
| mtl | reliance ρ | 0.455 ± 0.087 | 0.898 | 0.908 (mnist) | 0.342 ± 0.035 |
| mtl | within-ρ | 0.230 ± 0.075 | 0.680 | 0.668 (mnist) | 0.224 ± 0.076 |

**lsb / generator** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.848 ± 0.006 | 0.948 | 0.995 (mnist_noisy) | 0.491 ± 0.019 |
| lr | reliance ρ | 0.808 ± 0.027 | 0.932 | 0.933 (mnist) | 0.637 ± 0.019 |
| lr | within-ρ | 0.742 ± 0.022 | 0.873 | 0.892 (mnist) | 0.695 ± 0.026 |
| mlp | mapping acc | 0.848 ± 0.003 | 0.980 | 0.995 (mnist_noisy) | 0.502 ± 0.010 |
| mlp | reliance ρ | 0.865 ± 0.006 | 0.958 | 0.956 (mnist_noisy) | 0.727 ± 0.004 |
| mlp | within-ρ | 0.818 ± 0.013 | 0.914 | 0.927 (mnist) | 0.786 ± 0.005 |
| rf | mapping acc | 0.863 ± 0.003 | 0.955 | 0.978 (mnist_noisy) | 0.763 ± 0.009 |
| rf | reliance ρ | 0.868 ± 0.010 | 0.968 | 0.970 (mnist_noisy) | 0.852 ± 0.012 |
| rf | within-ρ | 0.861 ± 0.008 | 0.943 | 0.960 (mnist) | 0.854 ± 0.008 |
| mtl | mapping acc | 0.847 ± 0.004 | 0.975 | 0.998 (mnist_noisy) | 0.517 ± 0.024 |
| mtl | reliance ρ | 0.885 ± 0.002 | 0.959 | 0.967 (mnist_noisy) | 0.717 ± 0.022 |
| mtl | within-ρ | 0.826 ± 0.003 | 0.906 | 0.926 (mnist) | 0.763 ± 0.008 |

**lsb / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.846 ± 0.001 | 0.948 | 0.995 (mnist_noisy) | 0.438 ± 0.009 |
| lr | reliance ρ | 0.782 ± 0.016 | 0.932 | 0.933 (mnist) | 0.592 ± 0.022 |
| lr | within-ρ | 0.688 ± 0.017 | 0.873 | 0.892 (mnist) | 0.665 ± 0.021 |
| mlp | mapping acc | 0.848 ± 0.003 | 0.980 | 0.995 (mnist_noisy) | 0.417 ± 0.011 |
| mlp | reliance ρ | 0.854 ± 0.010 | 0.958 | 0.956 (mnist_noisy) | 0.653 ± 0.021 |
| mlp | within-ρ | 0.814 ± 0.003 | 0.914 | 0.927 (mnist) | 0.724 ± 0.014 |
| rf | mapping acc | 0.846 ± 0.009 | 0.955 | 0.978 (mnist_noisy) | 0.713 ± 0.009 |
| rf | reliance ρ | 0.833 ± 0.002 | 0.968 | 0.970 (mnist_noisy) | 0.823 ± 0.007 |
| rf | within-ρ | 0.830 ± 0.003 | 0.943 | 0.960 (mnist) | 0.830 ± 0.003 |
| mtl | mapping acc | 0.848 ± 0.000 | 0.975 | 0.998 (mnist_noisy) | 0.443 ± 0.008 |
| mtl | reliance ρ | 0.861 ± 0.004 | 0.959 | 0.967 (mnist_noisy) | 0.639 ± 0.017 |
| mtl | within-ρ | 0.796 ± 0.016 | 0.906 | 0.926 (mnist) | 0.710 ± 0.002 |

## ProbeGen paper architecture vs ours (post-hoc; logp; mean ± sd over seeds)

| family | setup | runs | head | mapping | rel. ρ | within-ρ |
|---|---|---|---|---|---|---|
| colour | ours: generator + 1-layer reader | 3 | lr | 0.983 ± 0.003 | 0.860 ± 0.021 | 0.589 ± 0.015 |
| colour | ours: generator + 1-layer reader | 3 | mlp | 0.985 ± 0.003 | 0.907 ± 0.012 | 0.741 ± 0.004 |
| colour | ours: generator + 1-layer reader | 3 | rf | 0.964 ± 0.007 | 0.917 ± 0.013 | 0.792 ± 0.027 |
| colour | ours: generator + 1-layer reader | 3 | mtl | 0.987 ± 0.001 | 0.909 ± 0.014 | 0.669 ± 0.010 |
| colour | paper: probegen + 6-layer reader | 3 | lr | 0.326 ± 0.006 | 0.128 ± 0.016 | 0.076 ± 0.064 |
| colour | paper: probegen + 6-layer reader | 3 | mlp | 0.331 ± 0.004 | 0.239 ± 0.029 | 0.321 ± 0.006 |
| colour | paper: probegen + 6-layer reader | 3 | rf | 0.429 ± 0.013 | 0.483 ± 0.014 | 0.233 ± 0.031 |
| colour | paper: probegen + 6-layer reader | 3 | mtl | 0.330 ± 0.020 | 0.254 ± 0.013 | 0.306 ± 0.006 |
| colour | paper generator + 1-layer reader | 1 | lr | 0.993 | 0.882 | 0.620 |
| colour | paper generator + 1-layer reader | 1 | mlp | 0.990 | 0.923 | 0.719 |
| colour | paper generator + 1-layer reader | 1 | rf | 0.975 | 0.924 | 0.773 |
| colour | paper generator + 1-layer reader | 1 | mtl | 0.993 | 0.926 | 0.688 |
| colour | our generator + 6-layer reader | 1 | lr | 0.405 | 0.173 | 0.099 |
| colour | our generator + 6-layer reader | 1 | mlp | 0.360 | 0.207 | 0.311 |
| colour | our generator + 6-layer reader | 1 | rf | 0.490 | 0.506 | 0.215 |
| colour | our generator + 6-layer reader | 1 | mtl | 0.330 | 0.277 | 0.271 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | lr | 0.315 | 0.135 | 0.002 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | mlp | 0.360 | 0.258 | 0.333 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | rf | 0.440 | 0.451 | 0.200 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | mtl | 0.343 | 0.263 | 0.307 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | lr | 0.713 | 0.346 | 0.386 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | mlp | 0.710 | 0.403 | 0.417 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | rf | 0.667 | 0.602 | 0.324 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | mtl | 0.677 | 0.422 | 0.348 |
| colour | our generator + 6-layer reader, no early stop | 1 | lr | 0.520 | 0.178 | 0.128 |
| colour | our generator + 6-layer reader, no early stop | 1 | mlp | 0.410 | 0.242 | 0.291 |
| colour | our generator + 6-layer reader, no early stop | 1 | rf | 0.510 | 0.553 | 0.282 |
| colour | our generator + 6-layer reader, no early stop | 1 | mtl | 0.380 | 0.317 | 0.264 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | lr | 0.980 | 0.829 | 0.549 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | mlp | 0.988 | 0.875 | 0.673 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | rf | 0.953 | 0.881 | 0.707 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | mtl | 0.988 | 0.876 | 0.675 |
| lsb | ours: generator + 1-layer reader | 3 | lr | 0.848 ± 0.006 | 0.808 ± 0.027 | 0.742 ± 0.022 |
| lsb | ours: generator + 1-layer reader | 3 | mlp | 0.848 ± 0.003 | 0.865 ± 0.006 | 0.818 ± 0.013 |
| lsb | ours: generator + 1-layer reader | 3 | rf | 0.863 ± 0.003 | 0.868 ± 0.010 | 0.861 ± 0.008 |
| lsb | ours: generator + 1-layer reader | 3 | mtl | 0.847 ± 0.004 | 0.885 ± 0.002 | 0.826 ± 0.003 |
| lsb | paper: probegen + 6-layer reader | 3 | lr | 0.842 ± 0.005 | 0.731 ± 0.041 | 0.650 ± 0.045 |
| lsb | paper: probegen + 6-layer reader | 3 | mlp | 0.847 ± 0.003 | 0.822 ± 0.019 | 0.771 ± 0.027 |
| lsb | paper: probegen + 6-layer reader | 3 | rf | 0.856 ± 0.001 | 0.860 ± 0.010 | 0.851 ± 0.015 |
| lsb | paper: probegen + 6-layer reader | 3 | mtl | 0.847 ± 0.006 | 0.840 ± 0.017 | 0.795 ± 0.028 |
| lsb | paper generator + 1-layer reader | 1 | lr | 0.855 | 0.844 | 0.744 |
| lsb | paper generator + 1-layer reader | 1 | mlp | 0.850 | 0.879 | 0.803 |
| lsb | paper generator + 1-layer reader | 1 | rf | 0.868 | 0.886 | 0.875 |
| lsb | paper generator + 1-layer reader | 1 | mtl | 0.850 | 0.902 | 0.833 |
| lsb | our generator + 6-layer reader | 1 | lr | 0.848 | 0.805 | 0.734 |
| lsb | our generator + 6-layer reader | 1 | mlp | 0.848 | 0.858 | 0.793 |
| lsb | our generator + 6-layer reader | 1 | rf | 0.870 | 0.895 | 0.886 |
| lsb | our generator + 6-layer reader | 1 | mtl | 0.850 | 0.862 | 0.797 |

## Ablations (probe-init seed 0; logp; random_mix at the same k)

| family / variant | run | head | learned mapping | random_mix mapping | learned rel. ρ | random_mix rel. ρ |
|---|---|---|---|---|---|---|
| colour / direct | k=16 main | mlp | 0.588 | 0.675 | 0.222 | 0.839 |
| colour / direct | k=16 main | rf | 0.550 | 0.652 | 0.563 | 0.853 |
| colour / direct | k=64 main | mlp | 0.688 | 0.740 | 0.330 | 0.892 |
| colour / direct | k=64 main | rf | 0.632 | 0.708 | 0.620 | 0.900 |
| colour / direct | k=64 noquant | mlp | 0.685 | 0.740 | 0.377 | 0.892 |
| colour / direct | k=64 noquant | rf | 0.630 | 0.708 | 0.619 | 0.900 |
| colour / direct | k=128 main | mlp | 0.705 | 0.800 | 0.392 | 0.906 |
| colour / direct | k=128 main | rf | 0.662 | 0.750 | 0.632 | 0.896 |
| colour / generator | k=16 main | mlp | 0.963 | 0.675 | 0.875 | 0.839 |
| colour / generator | k=16 main | rf | 0.892 | 0.652 | 0.889 | 0.853 |
| colour / generator | k=64 main | mlp | 0.988 | 0.740 | 0.896 | 0.892 |
| colour / generator | k=64 main | rf | 0.960 | 0.708 | 0.902 | 0.900 |
| colour / generator | k=64 noquant | mlp | 0.990 | 0.740 | 0.908 | 0.892 |
| colour / generator | k=64 noquant | rf | 0.920 | 0.708 | 0.911 | 0.900 |
| colour / generator | k=128 main | mlp | 1.000 | 0.800 | 0.950 | 0.906 |
| colour / generator | k=128 main | rf | 1.000 | 0.750 | 0.939 | 0.896 |
| colour / probegen | k=64 main | mlp | 0.990 | 0.740 | 0.923 | 0.892 |
| colour / probegen | k=64 main | rf | 0.975 | 0.708 | 0.924 | 0.900 |
| lsb / direct | k=16 main | mlp | 0.848 | 0.935 | 0.826 | 0.916 |
| lsb / direct | k=16 main | rf | 0.843 | 0.902 | 0.834 | 0.945 |
| lsb / direct | k=64 main | mlp | 0.850 | 0.980 | 0.849 | 0.958 |
| lsb / direct | k=64 main | rf | 0.838 | 0.955 | 0.832 | 0.968 |
| lsb / direct | k=64 noquant | mlp | 0.848 | 0.980 | 0.839 | 0.958 |
| lsb / direct | k=64 noquant | rf | 0.838 | 0.955 | 0.830 | 0.968 |
| lsb / direct | k=128 main | mlp | 0.850 | 0.985 | 0.855 | 0.959 |
| lsb / direct | k=128 main | rf | 0.848 | 0.970 | 0.832 | 0.970 |
| lsb / generator | k=16 main | mlp | 0.850 | 0.935 | 0.857 | 0.916 |
| lsb / generator | k=16 main | rf | 0.868 | 0.902 | 0.885 | 0.945 |
| lsb / generator | k=64 main | mlp | 0.848 | 0.980 | 0.862 | 0.958 |
| lsb / generator | k=64 main | rf | 0.865 | 0.955 | 0.867 | 0.968 |
| lsb / generator | k=64 noquant | mlp | 0.848 | 0.980 | 0.882 | 0.958 |
| lsb / generator | k=64 noquant | rf | 0.858 | 0.955 | 0.885 | 0.968 |
| lsb / generator | k=128 main | mlp | 0.850 | 0.985 | 0.867 | 0.959 |
| lsb / generator | k=128 main | rf | 0.865 | 0.970 | 0.878 | 0.970 |
| lsb / probegen | k=64 main | mlp | 0.850 | 0.980 | 0.879 | 0.958 |
| lsb / probegen | k=64 main | rf | 0.868 | 0.955 | 0.886 | 0.968 |

## Transfer: LSB generator trained only through neural targets

| trained through | runs | cnn | mlp | resnet_linear | lr | svm | all |
|---|---|---|---|---|---|---|---|
| all differentiable kinds | 3 | 0.99 / 0.33 | 1.00 / 0.81 | 1.00 / 0.46 | 1.00 / 0.90 | 0.25 / 0.25 | 0.848 / 0.865 |
| neural kinds only | 3 | 0.98 / 0.34 | 1.00 / 0.70 | 1.00 / 0.12 | 1.00 / 0.83 | 0.25 / 0.26 | 0.847 / 0.827 |

Cells: mapping acc / reliance Spearman (mlp head, logp). Colour needs no such run: its lr / svm use HOG, so the colour main run already never trained through them.

## Learned probes by target kind (main runs, seed 0, logp, mlp head; mapping / rel. ρ)

| run | cnn | mlp | resnet_linear | lr | svm |
|---|---|---|---|---|---|
| colour_direct_k64 | 0.94 / 0.53 | 1.00 / 0.46 | 1.00 / 0.85 | 0.25 / 0.26 | 0.25 / 0.62 |
| colour_generator_k64 | 1.00 / 0.94 | 1.00 / 0.95 | 1.00 / 0.92 | 0.94 / 0.80 | 1.00 / 0.74 |
| colour_generator_k64_paperhead | 0.44 / -0.02 | 0.62 / 0.33 | 0.25 / -0.30 | 0.24 / -0.28 | 0.25 / 0.70 |
| colour_generator_k64_paperhead_nostop | 0.56 / 0.02 | 0.74 / 0.39 | 0.25 / 0.07 | 0.25 / -0.04 | 0.25 / 0.73 |
| colour_generator_k64_paperhead_nostop_nowd | 0.97 / 0.92 | 1.00 / 0.96 | 1.00 / 0.92 | 0.96 / 0.75 | 1.00 / 0.71 |
| colour_probegen_k64 | 1.00 / 0.92 | 1.00 / 0.96 | 1.00 / 0.93 | 0.95 / 0.90 | 1.00 / 0.81 |
| colour_probegen_k64_paper | 0.45 / 0.00 | 0.54 / 0.40 | 0.21 / -0.12 | 0.25 / 0.01 | 0.23 / 0.68 |
| colour_probegen_k64_paper_nostop | 0.45 / 0.03 | 0.51 / 0.39 | 0.30 / -0.09 | 0.29 / 0.09 | 0.25 / 0.64 |
| colour_probegen_k64_paper_nostop_nowd | 0.95 / 0.39 | 0.90 / 0.14 | 0.97 / 0.61 | 0.47 / 0.56 | 0.25 / 0.49 |
| lsb_direct_k64 | 1.00 / 0.19 | 1.00 / 0.69 | 1.00 / 0.66 | 1.00 / 0.87 | 0.25 / 0.37 |
| lsb_generator_k64 | 0.99 / 0.39 | 1.00 / 0.77 | 1.00 / 0.39 | 1.00 / 0.91 | 0.25 / 0.26 |
| lsb_generator_k64_neural | 0.99 / 0.44 | 1.00 / 0.85 | 1.00 / 0.42 | 1.00 / 0.85 | 0.25 / 0.09 |
| lsb_generator_k64_paperhead | 0.99 / 0.42 | 1.00 / 0.90 | 1.00 / 0.40 | 1.00 / 0.92 | 0.25 / -0.59 |
| lsb_probegen_k64 | 1.00 / 0.57 | 1.00 / 0.88 | 1.00 / 0.58 | 1.00 / 0.90 | 0.25 / -0.47 |
| lsb_probegen_k64_paper | 0.97 / 0.13 | 1.00 / 0.81 | 1.00 / 0.35 | 1.00 / 0.86 | 0.25 / -0.36 |
