# Learned probes: all runs (eval_s16-19)

38 runs. Mapping chance = 0.25. Heads use the fixed hyperparameters from results/final/chosen_hparams.json, fitted on seeds 0-15 (all 5 model kinds) and scored on the evaluation seeds of `eval_s16-19`. For eval_s16-19 these seeds also chose the stopping epoch, so learned probes are slightly favoured there; the clean test is eval_s20-23.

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
| lr | mapping acc | 0.989 ± 0.001 | 0.667 | 0.723 (mnist) | 0.827 ± 0.051 |
| lr | reliance ρ | 0.860 ± 0.005 | 0.851 | 0.867 (mnist) | 0.789 ± 0.028 |
| lr | within-ρ | 0.663 ± 0.015 | 0.666 | 0.674 (mnist) | 0.574 ± 0.106 |
| mlp | mapping acc | 0.988 ± 0.001 | 0.807 | 0.853 (mnist) | 0.868 ± 0.038 |
| mlp | reliance ρ | 0.907 ± 0.012 | 0.883 | 0.906 (mnist) | 0.828 ± 0.029 |
| mlp | within-ρ | 0.789 ± 0.006 | 0.756 | 0.775 (mnist) | 0.676 ± 0.036 |
| rf | mapping acc | 0.966 ± 0.015 | 0.755 | 0.755 (mnist) | 0.895 ± 0.026 |
| rf | reliance ρ | 0.925 ± 0.013 | 0.902 | 0.907 (mnist) | 0.864 ± 0.021 |
| rf | within-ρ | 0.837 ± 0.013 | 0.787 | 0.770 (mnist) | 0.729 ± 0.029 |
| mtl | mapping acc | 0.988 ± 0.001 | 0.790 | 0.830 (mnist) | 0.870 ± 0.043 |
| mtl | reliance ρ | 0.926 ± 0.007 | 0.898 | 0.917 (mnist) | 0.814 ± 0.034 |
| mtl | within-ρ | 0.759 ± 0.035 | 0.705 | 0.713 (mnist) | 0.581 ± 0.036 |

**colour / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.673 ± 0.019 | 0.667 | 0.723 (mnist) | 0.319 ± 0.021 |
| lr | reliance ρ | 0.308 ± 0.070 | 0.851 | 0.867 (mnist) | 0.117 ± 0.039 |
| lr | within-ρ | 0.231 ± 0.097 | 0.666 | 0.674 (mnist) | -0.084 ± 0.054 |
| mlp | mapping acc | 0.638 ± 0.044 | 0.807 | 0.853 (mnist) | 0.347 ± 0.019 |
| mlp | reliance ρ | 0.365 ± 0.094 | 0.883 | 0.906 (mnist) | 0.173 ± 0.049 |
| mlp | within-ρ | 0.297 ± 0.028 | 0.756 | 0.775 (mnist) | 0.032 ± 0.048 |
| rf | mapping acc | 0.576 ± 0.057 | 0.755 | 0.755 (mnist) | 0.444 ± 0.028 |
| rf | reliance ρ | 0.626 ± 0.027 | 0.902 | 0.907 (mnist) | 0.431 ± 0.046 |
| rf | within-ρ | 0.394 ± 0.014 | 0.787 | 0.770 (mnist) | 0.295 ± 0.015 |
| mtl | mapping acc | 0.612 ± 0.087 | 0.790 | 0.830 (mnist) | 0.338 ± 0.038 |
| mtl | reliance ρ | 0.482 ± 0.043 | 0.898 | 0.917 (mnist) | 0.334 ± 0.011 |
| mtl | within-ρ | 0.357 ± 0.025 | 0.705 | 0.713 (mnist) | 0.316 ± 0.015 |

**lsb / generator** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.850 ± 0.003 | 0.960 | 0.993 (mnist_noisy) | 0.441 ± 0.030 |
| lr | reliance ρ | 0.771 ± 0.019 | 0.882 | 0.893 (mnist_noisy) | 0.643 ± 0.021 |
| lr | within-ρ | 0.698 ± 0.015 | 0.784 | 0.807 (mnist) | 0.734 ± 0.022 |
| mlp | mapping acc | 0.851 ± 0.001 | 0.988 | 0.990 (mnist_noisy) | 0.474 ± 0.022 |
| mlp | reliance ρ | 0.835 ± 0.025 | 0.927 | 0.934 (mnist_noisy) | 0.697 ± 0.021 |
| mlp | within-ρ | 0.770 ± 0.008 | 0.837 | 0.873 (mnist) | 0.810 ± 0.014 |
| rf | mapping acc | 0.843 ± 0.005 | 0.958 | 0.985 (mnist_noisy) | 0.662 ± 0.023 |
| rf | reliance ρ | 0.889 ± 0.007 | 0.952 | 0.942 (mnist_noisy) | 0.844 ± 0.020 |
| rf | within-ρ | 0.867 ± 0.006 | 0.916 | 0.913 (mnist) | 0.830 ± 0.009 |
| mtl | mapping acc | 0.849 ± 0.001 | 0.975 | 0.995 (mnist_noisy) | 0.468 ± 0.043 |
| mtl | reliance ρ | 0.846 ± 0.013 | 0.912 | 0.929 (mnist_noisy) | 0.705 ± 0.040 |
| mtl | within-ρ | 0.784 ± 0.005 | 0.826 | 0.820 (mnist) | 0.804 ± 0.013 |

**lsb / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.842 ± 0.005 | 0.960 | 0.993 (mnist_noisy) | 0.395 ± 0.020 |
| lr | reliance ρ | 0.740 ± 0.020 | 0.882 | 0.893 (mnist_noisy) | 0.613 ± 0.018 |
| lr | within-ρ | 0.653 ± 0.013 | 0.784 | 0.807 (mnist) | 0.722 ± 0.024 |
| mlp | mapping acc | 0.839 ± 0.007 | 0.988 | 0.990 (mnist_noisy) | 0.392 ± 0.006 |
| mlp | reliance ρ | 0.813 ± 0.006 | 0.927 | 0.934 (mnist_noisy) | 0.665 ± 0.020 |
| mlp | within-ρ | 0.752 ± 0.011 | 0.837 | 0.873 (mnist) | 0.771 ± 0.012 |
| rf | mapping acc | 0.837 ± 0.006 | 0.958 | 0.985 (mnist_noisy) | 0.601 ± 0.004 |
| rf | reliance ρ | 0.859 ± 0.004 | 0.952 | 0.942 (mnist_noisy) | 0.793 ± 0.001 |
| rf | within-ρ | 0.843 ± 0.004 | 0.916 | 0.913 (mnist) | 0.799 ± 0.015 |
| mtl | mapping acc | 0.842 ± 0.006 | 0.975 | 0.995 (mnist_noisy) | 0.398 ± 0.015 |
| mtl | reliance ρ | 0.798 ± 0.014 | 0.912 | 0.929 (mnist_noisy) | 0.654 ± 0.010 |
| mtl | within-ρ | 0.743 ± 0.010 | 0.826 | 0.820 (mnist) | 0.757 ± 0.016 |

## ProbeGen paper architecture vs ours (post-hoc; logp; mean ± sd over seeds)

| family | setup | runs | head | mapping | rel. ρ | within-ρ |
|---|---|---|---|---|---|---|
| colour | ours: generator + 1-layer reader | 3 | lr | 0.989 ± 0.001 | 0.860 ± 0.005 | 0.663 ± 0.015 |
| colour | ours: generator + 1-layer reader | 3 | mlp | 0.988 ± 0.001 | 0.907 ± 0.012 | 0.789 ± 0.006 |
| colour | ours: generator + 1-layer reader | 3 | rf | 0.966 ± 0.015 | 0.925 ± 0.013 | 0.837 ± 0.013 |
| colour | ours: generator + 1-layer reader | 3 | mtl | 0.988 ± 0.001 | 0.926 ± 0.007 | 0.759 ± 0.035 |
| colour | paper: probegen + 6-layer reader | 3 | lr | 0.292 ± 0.019 | 0.005 ± 0.022 | 0.017 ± 0.007 |
| colour | paper: probegen + 6-layer reader | 3 | mlp | 0.330 ± 0.025 | 0.067 ± 0.038 | 0.136 ± 0.037 |
| colour | paper: probegen + 6-layer reader | 3 | rf | 0.413 ± 0.035 | 0.508 ± 0.036 | 0.384 ± 0.049 |
| colour | paper: probegen + 6-layer reader | 3 | mtl | 0.342 ± 0.018 | 0.078 ± 0.078 | 0.197 ± 0.089 |
| colour | paper generator + 1-layer reader | 1 | lr | 0.995 | 0.886 | 0.718 |
| colour | paper generator + 1-layer reader | 1 | mlp | 0.995 | 0.933 | 0.814 |
| colour | paper generator + 1-layer reader | 1 | rf | 0.975 | 0.942 | 0.844 |
| colour | paper generator + 1-layer reader | 1 | mtl | 0.993 | 0.944 | 0.820 |
| colour | our generator + 6-layer reader | 1 | lr | 0.338 | 0.006 | 0.021 |
| colour | our generator + 6-layer reader | 1 | mlp | 0.307 | 0.064 | 0.104 |
| colour | our generator + 6-layer reader | 1 | rf | 0.440 | 0.483 | 0.403 |
| colour | our generator + 6-layer reader | 1 | mtl | 0.320 | 0.129 | 0.248 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | lr | 0.278 | 0.040 | 0.029 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | mlp | 0.345 | 0.083 | 0.169 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | rf | 0.450 | 0.525 | 0.423 |
| colour | paper: probegen + 6-layer reader, no early stop | 1 | mtl | 0.333 | 0.171 | 0.299 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | lr | 0.693 | 0.268 | 0.259 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | mlp | 0.677 | 0.324 | 0.277 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | rf | 0.705 | 0.577 | 0.405 |
| colour | paper: probegen + 6-layer reader, no early stop, no wd | 1 | mtl | 0.675 | 0.412 | 0.327 |
| colour | our generator + 6-layer reader, no early stop | 1 | lr | 0.450 | 0.071 | -0.031 |
| colour | our generator + 6-layer reader, no early stop | 1 | mlp | 0.352 | 0.111 | 0.187 |
| colour | our generator + 6-layer reader, no early stop | 1 | rf | 0.427 | 0.551 | 0.390 |
| colour | our generator + 6-layer reader, no early stop | 1 | mtl | 0.320 | 0.229 | 0.327 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | lr | 0.988 | 0.824 | 0.649 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | mlp | 0.985 | 0.886 | 0.753 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | rf | 0.968 | 0.899 | 0.756 |
| colour | our generator + 6-layer reader, no early stop, no wd | 1 | mtl | 0.990 | 0.873 | 0.729 |
| lsb | ours: generator + 1-layer reader | 3 | lr | 0.850 ± 0.003 | 0.771 ± 0.019 | 0.698 ± 0.015 |
| lsb | ours: generator + 1-layer reader | 3 | mlp | 0.851 ± 0.001 | 0.835 ± 0.025 | 0.770 ± 0.008 |
| lsb | ours: generator + 1-layer reader | 3 | rf | 0.843 ± 0.005 | 0.889 ± 0.007 | 0.867 ± 0.006 |
| lsb | ours: generator + 1-layer reader | 3 | mtl | 0.849 ± 0.001 | 0.846 ± 0.013 | 0.784 ± 0.005 |
| lsb | paper: probegen + 6-layer reader | 3 | lr | 0.839 ± 0.008 | 0.701 ± 0.021 | 0.634 ± 0.016 |
| lsb | paper: probegen + 6-layer reader | 3 | mlp | 0.847 ± 0.001 | 0.789 ± 0.024 | 0.726 ± 0.028 |
| lsb | paper: probegen + 6-layer reader | 3 | rf | 0.830 ± 0.007 | 0.887 ± 0.011 | 0.859 ± 0.004 |
| lsb | paper: probegen + 6-layer reader | 3 | mtl | 0.845 ± 0.003 | 0.792 ± 0.046 | 0.735 ± 0.041 |
| lsb | paper generator + 1-layer reader | 1 | lr | 0.850 | 0.788 | 0.677 |
| lsb | paper generator + 1-layer reader | 1 | mlp | 0.850 | 0.839 | 0.752 |
| lsb | paper generator + 1-layer reader | 1 | rf | 0.833 | 0.899 | 0.868 |
| lsb | paper generator + 1-layer reader | 1 | mtl | 0.848 | 0.867 | 0.772 |
| lsb | our generator + 6-layer reader | 1 | lr | 0.853 | 0.758 | 0.680 |
| lsb | our generator + 6-layer reader | 1 | mlp | 0.850 | 0.828 | 0.770 |
| lsb | our generator + 6-layer reader | 1 | rf | 0.838 | 0.902 | 0.883 |
| lsb | our generator + 6-layer reader | 1 | mtl | 0.850 | 0.808 | 0.784 |

## Ablations (probe-init seed 0; logp; random_mix at the same k)

| family / variant | run | head | learned mapping | random_mix mapping | learned rel. ρ | random_mix rel. ρ |
|---|---|---|---|---|---|---|
| colour / direct | k=16 main | mlp | 0.515 | 0.715 | 0.082 | 0.815 |
| colour / direct | k=16 main | rf | 0.490 | 0.660 | 0.600 | 0.876 |
| colour / direct | k=64 main | mlp | 0.660 | 0.807 | 0.419 | 0.883 |
| colour / direct | k=64 main | rf | 0.613 | 0.755 | 0.653 | 0.902 |
| colour / direct | k=64 noquant | mlp | 0.657 | 0.807 | 0.433 | 0.883 |
| colour / direct | k=64 noquant | rf | 0.610 | 0.755 | 0.656 | 0.902 |
| colour / direct | k=128 main | mlp | 0.682 | 0.830 | 0.424 | 0.901 |
| colour / direct | k=128 main | rf | 0.630 | 0.790 | 0.657 | 0.912 |
| colour / generator | k=16 main | mlp | 0.970 | 0.715 | 0.827 | 0.815 |
| colour / generator | k=16 main | rf | 0.932 | 0.660 | 0.896 | 0.876 |
| colour / generator | k=64 main | mlp | 0.990 | 0.807 | 0.893 | 0.883 |
| colour / generator | k=64 main | rf | 0.955 | 0.755 | 0.912 | 0.902 |
| colour / generator | k=64 noquant | mlp | 0.993 | 0.807 | 0.885 | 0.883 |
| colour / generator | k=64 noquant | rf | 0.968 | 0.755 | 0.924 | 0.902 |
| colour / generator | k=128 main | mlp | 0.998 | 0.830 | 0.956 | 0.901 |
| colour / generator | k=128 main | rf | 0.998 | 0.790 | 0.948 | 0.912 |
| colour / probegen | k=64 main | mlp | 0.995 | 0.807 | 0.933 | 0.883 |
| colour / probegen | k=64 main | rf | 0.975 | 0.755 | 0.942 | 0.902 |
| lsb / direct | k=16 main | mlp | 0.845 | 0.925 | 0.780 | 0.874 |
| lsb / direct | k=16 main | rf | 0.828 | 0.873 | 0.853 | 0.930 |
| lsb / direct | k=64 main | mlp | 0.835 | 0.988 | 0.817 | 0.927 |
| lsb / direct | k=64 main | rf | 0.830 | 0.958 | 0.861 | 0.952 |
| lsb / direct | k=64 noquant | mlp | 0.835 | 0.988 | 0.796 | 0.927 |
| lsb / direct | k=64 noquant | rf | 0.828 | 0.958 | 0.859 | 0.952 |
| lsb / direct | k=128 main | mlp | 0.845 | 0.978 | 0.804 | 0.934 |
| lsb / direct | k=128 main | rf | 0.830 | 0.958 | 0.859 | 0.955 |
| lsb / generator | k=16 main | mlp | 0.850 | 0.925 | 0.827 | 0.874 |
| lsb / generator | k=16 main | rf | 0.840 | 0.873 | 0.896 | 0.930 |
| lsb / generator | k=64 main | mlp | 0.850 | 0.988 | 0.816 | 0.927 |
| lsb / generator | k=64 main | rf | 0.843 | 0.958 | 0.887 | 0.952 |
| lsb / generator | k=64 noquant | mlp | 0.850 | 0.988 | 0.859 | 0.927 |
| lsb / generator | k=64 noquant | rf | 0.833 | 0.958 | 0.896 | 0.952 |
| lsb / generator | k=128 main | mlp | 0.850 | 0.978 | 0.845 | 0.934 |
| lsb / generator | k=128 main | rf | 0.843 | 0.958 | 0.891 | 0.955 |
| lsb / probegen | k=64 main | mlp | 0.850 | 0.988 | 0.839 | 0.927 |
| lsb / probegen | k=64 main | rf | 0.833 | 0.958 | 0.899 | 0.952 |

## Learned probes by target kind (main runs, seed 0, logp, mlp head; mapping / rel. ρ)

| run | cnn | mlp | resnet_linear | lr | svm |
|---|---|---|---|---|---|
| colour_direct_k64 | 0.86 / 0.52 | 0.95 / 0.37 | 0.99 / 0.86 | 0.25 / 0.21 | 0.25 / 0.53 |
| colour_generator_k64 | 1.00 / 0.89 | 1.00 / 0.96 | 1.00 / 0.95 | 0.95 / 0.73 | 1.00 / 0.97 |
| colour_generator_k64_paperhead | 0.29 / -0.09 | 0.53 / -0.08 | 0.25 / -0.08 | 0.23 / -0.03 | 0.25 / 0.53 |
| colour_generator_k64_paperhead_nostop | 0.38 / -0.08 | 0.62 / 0.01 | 0.26 / 0.10 | 0.25 / 0.18 | 0.25 / 0.57 |
| colour_generator_k64_paperhead_nostop_nowd | 0.99 / 0.87 | 1.00 / 0.95 | 0.99 / 0.91 | 0.95 / 0.78 | 1.00 / 0.94 |
| colour_probegen_k64 | 1.00 / 0.88 | 1.00 / 0.95 | 1.00 / 0.93 | 0.97 / 0.88 | 1.00 / 0.97 |
| colour_probegen_k64_paper | 0.35 / -0.04 | 0.46 / -0.11 | 0.30 / -0.15 | 0.30 / 0.23 | 0.24 / 0.50 |
| colour_probegen_k64_paper_nostop | 0.39 / -0.01 | 0.45 / -0.14 | 0.36 / -0.16 | 0.28 / 0.25 | 0.25 / 0.50 |
| colour_probegen_k64_paper_nostop_nowd | 0.85 / 0.38 | 0.95 / -0.07 | 1.00 / 0.72 | 0.34 / 0.41 | 0.25 / 0.39 |
| lsb_direct_k64 | 0.93 / 0.21 | 1.00 / 0.61 | 1.00 / 0.13 | 1.00 / 0.85 | 0.25 / 0.35 |
| lsb_generator_k64 | 1.00 / 0.40 | 1.00 / 0.65 | 1.00 / -0.11 | 1.00 / 0.88 | 0.25 / 0.44 |
| lsb_generator_k64_paperhead | 1.00 / 0.37 | 1.00 / 0.81 | 1.00 / -0.00 | 1.00 / 0.88 | 0.25 / -0.63 |
| lsb_probegen_k64 | 1.00 / 0.67 | 1.00 / 0.81 | 1.00 / 0.28 | 1.00 / 0.86 | 0.25 / -0.65 |
| lsb_probegen_k64_paper | 0.99 / 0.45 | 1.00 / 0.73 | 1.00 / 0.04 | 1.00 / 0.83 | 0.25 / -0.59 |
