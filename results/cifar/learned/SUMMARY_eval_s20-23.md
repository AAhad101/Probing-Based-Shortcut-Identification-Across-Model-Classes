# Learned probes: all runs (eval_s20-23)

15 runs. Mapping chance = 0.25. Heads use the fixed hyperparameters from results/cifar/final/chosen_hparams.json, fitted on CIFAR dev seeds 0-7 (all 5 model kinds) and scored on the evaluation seeds of `eval_s20-23`. For eval_s16-19 these seeds also chose the stopping epoch, so learned probes are slightly favoured there; the clean test is eval_s20-23.

## Runs

| run | best epoch | validation score |
|---|---|---|
| colour_direct_k64 | 0 | 0.547 |
| colour_direct_k64_seed1 | 0 | 0.584 |
| colour_direct_k64_seed2 | 27 | 0.619 |
| colour_generator_k64 | 36 | 0.874 |
| colour_generator_k64_seed1 | 34 | 0.895 |
| colour_generator_k64_seed2 | 28 | 0.856 |
| lsb_direct_k64 | 6 | 0.772 |
| lsb_direct_k64_seed1 | 17 | 0.756 |
| lsb_direct_k64_seed2 | 26 | 0.774 |
| lsb_generator_k64 | 30 | 0.859 |
| lsb_generator_k64_neural | 14 | 0.765 |
| lsb_generator_k64_neural_seed1 | 25 | 0.763 |
| lsb_generator_k64_neural_seed2 | 11 | 0.736 |
| lsb_generator_k64_seed1 | 23 | 0.829 |
| lsb_generator_k64_seed2 | 35 | 0.855 |

## Main runs: learned vs random probes (logp descriptor)

**colour / generator** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.976 ± 0.006 | 0.695 | 0.877 (smooth) | 0.678 ± 0.059 |
| lr | reliance ρ | 0.814 ± 0.009 | 0.786 | 0.847 (mnist) | 0.689 ± 0.028 |
| lr | within-ρ | 0.687 ± 0.022 | 0.737 | 0.815 (noise) | 0.496 ± 0.034 |
| mlp | mapping acc | 0.982 ± 0.009 | 0.825 | 0.902 (smooth) | 0.763 ± 0.046 |
| mlp | reliance ρ | 0.848 ± 0.040 | 0.901 | 0.898 (mnist_noisy) | 0.755 ± 0.028 |
| mlp | within-ρ | 0.609 ± 0.040 | 0.756 | 0.689 (mnist_noisy) | 0.536 ± 0.052 |
| rf | mapping acc | 0.952 ± 0.015 | 0.748 | 0.835 (smooth) | 0.747 ± 0.032 |
| rf | reliance ρ | 0.887 ± 0.006 | 0.897 | 0.903 (mnist) | 0.790 ± 0.020 |
| rf | within-ρ | 0.681 ± 0.039 | 0.753 | 0.797 (mnist_noisy) | 0.548 ± 0.082 |
| mtl | mapping acc | 0.979 ± 0.005 | 0.818 | 0.902 (smooth) | 0.760 ± 0.057 |
| mtl | reliance ρ | 0.875 ± 0.020 | 0.889 | 0.898 (smooth) | 0.767 ± 0.045 |
| mtl | within-ρ | 0.596 ± 0.048 | 0.591 | 0.619 (smooth) | 0.508 ± 0.056 |

**colour / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.608 ± 0.046 | 0.695 | 0.877 (smooth) | 0.347 ± 0.026 |
| lr | reliance ρ | 0.575 ± 0.100 | 0.786 | 0.847 (mnist) | 0.309 ± 0.045 |
| lr | within-ρ | 0.814 ± 0.041 | 0.737 | 0.815 (noise) | 0.547 ± 0.049 |
| mlp | mapping acc | 0.633 ± 0.014 | 0.825 | 0.902 (smooth) | 0.439 ± 0.015 |
| mlp | reliance ρ | 0.770 ± 0.050 | 0.901 | 0.898 (mnist_noisy) | 0.572 ± 0.064 |
| mlp | within-ρ | 0.541 ± 0.130 | 0.756 | 0.689 (mnist_noisy) | 0.380 ± 0.044 |
| rf | mapping acc | 0.557 ± 0.015 | 0.748 | 0.835 (smooth) | 0.423 ± 0.031 |
| rf | reliance ρ | 0.817 ± 0.023 | 0.897 | 0.903 (mnist) | 0.681 ± 0.058 |
| rf | within-ρ | 0.579 ± 0.042 | 0.753 | 0.797 (mnist_noisy) | 0.542 ± 0.033 |
| mtl | mapping acc | 0.624 ± 0.018 | 0.818 | 0.902 (smooth) | 0.440 ± 0.033 |
| mtl | reliance ρ | 0.785 ± 0.015 | 0.889 | 0.898 (smooth) | 0.625 ± 0.040 |
| mtl | within-ρ | 0.454 ± 0.063 | 0.591 | 0.619 (smooth) | 0.342 ± 0.009 |

**lsb / generator** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.868 ± 0.016 | 0.632 | 0.725 (smooth) | 0.698 ± 0.017 |
| lr | reliance ρ | 0.817 ± 0.056 | 0.859 | 0.860 (mnist_noisy) | 0.748 ± 0.018 |
| lr | within-ρ | 0.747 ± 0.071 | 0.800 | 0.830 (mnist) | 0.665 ± 0.023 |
| mlp | mapping acc | 0.864 ± 0.004 | 0.662 | 0.748 (mnist_noisy) | 0.748 ± 0.018 |
| mlp | reliance ρ | 0.802 ± 0.029 | 0.878 | 0.903 (mnist_noisy) | 0.840 ± 0.045 |
| mlp | within-ρ | 0.780 ± 0.030 | 0.851 | 0.881 (mnist_noisy) | 0.819 ± 0.047 |
| rf | mapping acc | 0.847 ± 0.019 | 0.762 | 0.777 (smooth) | 0.751 ± 0.034 |
| rf | reliance ρ | 0.883 ± 0.018 | 0.876 | 0.910 (noise) | 0.900 ± 0.018 |
| rf | within-ρ | 0.866 ± 0.022 | 0.861 | 0.903 (noise) | 0.884 ± 0.021 |
| mtl | mapping acc | 0.870 ± 0.014 | 0.677 | 0.705 (mnist_noisy) | 0.748 ± 0.023 |
| mtl | reliance ρ | 0.802 ± 0.021 | 0.886 | 0.890 (mnist_noisy) | 0.832 ± 0.036 |
| mtl | within-ρ | 0.778 ± 0.027 | 0.863 | 0.864 (mnist_noisy) | 0.806 ± 0.042 |

**lsb / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.739 ± 0.017 | 0.632 | 0.725 (smooth) | 0.547 ± 0.008 |
| lr | reliance ρ | 0.776 ± 0.007 | 0.859 | 0.860 (mnist_noisy) | 0.758 ± 0.003 |
| lr | within-ρ | 0.683 ± 0.009 | 0.800 | 0.830 (mnist) | 0.764 ± 0.011 |
| mlp | mapping acc | 0.708 ± 0.021 | 0.662 | 0.748 (mnist_noisy) | 0.572 ± 0.013 |
| mlp | reliance ρ | 0.822 ± 0.013 | 0.878 | 0.903 (mnist_noisy) | 0.842 ± 0.016 |
| mlp | within-ρ | 0.800 ± 0.012 | 0.851 | 0.881 (mnist_noisy) | 0.862 ± 0.012 |
| rf | mapping acc | 0.752 ± 0.010 | 0.762 | 0.777 (smooth) | 0.604 ± 0.034 |
| rf | reliance ρ | 0.929 ± 0.006 | 0.876 | 0.910 (noise) | 0.925 ± 0.004 |
| rf | within-ρ | 0.926 ± 0.005 | 0.861 | 0.903 (noise) | 0.920 ± 0.007 |
| mtl | mapping acc | 0.676 ± 0.005 | 0.677 | 0.705 (mnist_noisy) | 0.555 ± 0.010 |
| mtl | reliance ρ | 0.785 ± 0.004 | 0.886 | 0.890 (mnist_noisy) | 0.806 ± 0.018 |
| mtl | within-ρ | 0.762 ± 0.005 | 0.863 | 0.864 (mnist_noisy) | 0.802 ± 0.021 |

## ProbeGen paper architecture vs ours (post-hoc; logp; mean ± sd over seeds)

## Ablations (probe-init seed 0; logp; random_mix at the same k)

| family / variant | run | head | learned mapping | random_mix mapping | learned rel. ρ | random_mix rel. ρ |
|---|---|---|---|---|---|---|
| colour / direct | k=64 main | mlp | 0.620 | 0.825 | 0.827 | 0.901 |
| colour / direct | k=64 main | rf | 0.540 | 0.748 | 0.800 | 0.897 |
| colour / generator | k=64 main | mlp | 0.975 | 0.825 | 0.805 | 0.901 |
| colour / generator | k=64 main | rf | 0.935 | 0.748 | 0.881 | 0.897 |
| lsb / direct | k=64 main | mlp | 0.730 | 0.662 | 0.828 | 0.878 |
| lsb / direct | k=64 main | rf | 0.740 | 0.762 | 0.924 | 0.876 |
| lsb / generator | k=64 main | mlp | 0.865 | 0.662 | 0.777 | 0.878 |
| lsb / generator | k=64 main | rf | 0.848 | 0.762 | 0.875 | 0.876 |

## Transfer: LSB generator trained only through neural targets

| trained through | runs | cnn | mlp | resnet_linear | lr | svm | all |
|---|---|---|---|---|---|---|---|
| all differentiable kinds | 3 | 0.79 / 0.48 | 1.00 / 0.97 | 0.59 / 0.16 | 1.00 / 0.86 | 0.95 / 0.80 | 0.864 / 0.802 |
| neural kinds only | 3 | 0.86 / 0.56 | 1.00 / 0.95 | 0.44 / -0.01 | 1.00 / 0.86 | 0.55 / 0.25 | 0.772 / 0.791 |

Cells: mapping acc / reliance Spearman (mlp head, logp). Colour needs no such run: its lr / svm use HOG, so the colour main run already never trained through them.

## Learned probes by target kind (main runs, seed 0, logp, mlp head; mapping / rel. ρ)

| run | cnn | mlp | resnet_linear | lr | svm |
|---|---|---|---|---|---|
| colour_direct_k64 | 0.39 / 0.81 | 0.54 / 0.82 | 0.89 / 0.83 | 0.51 / 0.77 | 0.78 / 0.87 |
| colour_generator_k64 | 0.94 / 0.89 | 0.99 / 0.95 | 1.00 / 0.93 | 0.99 / 0.80 | 0.96 / 0.65 |
| lsb_direct_k64 | 0.74 / 0.71 | 1.00 / 0.93 | 0.40 / 0.22 | 1.00 / 0.83 | 0.51 / -0.65 |
| lsb_generator_k64 | 0.79 / 0.35 | 1.00 / 0.97 | 0.57 / 0.21 | 1.00 / 0.86 | 0.96 / 0.74 |
| lsb_generator_k64_neural | 0.89 / 0.38 | 1.00 / 0.95 | 0.50 / -0.18 | 1.00 / 0.85 | 0.49 / -0.58 |
