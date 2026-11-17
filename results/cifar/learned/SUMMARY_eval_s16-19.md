# Learned probes: all runs (eval_s16-19)

15 runs. Mapping chance = 0.25. Heads use the fixed hyperparameters from results/cifar/final/chosen_hparams.json, fitted on CIFAR dev seeds 0-7 (all 5 model kinds) and scored on the evaluation seeds of `eval_s16-19`. For eval_s16-19 these seeds also chose the stopping epoch, so learned probes are slightly favoured there; the clean test is eval_s20-23.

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
| lr | mapping acc | 0.973 ± 0.004 | 0.838 | 0.948 (smooth) | 0.740 ± 0.061 |
| lr | reliance ρ | 0.839 ± 0.007 | 0.804 | 0.848 (mnist) | 0.720 ± 0.025 |
| lr | within-ρ | 0.687 ± 0.007 | 0.746 | 0.860 (noise) | 0.478 ± 0.127 |
| mlp | mapping acc | 0.979 ± 0.008 | 0.858 | 0.948 (smooth) | 0.818 ± 0.028 |
| mlp | reliance ρ | 0.898 ± 0.021 | 0.912 | 0.917 (mnist) | 0.812 ± 0.009 |
| mlp | within-ρ | 0.699 ± 0.032 | 0.762 | 0.778 (mnist_noisy) | 0.533 ± 0.075 |
| rf | mapping acc | 0.969 ± 0.012 | 0.820 | 0.868 (smooth) | 0.786 ± 0.029 |
| rf | reliance ρ | 0.901 ± 0.011 | 0.910 | 0.925 (mnist) | 0.837 ± 0.013 |
| rf | within-ρ | 0.688 ± 0.014 | 0.815 | 0.846 (mnist) | 0.568 ± 0.011 |
| mtl | mapping acc | 0.980 ± 0.000 | 0.887 | 0.960 (smooth) | 0.816 ± 0.034 |
| mtl | reliance ρ | 0.908 ± 0.013 | 0.904 | 0.905 (mnist) | 0.824 ± 0.000 |
| mtl | within-ρ | 0.705 ± 0.004 | 0.598 | 0.686 (smooth) | 0.499 ± 0.037 |

**colour / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.708 ± 0.015 | 0.838 | 0.948 (smooth) | 0.443 ± 0.014 |
| lr | reliance ρ | 0.628 ± 0.075 | 0.804 | 0.848 (mnist) | 0.394 ± 0.055 |
| lr | within-ρ | 0.817 ± 0.065 | 0.746 | 0.860 (noise) | 0.695 ± 0.047 |
| mlp | mapping acc | 0.711 ± 0.012 | 0.858 | 0.948 (smooth) | 0.498 ± 0.010 |
| mlp | reliance ρ | 0.809 ± 0.006 | 0.912 | 0.917 (mnist) | 0.616 ± 0.043 |
| mlp | within-ρ | 0.582 ± 0.175 | 0.762 | 0.778 (mnist_noisy) | 0.515 ± 0.033 |
| rf | mapping acc | 0.615 ± 0.022 | 0.820 | 0.868 (smooth) | 0.403 ± 0.019 |
| rf | reliance ρ | 0.845 ± 0.028 | 0.910 | 0.925 (mnist) | 0.777 ± 0.028 |
| rf | within-ρ | 0.619 ± 0.036 | 0.815 | 0.846 (mnist) | 0.620 ± 0.022 |
| mtl | mapping acc | 0.706 ± 0.004 | 0.887 | 0.960 (smooth) | 0.492 ± 0.008 |
| mtl | reliance ρ | 0.845 ± 0.015 | 0.904 | 0.905 (mnist) | 0.666 ± 0.016 |
| mtl | within-ρ | 0.611 ± 0.045 | 0.598 | 0.686 (smooth) | 0.405 ± 0.042 |

**lsb / generator** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.858 ± 0.008 | 0.650 | 0.708 (smooth) | 0.672 ± 0.019 |
| lr | reliance ρ | 0.866 ± 0.035 | 0.870 | 0.857 (mnist_noisy) | 0.815 ± 0.003 |
| lr | within-ρ | 0.830 ± 0.041 | 0.813 | 0.816 (mnist_noisy) | 0.768 ± 0.010 |
| mlp | mapping acc | 0.866 ± 0.017 | 0.677 | 0.725 (mnist_noisy) | 0.698 ± 0.011 |
| mlp | reliance ρ | 0.793 ± 0.021 | 0.906 | 0.891 (mnist_noisy) | 0.858 ± 0.020 |
| mlp | within-ρ | 0.791 ± 0.024 | 0.873 | 0.859 (mnist_noisy) | 0.853 ± 0.021 |
| rf | mapping acc | 0.856 ± 0.027 | 0.748 | 0.757 (smooth) | 0.702 ± 0.030 |
| rf | reliance ρ | 0.903 ± 0.018 | 0.934 | 0.911 (smooth) | 0.910 ± 0.009 |
| rf | within-ρ | 0.891 ± 0.025 | 0.916 | 0.889 (smooth) | 0.904 ± 0.008 |
| mtl | mapping acc | 0.860 ± 0.000 | 0.743 | 0.718 (mnist_noisy) | 0.709 ± 0.003 |
| mtl | reliance ρ | 0.789 ± 0.009 | 0.901 | 0.887 (mnist_noisy) | 0.856 ± 0.019 |
| mtl | within-ρ | 0.785 ± 0.014 | 0.878 | 0.863 (mnist_noisy) | 0.851 ± 0.024 |

**lsb / direct** — k = 64, 3 probe-init seed(s); random sets are identical across seeds

| head | metric | learned | random_mix | best random type | learned, entropy control |
|---|---|---|---|---|---|
| lr | mapping acc | 0.672 ± 0.013 | 0.650 | 0.708 (smooth) | 0.497 ± 0.010 |
| lr | reliance ρ | 0.852 ± 0.004 | 0.870 | 0.857 (mnist_noisy) | 0.799 ± 0.002 |
| lr | within-ρ | 0.797 ± 0.003 | 0.813 | 0.816 (mnist_noisy) | 0.822 ± 0.015 |
| mlp | mapping acc | 0.647 ± 0.013 | 0.677 | 0.725 (mnist_noisy) | 0.516 ± 0.018 |
| mlp | reliance ρ | 0.846 ± 0.026 | 0.906 | 0.891 (mnist_noisy) | 0.842 ± 0.008 |
| mlp | within-ρ | 0.841 ± 0.019 | 0.873 | 0.859 (mnist_noisy) | 0.872 ± 0.015 |
| rf | mapping acc | 0.698 ± 0.024 | 0.748 | 0.757 (smooth) | 0.576 ± 0.032 |
| rf | reliance ρ | 0.896 ± 0.004 | 0.934 | 0.911 (smooth) | 0.898 ± 0.006 |
| rf | within-ρ | 0.883 ± 0.004 | 0.916 | 0.889 (smooth) | 0.893 ± 0.006 |
| mtl | mapping acc | 0.636 ± 0.019 | 0.743 | 0.718 (mnist_noisy) | 0.517 ± 0.009 |
| mtl | reliance ρ | 0.792 ± 0.019 | 0.901 | 0.887 (mnist_noisy) | 0.839 ± 0.008 |
| mtl | within-ρ | 0.781 ± 0.017 | 0.878 | 0.863 (mnist_noisy) | 0.857 ± 0.014 |

## ProbeGen paper architecture vs ours (post-hoc; logp; mean ± sd over seeds)

## Ablations (probe-init seed 0; logp; random_mix at the same k)

| family / variant | run | head | learned mapping | random_mix mapping | learned rel. ρ | random_mix rel. ρ |
|---|---|---|---|---|---|---|
| colour / direct | k=64 main | mlp | 0.720 | 0.858 | 0.810 | 0.912 |
| colour / direct | k=64 main | rf | 0.590 | 0.820 | 0.830 | 0.910 |
| colour / generator | k=64 main | mlp | 0.973 | 0.858 | 0.879 | 0.912 |
| colour / generator | k=64 main | rf | 0.960 | 0.820 | 0.913 | 0.910 |
| lsb / direct | k=64 main | mlp | 0.642 | 0.677 | 0.843 | 0.906 |
| lsb / direct | k=64 main | rf | 0.675 | 0.748 | 0.895 | 0.934 |
| lsb / generator | k=64 main | mlp | 0.860 | 0.677 | 0.781 | 0.906 |
| lsb / generator | k=64 main | rf | 0.850 | 0.748 | 0.891 | 0.934 |

## Transfer: LSB generator trained only through neural targets

| trained through | runs | cnn | mlp | resnet_linear | lr | svm | all |
|---|---|---|---|---|---|---|---|
| all differentiable kinds | 3 | 0.76 / 0.37 | 1.00 / 0.95 | 0.65 / 0.06 | 1.00 / 0.94 | 0.92 / 0.68 | 0.866 / 0.793 |
| neural kinds only | 3 | 0.82 / 0.46 | 1.00 / 0.93 | 0.40 / 0.05 | 1.00 / 0.92 | 0.38 / 0.26 | 0.718 / 0.789 |

Cells: mapping acc / reliance Spearman (mlp head, logp). Colour needs no such run: its lr / svm use HOG, so the colour main run already never trained through them.

## Learned probes by target kind (main runs, seed 0, logp, mlp head; mapping / rel. ρ)

| run | cnn | mlp | resnet_linear | lr | svm |
|---|---|---|---|---|---|
| colour_direct_k64 | 0.50 / 0.76 | 0.65 / 0.87 | 0.85 / 0.82 | 0.65 / 0.68 | 0.95 / 0.89 |
| colour_generator_k64 | 0.93 / 0.93 | 0.97 / 0.95 | 0.99 / 0.95 | 0.97 / 0.75 | 1.00 / 0.90 |
| lsb_direct_k64 | 0.61 / 0.66 | 1.00 / 0.92 | 0.33 / 0.14 | 1.00 / 0.91 | 0.28 / -0.62 |
| lsb_generator_k64 | 0.80 / 0.34 | 1.00 / 0.95 | 0.55 / 0.10 | 1.00 / 0.93 | 0.95 / 0.64 |
| lsb_generator_k64_neural | 0.85 / 0.41 | 1.00 / 0.92 | 0.31 / 0.06 | 1.00 / 0.92 | 0.34 / -0.31 |
