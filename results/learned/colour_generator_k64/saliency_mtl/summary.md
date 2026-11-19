# Learned-probe saliency (idea 2, post-hoc) — colour, generator, k = 64

Head mtl (fixed hyperparameters from results/final/chosen_hparams.json) fitted on the learned-probe descriptors of 1600 training-seed models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]); saliency = d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training models: this explains what it uses, it does not measure accuracy.

| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |
|---|---|---|---|---|
| cnn | 320 | 1.00 | 0.124 | 0.550 |
| mlp | 320 | 1.00 | 0.154 | 0.599 |
| resnet_linear | 320 | 1.00 | 0.101 | 0.520 |
| all | 960 | 1.00 | 0.126 | 0.556 |

Uniform share per probe = 0.016 (top-8 uniform = 0.125).

