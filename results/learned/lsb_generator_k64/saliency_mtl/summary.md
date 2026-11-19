# Learned-probe saliency (idea 2, post-hoc) — lsb, generator, k = 64

Head mtl (fixed hyperparameters from results/final/chosen_hparams.json) fitted on the learned-probe descriptors of 1600 training-seed models (seeds [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]); saliency = d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training models: this explains what it uses, it does not measure accuracy.

| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |
|---|---|---|---|---|
| cnn | 320 | 1.00 | 0.111 | 0.408 |
| mlp | 320 | 1.00 | 0.096 | 0.383 |
| resnet_linear | 320 | 1.00 | 0.142 | 0.486 |
| lr | 320 | 1.00 | 0.064 | 0.327 |
| svm | 320 | 0.25 | 0.000 | 0.000 |
| all | 1600 | 0.85 | 0.083 | 0.321 |

Uniform share per probe = 0.016 (top-8 uniform = 0.125).

