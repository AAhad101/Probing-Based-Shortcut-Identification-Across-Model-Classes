# Learned-probe saliency (idea 2, post-hoc) — colour, generator, k = 64

Head mtl (fixed hyperparameters from /mnt/gcs/results/cifar/final/chosen_hparams.json) fitted on the learned-probe descriptors of 800 training-seed models (seeds [0, 1, 2, 3, 4, 5, 6, 7]); saliency = d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training models: this explains what it uses, it does not measure accuracy.

| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |
|---|---|---|---|---|
| cnn | 160 | 1.00 | 0.050 | 0.286 |
| mlp | 160 | 1.00 | 0.057 | 0.320 |
| resnet_linear | 160 | 1.00 | 0.042 | 0.256 |
| all | 480 | 1.00 | 0.049 | 0.287 |

Uniform share per probe = 0.016 (top-8 uniform = 0.125).

