# Learned-probe saliency (idea 2, post-hoc) — lsb, generator, k = 64

Head mtl (fixed hyperparameters from /mnt/gcs/results/cifar/final/chosen_hparams.json) fitted on the learned-probe descriptors of 800 training-seed models (seeds [0, 1, 2, 3, 4, 5, 6, 7]); saliency = d log p(predicted mapping) / d pixel for each differentiable model. These are the head's training models: this explains what it uses, it does not measure accuracy.

| kind | models | explained mapping = true | top-1 probe share | top-8 probe share |
|---|---|---|---|---|
| cnn | 160 | 0.99 | 0.073 | 0.354 |
| mlp | 160 | 1.00 | 0.080 | 0.383 |
| resnet_linear | 160 | 0.98 | 0.071 | 0.334 |
| lr | 160 | 1.00 | 0.056 | 0.301 |
| svm | 160 | 1.00 | 0.061 | 0.301 |
| all | 800 | 0.99 | 0.068 | 0.335 |

Uniform share per probe = 0.016 (top-8 uniform = 0.125).

