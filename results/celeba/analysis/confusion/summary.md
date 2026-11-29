# CelebA mapping errors and attribute spill-over — test seeds (post-hoc, saved predictions)

Rows = planted mapping, columns = predicted; counts over the test models (main ρ grid).

## tier0 / logp / lr

| planted \ predicted | +Male | -Male | +Eyeglasses | -Eyeglasses | +Bangs | -Bangs | +Black_Hair | -Black_Hair |
|---|---|---|---|---|---|---|---|---|
| +Male | 199 | · | 1 | · | · | · | · | · |
| -Male | · | 200 | · | · | · | · | · | · |
| +Eyeglasses | · | · | 199 | · | 1 | · | · | · |
| -Eyeglasses | · | 5 | · | 193 | 1 | 1 | · | · |
| +Bangs | · | 1 | · | · | 199 | · | · | · |
| -Bangs | · | · | · | 1 | · | 199 | · | · |
| +Black_Hair | · | · | 2 | · | · | 1 | 197 | · |
| -Black_Hair | · | · | · | · | · | · | · | 200 |

Errors by ρ: {'0.7': 14, '0.9': 0, '0.95': 0, '0.98': 0, '0.99': 0}; by kind: {'resnet50_ft': 1, 'resnet50_lr': 10, 'resnet50_mlp': 2, 'vit_b16_mlp': 1}

## tier0 / logp / mlp

| planted \ predicted | +Male | -Male | +Eyeglasses | -Eyeglasses | +Bangs | -Bangs | +Black_Hair | -Black_Hair |
|---|---|---|---|---|---|---|---|---|
| +Male | 199 | · | · | · | · | · | · | 1 |
| -Male | · | 199 | · | · | · | · | · | 1 |
| +Eyeglasses | · | · | 199 | · | 1 | · | · | · |
| -Eyeglasses | · | 5 | · | 193 | 1 | 1 | · | · |
| +Bangs | · | 1 | · | · | 199 | · | · | · |
| -Bangs | · | · | · | · | · | 200 | · | · |
| +Black_Hair | · | · | 1 | · | · | 1 | 198 | · |
| -Black_Hair | · | · | · | · | · | · | · | 200 |

Errors by ρ: {'0.7': 13, '0.9': 0, '0.95': 0, '0.98': 0, '0.99': 0}; by kind: {'resnet50_ft': 1, 'resnet50_lr': 10, 'resnet50_mlp': 1, 'vit_b16_mlp': 1}

## tier0 / logp / rf

| planted \ predicted | +Male | -Male | +Eyeglasses | -Eyeglasses | +Bangs | -Bangs | +Black_Hair | -Black_Hair |
|---|---|---|---|---|---|---|---|---|
| +Male | 200 | · | · | · | · | · | · | · |
| -Male | · | 194 | · | · | 3 | · | · | 3 |
| +Eyeglasses | · | · | 198 | · | 1 | 1 | · | · |
| -Eyeglasses | · | 2 | · | 192 | 2 | 1 | · | 3 |
| +Bangs | · | · | · | · | 198 | · | 2 | · |
| -Bangs | · | · | · | · | · | 200 | · | · |
| +Black_Hair | · | · | · | · | · | · | 200 | · |
| -Black_Hair | · | 2 | · | 1 | 1 | · | · | 196 |

Errors by ρ: {'0.7': 21, '0.9': 1, '0.95': 0, '0.98': 0, '0.99': 0}; by kind: {'clip_b32_lr': 2, 'clip_b32_mlp': 1, 'resnet50_ft': 3, 'resnet50_lr': 6, 'resnet50_mlp': 4, 'resnet50_svm': 3, 'vit_b16_mlp': 2, 'vit_b16_svm': 1}

## tier0 / logp / mtl

| planted \ predicted | +Male | -Male | +Eyeglasses | -Eyeglasses | +Bangs | -Bangs | +Black_Hair | -Black_Hair |
|---|---|---|---|---|---|---|---|---|
| +Male | 199 | · | · | · | · | · | · | 1 |
| -Male | · | 200 | · | · | · | · | · | · |
| +Eyeglasses | · | · | 198 | · | 2 | · | · | · |
| -Eyeglasses | · | 4 | · | 195 | · | 1 | · | · |
| +Bangs | · | 1 | · | · | 199 | · | · | · |
| -Bangs | · | · | · | 1 | · | 199 | · | · |
| +Black_Hair | · | · | 2 | · | · | 1 | 197 | · |
| -Black_Hair | · | 1 | · | · | · | · | · | 199 |

Errors by ρ: {'0.7': 14, '0.9': 0, '0.95': 0, '0.98': 0, '0.99': 0}; by kind: {'resnet50_ft': 1, 'resnet50_lr': 9, 'resnet50_mlp': 2, 'resnet50_svm': 1, 'vit_b16_mlp': 1}

## Error types (logp)

| probes | head | errors | right attribute, wrong direction | wrong attribute |
|---|---|---|---|---|
| tier0 | lr | 14 | 0 | 14 |
| tier0 | mlp | 13 | 0 | 13 |
| tier0 | rf | 22 | 0 | 22 |
| tier0 | mtl | 14 | 0 | 14 |
| tier1 | lr | 9 | 0 | 9 |
| tier1 | mlp | 11 | 0 | 11 |
| tier1 | rf | 21 | 0 | 21 |
| tier1 | mtl | 8 | 0 | 8 |
| tier2 | lr | 5 | 0 | 5 |
| tier2 | mlp | 9 | 0 | 9 |
| tier2 | rf | 25 | 0 | 25 |
| tier2 | mtl | 8 | 0 | 8 |

## Spill-over: mean reliance on each candidate attribute, by planted attribute (test models)

Reliance on attribute X = reliance computed with X as if it were the shortcut, in the direction that makes it largest (splits.attribute_reliance), on the full test partition.

| planted \ measured | Male | Eyeglasses | Bangs | Black_Hair |
|---|---|---|---|---|
| Male | 0.229 | 0.118 | 0.068 | 0.028 |
| Eyeglasses | 0.053 | 0.237 | 0.020 | 0.009 |
| Bangs | 0.073 | 0.048 | 0.140 | 0.013 |
| Black_Hair | 0.030 | 0.018 | 0.021 | 0.125 |

Same, ρ ≥ 0.98 only:

| planted \ measured | Male | Eyeglasses | Bangs | Black_Hair |
|---|---|---|---|---|
| Male | 0.343 | 0.172 | 0.100 | 0.042 |
| Eyeglasses | 0.077 | 0.352 | 0.028 | 0.013 |
| Bangs | 0.104 | 0.066 | 0.208 | 0.019 |
| Black_Hair | 0.042 | 0.019 | 0.031 | 0.183 |

## Wrong-attribute errors (tier0 / logp / mlp): 13 models

Median reliance on the planted attribute 0.028; on the predicted attribute 0.009; predicted ≥ planted in 1 of 13. Median ρ of these models 0.7.
