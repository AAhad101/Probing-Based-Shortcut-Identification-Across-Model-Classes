# CelebA finetune: 576 / 576 models finished (0 failed)

Target Smiling; mappings: +Male, -Male, +Eyeglasses, -Eyeglasses, +Bangs, -Bangs, +Black_Hair, -Black_Hair. Reliance = acc A − acc B (max 0.5); mean ± sd over mappings and seeds.

## reliance vs ρ

| kind | 0.7 | 0.9 | 0.95 | 0.98 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| resnet50_ft | 0.031 ± 0.025 | 0.154 ± 0.079 | 0.224 ± 0.091 | 0.285 ± 0.096 | 0.311 ± 0.097 | 0.338 ± 0.095 |

## acc_b vs ρ

| kind | 0.7 | 0.9 | 0.95 | 0.98 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| resnet50_ft | 0.841 ± 0.068 | 0.757 ± 0.097 | 0.707 ± 0.097 | 0.661 ± 0.092 | 0.641 ± 0.089 | 0.621 ± 0.082 |

## worst_group vs ρ

| kind | 0.7 | 0.9 | 0.95 | 0.98 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| resnet50_ft | 0.725 ± 0.149 | 0.519 ± 0.205 | 0.403 ± 0.202 | 0.312 ± 0.185 | 0.279 ± 0.173 | 0.245 ± 0.160 |

## reliance vs ρ by planted attribute (all kinds)

| attribute | 0.7 | 0.9 | 0.95 | 0.98 | 0.99 | 1 |
|---|---|---|---|---|---|---|
| Male | 0.034 | 0.160 | 0.227 | 0.288 | 0.317 | 0.354 |
| Eyeglasses | 0.052 | 0.240 | 0.342 | 0.422 | 0.453 | 0.472 |
| Bangs | 0.019 | 0.117 | 0.180 | 0.243 | 0.270 | 0.306 |
| Black_Hair | 0.019 | 0.101 | 0.147 | 0.186 | 0.203 | 0.220 |
