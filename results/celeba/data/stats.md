# CelebA statistics (target Smiling, candidates Male, Eyeglasses, Bangs, Black_Hair)

202599 images: train 162770, val 19867 (of which 2000 reserved for probes), test 19962.

## Base rates and natural correlation with the target (official train partition)

| attribute | P(attr=1) | phi with target | (t=0,a=0) | (t=0,a=1) | (t=1,a=0) | (t=1,a=1) |
|---|---|---|---|---|---|---|
| **Smiling** (target) | 0.480 | – | | | | |
| Male | 0.419 | -0.137 | 43688 | 41002 | 50821 | 27259 |
| Eyeglasses | 0.065 | -0.040 | 78415 | 6275 | 73834 | 4246 |
| Bangs | 0.152 | +0.053 | 73391 | 11299 | 64694 | 13386 |
| Black_Hair | 0.239 | -0.001 | 64427 | 20263 | 59437 | 18643 |

## Correlation between candidate attributes (phi, train)

| | Male | Eyeglasses | Bangs | Black_Hair |
|---|---|---|---|---|
| Male | +1.00 | +0.20 | -0.16 | +0.11 |
| Eyeglasses | +0.20 | +1.00 | -0.06 | -0.01 |
| Bangs | -0.16 | -0.06 | +1.00 | -0.03 |
| Black_Hair | +0.11 | -0.01 | -0.03 | +1.00 |

## Strongest proxies of each candidate among all 40 attributes (|phi|, train)

A planted correlation with a candidate also correlates the target with its proxies; the detector's
'true' shortcut can be ambiguous when |phi| is large.

- **Male**: Wearing_Lipstick 0.79, Heavy_Makeup 0.67, No_Beard 0.52, 5_o_Clock_Shadow 0.42
- **Eyeglasses**: Attractive 0.22, Young 0.22, Wearing_Lipstick 0.21, Male 0.20
- **Bangs**: Wearing_Lipstick 0.16, Male 0.16, No_Beard 0.13, Receding_Hairline 0.12
- **Black_Hair**: Bushy_Eyebrows 0.25, Brown_Hair 0.25, Blond_Hair 0.23, Young 0.12

## Feasibility of every (mapping, split) at the most demanding rho

| mapping | split | n | worst cell (class, attr, rho) | need | have | ok | largest n that fits |
|---|---|---|---|---|---|---|---|
| +Male | train | 6000 | (1, 1, 1.0) | 3000 | 27259 | yes | 27258 |
| +Male | val | 900 | (1, 1, 1.0) | 450 | 3067 | yes | 3066 |
| -Male | train | 6000 | (1, 1, 0.5) | 1500 | 27259 | yes | 41002 |
| -Male | val | 900 | (1, 1, 0.5) | 225 | 3067 | yes | 4516 |
| +Eyeglasses | train | 6000 | (1, 1, 1.0) | 3000 | 4246 | yes | 4246 |
| +Eyeglasses | val | 900 | (1, 1, 1.0) | 450 | 490 | yes | 490 |
| -Eyeglasses | train | 6000 | (1, 1, 0.5) | 1500 | 4246 | yes | 6274 |
| -Eyeglasses | val | 900 | (1, 1, 0.5) | 225 | 490 | yes | 762 |
| +Bangs | train | 6000 | (0, 1, 0.5) | 1500 | 11299 | yes | 13386 |
| +Bangs | val | 900 | (1, 1, 1.0) | 450 | 1394 | yes | 1394 |
| -Bangs | train | 6000 | (0, 1, 1.0) | 3000 | 11299 | yes | 11298 |
| -Bangs | val | 900 | (0, 1, 1.0) | 450 | 1238 | yes | 1238 |
| +Black_Hair | train | 6000 | (1, 1, 1.0) | 3000 | 18643 | yes | 18642 |
| +Black_Hair | val | 900 | (1, 1, 1.0) | 450 | 1727 | yes | 1726 |
| -Black_Hair | train | 6000 | (1, 1, 0.5) | 1500 | 18643 | yes | 20262 |
| -Black_Hair | val | 900 | (1, 1, 0.5) | 225 | 1727 | yes | 2008 |
