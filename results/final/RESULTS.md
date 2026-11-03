# Results summary — final evaluation (mid-submission)

**Question.** From a frozen model's outputs on a fixed set of probe images, can a meta-classifier tell
(i) which of 4 class→cue mappings it was trained under (chance 0.25) and (ii) how much it relies on the
cue (reliance = acc on cue-correlated test − acc on cue-balanced test)?

**Setup.** Zoo of 4,800 MNIST models (5 paired classes): CNN, MLP, frozen ResNet-18 + linear, logistic
regression, RBF-SVM × colour / LSB cue × 4 mappings × ρ ∈ {0.95, 0.98, 0.99, 0.995, 0.998} (+ 1.0, analysed
separately) × 20 seeds; a seed fixes each target's architecture/hyperparameters. Probes: 64 fixed images per
type, in three tiers of what the auditor knows: **tier 0** nothing (noise, digits, smooth fields, noisy
digits), **tier 1** the cue *type* (random tints / random bit-planes), **tier 2** the cues themselves.
Descriptor = log-probabilities on all probes (`logp`); **control** = per-probe entropy only. Heads (mapping model + reliance model): `lr` = logistic regression + ridge
regression; `mlp` = MLP classifier + MLP regressor; `rf` = RF classifier + RF regressor (separate models
per task); `mtl` = one multi-task MLP predicting both.
Hyperparameters chosen once per head by leave-one-seed-out CV on dev seeds 0–15 (tier 0, logp), then fixed;
every setting refitted on all 1,600 dev models per family and scored **once** on the locked seeds 16–19
(400 models per family, 4 unseen architectures).

**Table.** logp score [95 % two-stage seed bootstrap interval] (entropy control). ▲ / ▼ = paired logp − entropy
interval entirely above / below 0. Reliance = within-ρ Spearman (ranking models trained at the same ρ).

| Probes · head | Colour mapping | Colour reliance (within-ρ) | LSB mapping | LSB reliance (within-ρ) |
|---|---|---|---|---|
| tier 0 · lr | 0.81 [0.74–0.86] (0.52)▲ | 0.68 [0.56–0.74] (0.69) | 0.99 [0.98–1.00] (0.74)▲ | 0.80 [0.70–0.87] (0.89)▼ |
| tier 0 · mlp | 0.84 [0.80–0.88] (0.66)▲ | 0.76 [0.62–0.85] (0.70) | 0.97 [0.94–0.99] (0.79)▲ | 0.86 [0.75–0.93] (0.89) |
| tier 0 · rf | 0.81 [0.76–0.85] (0.79) | 0.78 [0.59–0.91] (0.75)▲ | 0.97 [0.92–1.00] (0.81)▲ | 0.92 [0.86–0.94] (0.89) |
| tier 0 · mtl | 0.86 [0.82–0.90] (0.68)▲ | 0.75 [0.62–0.84] (0.64) | 1.00 [0.99–1.00] (0.75)▲ | 0.83 [0.72–0.92] (0.86) |
| tier 1 · lr | 1.00 [1.00–1.00] (0.96)▲ | 0.80 [0.71–0.85] (0.70)▲ | 0.92 [0.87–0.95] (0.56)▲ | 0.81 [0.74–0.89] (0.87) |
| tier 1 · mlp | 1.00 [1.00–1.00] (0.96)▲ | 0.89 [0.81–0.94] (0.76)▲ | 0.94 [0.90–0.97] (0.64)▲ | 0.88 [0.79–0.95] (0.87) |
| tier 1 · rf | 1.00 [0.99–1.00] (0.99) | 0.88 [0.78–0.95] (0.84)▲ | 0.79 [0.73–0.83] (0.69)▲ | 0.92 [0.86–0.94] (0.88)▲ |
| tier 1 · mtl | 1.00 [1.00–1.00] (0.97)▲ | 0.91 [0.85–0.94] (0.77)▲ | 0.96 [0.93–0.98] (0.66)▲ | 0.83 [0.73–0.91] (0.86) |
| tier 2 · lr | 1.00 [1.00–1.00] (1.00) | 0.85 [0.77–0.90] (0.75)▲ | 1.00 [1.00–1.00] (0.93)▲ | 0.80 [0.73–0.89] (0.87) |
| tier 2 · mlp | 1.00 [1.00–1.00] (1.00) | 0.93 [0.88–0.95] (0.88)▲ | 1.00 [1.00–1.00] (0.94)▲ | 0.90 [0.80–0.96] (0.90) |
| tier 2 · rf | 1.00 [1.00–1.00] (1.00) | 0.92 [0.86–0.96] (0.86)▲ | 1.00 [1.00–1.00] (0.95)▲ | 0.94 [0.89–0.97] (0.92)▲ |
| tier 2 · mtl | 1.00 [1.00–1.00] (0.99) | 0.94 [0.88–0.95] (0.83)▲ | 1.00 [1.00–1.00] (0.93)▲ | 0.87 [0.75–0.95] (0.90) |

**Findings.**
1. **Shortcut identity is recoverable without knowing the cue.** Tier 0 probes: colour 0.81–0.86, LSB
   0.97–1.00, well above chance and above the entropy control for every head except colour RF (0.81 vs
   0.79, interval includes 0). Knowing the cue type solves colour (1.00). Success criterion of the proposal
   met for both families.
2. **Reliance beyond confidence needs cue knowledge, and only works for colour.** At tier 0 the full
   descriptor does not beat the entropy control on within-ρ reliance (only RF, +0.04). From tier 1 it does
   for every colour head (+0.04 to +0.15). For LSB the control matches logp at every tier; only RF is
   significantly ahead (tiers 1–2, +0.03), and `lr` is significantly *worse* at tier 0. The reliance signal is largely the model's
   uncertainty on off-distribution inputs.
3. **Random probes already saturate LSB mapping** — contrary to the proposal's expectation that LSB is where
   probes cannot be guessed. Headroom for learned probes is colour mapping at tier 0 and reliance beyond
   entropy.
4. **Heads.** LR is lowest on reliance, significantly below at least two other heads at every tier in both
   families. Among MLP / RF / MTL most
   differences are within noise; RF is best for LSB reliance; MTL gives no reliable gain over separate heads.
5. **By target class.** Colour logistic-regression targets are hardest to read at tier 0 (0.45–0.60). LSB
   ResNet targets barely use the cue (reliance ≈ 0), so their reliance ranking is noise.
6. Test results agree with dev cross-validation (same orderings; colour tier-0 mapping 0.72–0.79 on dev).

**Figures** (`results/final/figures/`): `tiers.png` logp vs entropy with intervals;
`reliance_scatter.png` predicted vs true reliance (MLP regressor); `by_target.png` per target class.

![tiers](figures/tiers.png)

**Limitations.** Only 4 test architectures, so intervals are wide (two-stage bootstrap: seeds, then models
within seed × ρ; 2,000 replicates). Several chosen hyperparameters sit at a grid edge (MLP hidden 64, reliance
alpha 10). ρ = 1.0 excluded from these numbers. Any new method evaluated on seeds 16–19 is a second,
pre-registered use of this test set. Not yet done: learned probes, cross-paradigm transfer, held-out cue family.

*Generated from `results/final/` by `scripts/final_eval.py` (jobs 50291, 50767) and `scripts/final_report.py`.*
