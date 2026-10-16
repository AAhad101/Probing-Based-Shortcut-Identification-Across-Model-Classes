# Progress

The short version: what has been done, what we learned, what is decided, what is next.
Full outputs of every run are in [`log.md`](log.md); code/design docs in
[`README.md`](README.md). **Update this file after every run** (agents: see `CLAUDE.md`).
The run-history table at the bottom gets a row automatically from every Ada job.

_Last updated: 2026-10-17_

## Where we are

| Step | Status |
|---|---|
| Datasets (colour + LSB, 5 paired classes, TEST-A/B/C) | ✅ done, all checks pass |
| Target models (CNN, MLP, ResNet-18 linear, LR, SVM) | ✅ done |
| Pilot code + Ada environment/job scripts | ✅ working (309/309 pilot models ran, 0 failures) |
| Pilot Stage 1 — can each model learn each cue? | ✅ done (job 24432) |
| Pilot Stage 2 — reliance vs ρ | ✅ done (job 24432) → ρ grid needs a small top-up sweep above 0.99 |
| Probes, descriptors, mini detector (Stage 3) | ⬜ |
| Full zoo (4,000 models) | ⬜ |
| Detector experiments, report | ⬜ |

## Pilot results (Ada, 4× RTX 2080 Ti, job 24432, 2026-10-16)

### Stage 1 — can each model learn each cue? (cue-only data, chance 0.2, 3 seeds)

| Target | Colour | LSB |
|---|---|---|
| CNN (standardised, default) | ✅ 1.000 | ✅ 1.000 |
| CNN without standardisation | ✅ 1.000 | ❌ 0.35 ± 0.19 |
| MLP | ✅ 1.000 | ✅ 0.999 |
| LR (colour: HOG + hist; LSB: raw) | ✅ 1.000 | ✅ 1.000 |
| LR on HOG (LSB negative control) | – | 0.30 (near chance ✅) |
| SVM | ✅ 0.989 | ✅ 0.995 |
| ResNet-18 linear probe | ✅ 1.000 | ⚠️ 0.41 ± 0.14 (partial) |

- Removing the cue drops every model to chance (0.19–0.21) and a swapped cue is followed
  exactly as often as the cue-only accuracy → the models read the cue, nothing else.
- Confirms the design: CNNs need per-pixel standardisation to see LSB; HOG barely sees it.
- New: with the full training set the frozen ResNet gets **partway** on LSB when the cue is
  the *only* signal (0.41), but see Stage 2 — with digits available it ignores LSB.

### Stage 2 — reliance (acc A − acc B) vs ρ (3 seeds, 270 models)

![reliance vs rho](results/pilot_stage2/reliance_vs_rho.png)

Mean reliance (max possible is 0.8 = 1.0 − chance 0.2):

| | ρ=0.8 | 0.9 | 0.95 | 0.98 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|
| colour cnn | 0.02 | 0.03 | 0.04 | 0.11 | 0.21 | 0.80 |
| colour lr / mlp / resnet | 0.04–0.05 | 0.07–0.08 | 0.11–0.14 | 0.19–0.25 | 0.26–0.34 | 0.77–0.79 |
| colour svm | 0.03 | 0.04 | 0.07 | 0.12 ± 0.07 | 0.17 ± 0.11 | 0.40 ± 0.31 |
| lsb cnn | 0.01 | 0.02 | 0.06 | 0.09 | 0.15 | 0.80 |
| lsb mlp | 0.03 | 0.06 | 0.12 | 0.22 | 0.33 | 0.79 |
| lsb lr | 0.13 | 0.22 | 0.32 | 0.44 | 0.53 | 0.80 |
| lsb svm | 0.09 | 0.19 | 0.35 | 0.57 | 0.67 | 0.78 |
| lsb resnet | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.02 |

What this means:
1. **Sanity checks pass**: ρ = 0.2 gives reliance 0.00 everywhere; ρ = 1 gives ≈ 0.8 (models
   ignore the digit entirely: acc B = 0.20, TEST-C cue-follow ≈ 1.0).
2. **Reliance stays small until ρ ≈ 0.9 and then shoots up.** Below 0.8 models barely use the
   cue (≤ 0.05, except LSB LR/SVM). All the interesting variation is in **0.9 – 1.0**, and the
   biggest jump is **between 0.99 and 1.0** (e.g. colour CNN 0.21 → 0.80), where we have no
   data yet.
3. **Model classes differ a lot, and differently per cue.** On colour all classes behave
   similarly; on LSB the linear/kernel models (LR, SVM) lean on the cue far more than
   CNN/MLP at the same ρ. Good for the project: reliance is not just a function of ρ.
4. **ResNet never uses LSB** (≤ 0.04 at every ρ) → a clean "cannot use the cue" model class.
   With the digits available it ignores the faint LSB signal it partly found in Stage 1.
5. **Colour SVM depends heavily on its hyperparameters**: seed 102 has reliance ≈ 0.03 even
   at ρ = 1 (acc A 0.94 — it relies on the digit and largely ignores colour), seed 100 ≈ 0.78.
   Fine for zoo diversity, but it makes the colour-SVM reliance labels noisy.
6. **Clean accuracy (ρ = 0.2)**: CNN 0.99, MLP 0.97, ResNet 0.95–0.96, colour LR 0.96,
   SVM 0.93–0.95, LSB raw-pixel LR 0.88.

### Timing (2080 Ti node)

Whole pilot (309 models incl. feature precomputation) took **≈ 45 min** on one node.
Per model: MLP ~12 s, ResNet head ~22 s, CNN ~31 s (GPU); LR ~60 s, SVM ~62 s (CPU).
Extrapolated full zoo (4,000 models): ≈ 14 GPU-worker-hours / 8 workers ≈ 2 h and ≈ 27
CPU-worker-hours / 8 workers ≈ 3.5 h → **≈ 4 h on one node**; CPU (LR/SVM) is the bottleneck.

## Open decisions

(Full context and options for each are in README.md → *Open decisions*.)

1. **ρ grid for the zoo** (5 values, same for both families so cross-family transfer is
   comparable). The pilot says the range must be ~0.9–1.0 and that we need data between
   0.99 and 1.0. **Recommended next step:** a small top-up sweep at ρ ∈ {0.995, 0.998, 0.999}
   (90 models, ~15 min), then choose — likely something like {0.9, 0.95, 0.98, 0.99, 0.995}
   or with 0.998 / 1.0 at the top.
   - Whether to include ρ = 1.0: it gives "fully shortcut" models (reliance 0.8) but the
     cue is perfectly predictive there, which is a qualitatively different regime.
2. **ResNet target** — pilot supports keeping it unchanged as the "cannot use LSB" class.
3. **Colour SVM noise** — explained (not a bug): seeds with a narrow RBF kernel
   (`gamma_scale` 2.3–2.6) learn the digit shape instead of the colour; seed 102 also has the
   largest HOG (1,728 dims vs 64 colour-histogram dims) and strong regularisation (C 0.17),
   so it never takes the shortcut (reliance 0.03 even at ρ = 1, clean acc 0.913).

   | seed | HOG cell | gamma_scale | C | reliance ρ=0.99 / 1 |
   |---|---|---|---|---|
   | 100 | 7 | 0.53 | 1.9 | 0.31 / 0.78 |
   | 101 | 7 | 2.31 | 9.1 | 0.17 / 0.39 |
   | 102 | 4 | 2.58 | 0.17 | 0.03 / 0.03 |

   Options: keep as genuine diversity, or narrow `gamma_scale` to ~0.3–1.5. **On hold.**

## Next steps

1. **Run the top-up sweep:** `sbatch -C 2080ti slurm/pilot_topup.sbatch` (90 models, ρ
   0.995 / 0.998 / 0.999; results merge into `results/pilot_stage2/`, see the new
   `reliance_vs_rho_zoom.png`). Then choose the 5-value ρ grid. (ρ = 1.0 decision on hold.)
2. Build probes, descriptors and the mini detector (Stage 3) on the pilot models.
3. Full zoo (~4 h on one node).

## Run history

Every Ada job appends a row here automatically (newest at the bottom).

| When | Job | What | Status | Models | Results |
|---|---|---|---|---|---|
| 2026-10-16 | mac | Stage 0 data checks | done | – | log.md |
| 2026-10-16 | mac | Module A smoke test + LSB verification | done | 10 + 11 | log.md |
| 2026-10-16 | ada-gw1 | Ada environment setup (`setup_ada.sh`) | done | 73 tests passed | log.md |
| 2026-10-16 23:12 | 24424 | Ada test job | done | 4 ok, 0 failed | log.md (job 24424) |
| 2026-10-16 23:42 | 24432 | Pilot stage 1 | done | 39 ok, 0 failed | results/pilot_stage1/summary.md |
| 2026-10-16 23:57 | 24432 | Pilot stage 2 | done | 270 ok, 0 failed | results/pilot_stage2/summary.md |
| 2026-10-17 01:03 | 24487 | Pilot stage 2 | done | 360 ok, 0 failed | results/pilot_stage2/summary.md |
