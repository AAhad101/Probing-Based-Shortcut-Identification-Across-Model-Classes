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
| Pilot Stage 2 — reliance vs ρ | ✅ done (jobs 24432 + top-up 24487; 360 models) → ρ grid decided |
| Zoo seeds 0–3 (960 models) | ✅ done (job 25384, 960/960 ok, 53 min) |
| Probes, descriptors, mini detector (Stage 3) | ✅ done (job 25385, 42 min) → **go** |
| Full zoo (seeds 0–19, 4,800 models) | ✅ 4,800 / 4,800 (job 26098, 154 min + re-run 26291 for 2 colour SVMs) |
| Probe types (9, tiers 0–2) + meta-classifiers (lr, mlp, rf, mtl), one file each | ✅ written + tested (mac, 2026-10-28), not run on the zoo |
| Detector experiments + final evaluation (seeds 16–19) | ✅ done (jobs 45093–45096, 50291, 50767) |
| Learned probes (generator + direct ablation) | ✅ done (test seeds 20-23 scored, spent); post-hoc anchored probes (2026-11-29) fix the LSB-SVM blind spot: SVM mapping 0.24 → 1.00 on val seeds |
| CIFAR-10 zoo + meta-classifier + learned probes (Cloud Run) | ✅ 2,880 models; test 16-19 and learned-probe test 20-23 scored once |
| Explanations (attribution, saliency, cue matrix; class-visualisation demo) | ✅ MNIST (job 92739) + CIFAR (cifar-q5sjj), post-hoc |
| CelebA real-shortcut zoo (frozen ResNet-50/ViT/CLIP heads + fine-tuned ResNet-50, meta-classifiers) | ✅ done 2026-11-20: 9,216 models (jobs 94030–94032, 94123–94125); test seeds 16–19 scored once — mapping 0.99, reliance Spearman 0.91–0.98; post-hoc learned probes (job 107506): faces + learned change 0.996–1.000 mapping |
| Report | ⬜ |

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

### Stage 2 top-up — ρ = 0.995, 0.998, 0.999 (job 24487, 90 models, 0 failures)

![reliance zoom](results/pilot_stage2/reliance_vs_rho_zoom.png)

Mean reliance in the high-ρ range:

| | 0.99 | **0.995** | **0.998** | **0.999** | 1.0 |
|---|---|---|---|---|---|
| colour cnn | 0.21 | 0.41 | 0.78 | 0.80 | 0.80 |
| colour lr | 0.26 | 0.37 | 0.55 | 0.67 | 0.78 |
| colour mlp | 0.34 | 0.52 | 0.71 | 0.75 | 0.79 |
| colour resnet | 0.30 | 0.39 | 0.62 | 0.73 | 0.77 |
| colour svm | 0.17 ± 0.11 | 0.23 ± 0.17 | 0.32 ± 0.25 | 0.36 ± 0.29 | 0.40 ± 0.31 |
| lsb cnn | 0.15 | 0.23 | 0.59 | 0.68 | 0.80 |
| lsb lr | 0.53 | 0.61 | 0.72 | 0.77 | 0.80 |
| lsb mlp | 0.33 | 0.52 | 0.68 | 0.73 | 0.79 |
| lsb svm | 0.67 | 0.73 | 0.76 | 0.77 | 0.78 |
| lsb resnet | 0.01 | 0.01 | 0.01 | 0.02 | 0.02 |

What this means:
1. **The gap is filled and the curves are smooth.** Plotted against log(1 − ρ), reliance
   rises steadily from ρ ≈ 0.9 and saturates near 0.8 by ρ ≈ 0.998–0.999 for most targets.
   The jump "between 0.99 and 1.0" happens mostly between **0.995 and 0.998**.
2. **ρ = 1.0 adds little beyond 0.999**: most models are already within ~0.05 of the
   maximum at 0.998–0.999 (exceptions: colour LR 0.67 → 0.78, LSB CNN 0.68 → 0.80).
3. **Targets saturate at different ρ** — colour CNN by 0.998, LSB SVM already by 0.995,
   colour LR only at 1.0 — so the same ρ produces different reliance per model class.
4. **ResNet on LSB stays at ≈ 0.01 throughout**; colour SVM stays noisy (decision 3).

**Grid search.** I scored every 5-value grid drawn from the tested ρ ≥ 0.8 by how evenly
the pilot reliance values spread over 0 – 0.8 (8 bins of 0.1; 1.0 = perfectly even; ResNet-
on-LSB excluded because it is ≈ 0 regardless):

| Grid | Evenness | Models per reliance bin (0–0.1 … 0.7–0.8) |
|---|---|---|
| **{0.95, 0.98, 0.99, 0.995, 0.998}** | **0.986** (best) | 19 21 22 19 11 15 11 17 |
| {0.95, 0.98, 0.99, 0.995, 0.999} | 0.976 | 19 21 21 20 10 10 11 23 |
| {0.9, 0.98, 0.99, 0.995, 0.999} | 0.962 | 28 14 24 16 9 10 11 23 |
| {0.9, 0.95, 0.98, 0.99, 0.995} (earlier guess) | 0.896 | 38 24 25 19 10 10 5 4 |
| {0.9, 0.95, 0.98, 0.99, 1.0} | 0.861 | 38 24 21 14 5 5 1 27 |

Grids containing 1.0 pile models up at reliance 0.8; grids without anything above 0.995
leave the top of the range nearly empty.

### Timing (2080 Ti node)

Whole pilot (309 models incl. feature precomputation) took **≈ 45 min** on one node.
Per model: MLP ~12 s, ResNet head ~22 s, CNN ~31 s (GPU); LR ~60 s, SVM ~62 s (CPU).
Extrapolated full zoo (4,000 models): ≈ 14 GPU-worker-hours / 8 workers ≈ 2 h and ≈ 27
CPU-worker-hours / 8 workers ≈ 3.5 h → **≈ 4 h on one node**; CPU (LR/SVM) is the bottleneck.

## Zoo seeds 0–3 + mini detector (jobs 25384 / 25385, 2026-10-17)

**Zoo**: 960/960 models OK in 53 min (`results/zoo/summary.md`). Reliance vs ρ matches the
pilot; every target spans roughly 0.05 → 0.8 except LSB ResNet (≈ 0.03 always) and colour SVM
(plateaus at 0.4 ± 0.2, seed-dependent).

**Mini detector** (`results/stage3/summary.md`): 400 models per family on the main grid,
leave-one-seed-out (each test fold = one CNN/MLP/... architecture never seen in training),
k = 64 probes per kind. Headline = cue-agnostic probes (noise + MNIST digits), log-probs.

| Family | Head | Mapping acc (chance 0.25) | Reliance Spearman | within-ρ Spearman | R² |
|---|---|---|---|---|---|
| colour | LR | 0.62 | 0.84 | 0.76 | 0.74 |
| colour | MLP | 0.66 | 0.84 | 0.77 | 0.81 |
| lsb | LR | 0.82 | 0.91 | 0.85 | 0.85 |
| lsb | MLP | 0.84 | 0.94 | 0.89 | 0.90 |

What it means:
1. **Both tasks work from cue-agnostic probes.** Mapping is 2.5–3.4× chance; reliance ranks
   well, and *within* a single ρ level too (0.76 / 0.85), so the detector is not just
   reading off ρ.
2. **Cued probes** (digits carrying the family's cues) give mapping acc 1.00 and reliance
   Spearman 0.96–0.98 — the expected upper bound when you know the cue family.
3. **Entropy control**: confidence alone already predicts reliance almost as well (colour
   0.82 vs 0.84, LSB 0.85 vs 0.91) but not the mapping (0.42 / 0.45). So *how much* a
   model relies on a shortcut largely shows up as low confidence on clean digits; *which*
   shortcut needs the full log-prob pattern.
4. **Noise probes**: useless for colour reliance (Spearman ≈ 0), but give LSB mapping 0.80 —
   random pixels carry random LSB bits, so they partly act as cued probes for LSB.
5. **MLP head ≥ LR head** everywhere (inner-CV tuned alpha works); margins are small.
6. **Per target** (headline): colour SVM (0.57) and colour LR mapping (0.31, ≈ chance) are
   the weak spots. LSB ResNet: mapping 1.00 although reliance is ≈ 0.03 — its tiny but
   systematic LSB sensitivity (cue-only 0.41 in Stage 1) still encodes the mapping; its
   reliance Spearman (−0.39) is meaningless because the true values span only 0.02–0.04.
7. **ρ-only oracle** (Spearman of true ρ with reliance; the detector never sees ρ): colour
   0.87 vs detector 0.84; LSB 0.49 vs detector 0.91. Within a single target class, ρ-only
   is better (≈ 0.97) — the detector's advantage is ranking *across* model classes.
8. Seed variation in mapping acc: colour 0.49–0.68, LSB 0.69–0.93 per held-out seed —
   only 3 training architectures per fold; more seeds should help.

**Go / no-go: go.** Both criteria met (mapping ≫ 0.25; full descriptor beats the entropy
control on mapping clearly and on reliance modestly).

## Full zoo (job 26098, 2026-10-18)

4,798 of 4,800 models trained in 154 min on one 4× 2080 Ti node; `artifacts/zoo` is 14 GB
(home quota: 39 / 50 GB used). Summary: `results/zoo/summary.md`. All checks pass: every
reliance = acc A − acc B, min acc A 0.94, every other (family, target, ρ) cell has 80 models.

- **2 missing models** — `colour_svm_m0_r0.99_s9`, `colour_svm_m3_r0.95_s18`. No traceback and no
  error.txt: their CPU worker processes died mid-model (most likely killed for memory; not
  verified — `sacct -j 26098 --format=JobID,State,MaxRSS` would show it). The job still exited
  0 and the run-history row said "0 failed". **Fixed**: the launcher now records such specs as
  failed (error.txt + runs.jsonl, worker exit codes), prints the ids, `scripts/zoo.py` exits 1
  when anything failed, and the zoo sbatch files report the training status rather than the
  summary script's. **Re-run (job 26291): both trained fine on their own in ~1 min** (reliance
  0.08 / 0.06, in line with their seeds) — the zoo is now complete, 4,800 / 4,800.
- **Reliance vs ρ** matches seeds 0–3 for every target. LSB ResNet ≈ 0.015 everywhere.
- **Colour SVM — the driver is HOG cell size, not gamma.** Reliance at ρ = 1 per seed (20 seeds):
  all 9 seeds with `pixels_per_cell = 7` reach 0.74–0.80; the 11 with `pixels_per_cell = 4` give
  0.04–0.61 (higher with larger C; five are ≤ 0.10, i.e. they ignore a perfectly predictive
  colour cue). gamma_scale shows no pattern (e.g. 0.35 and 1.61 both → 0.8 with ppc 7). With
  4×4 cells HOG has far more features, so the colour histogram is a small part of the RBF
  distance. A gamma sweep is therefore not needed; options: keep (these SVMs supply the zoo's
  only "ignores the cue" colour models), or fix `pixels_per_cell = 7` for SVMs (480 retrains).

**Per-model scatter** (`results/zoo/reliance_scatter_<family>.png`, `scripts/zoo_plots.py`): one
dot per model. Spread within a (target, ρ) cell is mostly explained by hyperparameters:
colour LR splits by HOG cell size (ρ 0.95: 0.09 with 4-px cells vs 0.14 with 7-px); colour SVM
forms per-seed bands (cell size + C), one band flat at ≈ 0.05–0.10 at every ρ; LSB ResNet splits
by input size (ρ 0.99: 0.004 at 112 px vs 0.030 at 224 px); CNN spread is widest at 0.995–0.998
(the transition); LSB LR is very tight (only C varies).

## Decisions (2026-10-17)

0. ✅ (2026-10-19) **Locked test set: zoo seeds 16–19** (960 models). The detector is developed
   on seeds 0–15 (leave-one-seed-out CV) and scored on 16–19 once, at the end.

1. ✅ **ρ grid**: {0.95, 0.98, 0.99, 0.995, 0.998} for both families (most even spread of
   reliance labels, see the grid table above).
2. ✅ **ρ = 1.0**: trained as an extra level, analysed separately (not in the main results).
3. ✅ **Colour SVM `gamma_scale`**: kept at 0.3 – 3 for now (genuine diversity; revisit later).
4. ResNet target: unchanged ("cannot use LSB" model class).

Full context in README.md → *Open decisions*.

## Next steps

1. Done: types / tiers / cumulative detector runs (jobs 45094–45096), analysis above.
2. **Final evaluation (plan decided 2026-10-31; written + tested, not run —
   `sbatch slurm/final_tune.sbatch`, check `results/final/chosen_hparams.json`, then
   `sbatch slurm/final_eval.sbatch`):** 1-hidden-layer MLPs; all 4 heads; per family and
   head, choose hyperparameters by leave-one-seed-out CV on dev seeds 0–15 with tier 0 + logp;
   train on all dev seeds with those; score locked seeds 16–19 once for tiers 0/1/2 × logp /
   centred / entropy; compare. (Tiers "0, 2, 3" in the request assumed to mean 0, 1, 2.)
3. Later: probe-count sweep (k = 8…128), ρ-only oracle row, learned probes (ProbeGen),
   cross-paradigm and held-out-cue-family experiments.
4. **Learned probes (decided 2026-11-15):** ProbeGen generator + direct-pixel ablation, k = 64
   (then 16, 32); train seeds 0–15, stop on 16–19, test on new seeds 20–23; no tuning. Code done
   (`scripts/learn_probes.py`, `scripts/eval_learned.py`). Next: timing pilot
   (`FAMILY=colour EPOCHS=1 LIMIT=200 sbatch slurm/learn_probes.sbatch`), then the 4 k = 64 runs,
   then train zoo seeds 20–23. Mac smoke test (12 LSB MLPs, k = 16, 30 epochs): loss falls and
   validation mapping reaches 1.0 for both variants; too small to compare them.
5. **Learned probes, clean test on new zoo seeds 20–23 (jobs written 2026-11-16, not run):**
   (a) train the test zoo — `RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 sbatch
   --exclude=gnode066,gnode069,gnode076 slurm/zoo_test2.sbatch` (960 models → `artifacts/zoo_test2`,
   ~1 h; fails loudly if < 960; zoo-level summary `results/zoo_test2/summary.md` does not spend the
   test set); (b) **only when the user decides that all runs are final**, score once: same command
   with `slurm/eval_test2.sbatch` (38 runs = all.txt + probegen.txt + probegen_retry.txt, ~2-2.5 h)
   → `<run>/eval_s20-23/`, `results/learned/SUMMARY_eval_s20-23.md`. `DRY_RUN=1` prints the run list
   without scoring. Anything changed after (b) is post-hoc.

## Probe types and meta-classifiers (mac, 2026-10-28)

- Entropy control on the Stage 3 results: mapping beats it clearly (colour 0.62 vs 0.42,
  LSB 0.82 vs 0.45), reliance does not (colour Spearman 0.84 vs 0.82). With agnostic probes
  the reliance signal is "how confused is the model without its cue". New probes, above all
  `cue_partial` and tier 1, are meant to give a reliance signal entropy cannot reproduce.
- 9 fixed probe types in 3 tiers of cue knowledge (README → The detector). Examples:
  [colour](results/probes/examples_colour.png), [LSB](results/probes/examples_lsb.png).
- Meta-classifiers: logistic + ridge, MLP classifier + regressor, RF classifier + regressor,
  multi-task MLP; reliance tuned by Spearman. Cost at full size (Mac, 12 threads, one outer
  fold of 1,500 models × 640 features): RF ≈ 75 s, multi-task ≈ 50 s.

## Detector, single probe types (job 45094, 2026-10-29, dev seeds 0–15, 1,600 models per family)

Best of LR / MLP per cell; *ent* = entropy control; wρ = Spearman within each ρ level.
Full table: `results/detector/types/summary.md`.

| | colour map | ent | colour rel | ent | colour wρ | ent | lsb map | ent | lsb rel | ent | lsb wρ | ent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noise (t0) | 0.60 | 0.33 | 0.18 | 0.33 | 0.18 | 0.24 | 0.80 | 0.42 | 0.69 | 0.56 | 0.68 | 0.62 |
| mnist (t0) | 0.77 | 0.60 | 0.93 | 0.87 | 0.79 | 0.74 | 0.63 | 0.56 | 0.97 | 0.96 | 0.93 | 0.91 |
| smooth (t0) | 0.70 | 0.35 | 0.26 | 0.35 | 0.17 | 0.29 | 0.82 | 0.43 | 0.74 | 0.60 | 0.72 | 0.66 |
| mnist_noisy (t0) | 0.67 | 0.47 | 0.80 | 0.75 | 0.62 | 0.64 | **0.98** | 0.85 | 0.97 | 0.95 | 0.93 | 0.90 |
| rand_tint / rand_lsb (t1) | **1.00** | 0.94 | 0.96 | 0.94 | 0.86 | 0.80 | 0.93 | 0.71 | 0.98 | 0.96 | 0.94 | 0.92 |
| cued (t2) | 1.00 | 0.98 | 0.99 | 0.94 | **0.93** | 0.74 | 1.00 | 0.97 | 0.99 | 0.97 | 0.96 | 0.91 |
| cue_only (t2) | 1.00 | 0.94 | 0.91 | 0.75 | 0.77 | **0.54** | 0.93 | 0.55 | 0.78 | 0.64 | 0.75 | 0.73 |
| cue_partial (t2) | 0.97 | 0.77 | 0.93 | 0.90 | 0.80 | 0.77 | 1.00 | 0.90 | 0.98 | 0.97 | 0.94 | 0.93 |

Interpretation:
- **Mapping beats the entropy control for every probe type**, and a single tier-0 type is far
  above Stage 3's agnostic 0.62 / 0.82: colour mnist 0.77 (MLP), lsb mnist_noisy 0.98 (the
  small noise randomises the LSBs, so cue-free digits carry random bit-planes). Knowing only
  the cue type (tier 1) solves colour mapping (rand_tint 0.999).
- **Reliance still mostly does not beat entropy.** Gaps are 0.01–0.06 except where the probe
  carries the real cue with little digit evidence: colour cued (within-ρ 0.93 vs 0.74) and
  cue_only (0.77 vs 0.54), lsb cue_only (0.78 vs 0.64 overall). cue_partial, the type meant
  to fix this, does not (within-ρ 0.80 vs 0.77 colour, 0.94 vs 0.93 lsb).
- Entropy is not mapping-blind when a probe carries digit and cue together (rand_tint
  entropy 0.94, cued 0.98): agreement or conflict between digit and cue shows up as
  confidence. The control is cleanest on cue-free probes.
- Heads: MLP ≥ LR almost everywhere, except colour noise / smooth mapping (LR 0.60 / 0.70 vs
  MLP 0.43 / 0.56). rf / mtl (cued only) ≈ MLP; multi-task gives no gain.
- No error bars yet: differences of a few hundredths may be noise across 16 seeds.
- Runtime 462 min (~2× my estimate); tiers / cumulative have bigger inputs, so expect longer.

## Final evaluation on locked test seeds 16–19 (jobs 50291 tune + 50767 score, 2026-10-31)

Hyperparameters per head tuned once (leave-one-seed-out, dev seeds 0–15, tier 0 + logp), then
fixed; refitted on all 1,600 dev models, scored once on 400 test models per family (4
architectures). Full tables: `results/final/summary.md`. Mapping acc / reliance within-ρ
Spearman; entropy control (same head) in brackets.

| | colour LR | MLP | RF | MTL | lsb LR | MLP | RF | MTL |
|---|---|---|---|---|---|---|---|---|
| tier 0 | 0.81 / 0.68 [0.69] | 0.85 / 0.76 [0.70] | 0.81 / 0.78 [0.75] | 0.86 / 0.75 [0.64] | 1.00 / 0.80 [0.90] | 0.97 / 0.86 [0.89] | 0.97 / 0.92 [0.90] | 1.00 / 0.83 [0.86] |
| tier 1 | 1.00 / 0.80 [0.70] | 1.00 / 0.89 [0.76] | 1.00 / 0.88 [0.84] | 1.00 / 0.91 [0.77] | 0.92 / 0.81 [0.87] | 0.94 / 0.88 [0.87] | 0.79 / 0.92 [0.88] | 0.96 / 0.83 [0.86] |
| tier 2 | 1.00 / 0.85 [0.75] | 1.00 / 0.94 [0.88] | 1.00 / 0.93 [0.86] | 1.00 / 0.94 [0.83] | 1.00 / 0.80 [0.87] | 1.00 / 0.90 [0.90] | 1.00 / 0.94 [0.92] | 1.00 / 0.87 [0.90] |

Chosen: MLPs hidden 64 (smallest in grid) with reliance alpha 10 (largest), MTL hidden 64,
ridge alpha 316, RF max_features 0.1–0.3 / sqrt. Several picks sit at a grid edge.

95 % intervals (two-stage seed bootstrap, `results/final/bootstrap_*.csv`, figures in
`results/final/figures/`, one-page summary `results/final/RESULTS.md`): tier-0 colour mapping
intervals ≈ ±0.05 and within-ρ reliance ≈ ±0.1–0.15, so only gaps of that size are real.
Paired logp − entropy, within-ρ: colour tier 0 not significant except RF (+0.04); colour tiers 1–2
significant for every head (+0.04 to +0.15); LSB only RF significant (tiers 1–2, +0.03), LR
significantly worse at tier 0 (−0.10). Mapping logp > entropy significant everywhere except colour
tier-0 RF and colour tier 2 (ceiling). Heads: LR significantly below ≥ 2 other heads on reliance at
every tier; MLP / RF / MTL mostly within noise.

Interpretation:
- **Test agrees with dev CV**: same orderings; colour tier-0 mapping is a bit higher on test
  (0.81–0.86 vs 0.72–0.79), within-ρ reliance similar or a little lower. Only 4 test
  architectures, so differences of a few hundredths are within noise (no CIs yet).
- **Mapping**: tier 0 already 0.81–0.86 colour / 0.97–1.00 LSB; tier 1 solves colour; tier 2
  solves both. LSB tier 1 alone (rand_lsb) is *worse* than tier 0 (RF 0.79: cnn/mlp targets).
- **Reliance vs entropy**: colour — logp beats entropy at every tier for MLP/RF/MTL, clearly
  from tier 1 (MTL 0.91 vs 0.77, tier 2 0.94 vs 0.83). LSB — entropy matches or beats logp at
  tiers 0 and 1 for LR/MLP/MTL; only RF is slightly ahead (0.92 vs 0.90; tier 2 0.94 vs 0.92).
  So for LSB, the reliance signal is essentially model confidence even with cue knowledge.
- Entropy is not mapping-blind (colour tier 0 RF entropy 0.79, LSB 0.75–0.81).
- Per target: colour LR target hardest at tier 0 (0.45–0.60); LSB ResNet reliance Spearman is
  noise (reliance ≈ 0; −0.41 to 0.78).
- Best overall: MTL / MLP for colour, RF for LSB reliance; LR consistently lowest on reliance.

## Detector, tiers + cumulative (jobs 45095 / 45096, 2026-10-29/30, dev seeds 0–15)

Mapping acc / reliance within-ρ Spearman, logp; entropy control (same head) in brackets.
Full tables: `results/detector/{tiers,cumulative}/summary.md`.

| | colour LR | MLP | RF | MTL | lsb LR | MLP | RF | MTL |
|---|---|---|---|---|---|---|---|---|
| tier 0 | 0.73 / 0.72 [0.78] | 0.78 / 0.78 [0.73] | 0.72 / **0.84** [0.82] | **0.79** / 0.74 [0.69] | 0.98 / 0.89 [0.90] | 0.98 / 0.94 [0.91] | 0.97 / **0.95** [0.94] | 0.98 / 0.92 [0.92] |
| tier 1 | 1.00 / 0.75 [0.77] | 1.00 / 0.86 [0.80] | – | – | 0.91 / 0.89 [0.91] | 0.93 / 0.94 [0.92] | – | – |
| tier 2 | 1.00 / 0.82 [0.81] | 1.00 / 0.94 [0.87] | – | – | 1.00 / 0.90 [0.90] | 1.00 / 0.96 [0.95] | – | – |
| tier 0+1 | 1.00 / 0.76 [0.78] | 1.00 / 0.87 [0.80] | – | – | 0.99 / 0.89 [0.92] | 0.98 / 0.94 [0.93] | – | – |
| tier 0+1+2 | 1.00 / 0.82 [0.83] | 1.00 / 0.79 [0.87] | – | – | 1.00 / 0.90 [0.92] | 1.00 / 0.96 [0.95] | – | – |

Interpretation:
- **Mapping without cue knowledge (tier 0)**: colour 0.72–0.79, LSB 0.97–0.98 (chance 0.25),
  all well above entropy (0.52–0.66 / 0.82–0.88). Combining the four tier-0 types adds little
  over the best single type (colour mnist 0.77, lsb mnist_noisy 0.98).
- **Knowing the cue type (tier 1) solves colour mapping** (1.00); tier 2 adds nothing more.
- **Reliance at tier 0 does not beat the entropy control** for any head (colour within-ρ
  0.72–0.84 vs 0.69–0.82; LSB 0.89–0.95 vs 0.90–0.94): the agnostic reliance signal is
  confidence. Only colour tier 1–2 with the MLP shows a gap (0.86 / 0.94 vs 0.80 / 0.87).
- **Heads differ by a few hundredths.** RF has the best tier-0 reliance (0.84 / 0.95), MTL /
  MLP the best colour mapping (0.79 / 0.78); LR is consistently lowest on reliance. The MLP
  gets worse with the biggest input (colour tier 0+1+2, 2,560 features: 0.79 vs 0.87 for
  tier 0+1), so more probes are not automatically better for it.
- Per target (tier 0): the colour LR target stays hardest (mapping 0.38–0.52); every other
  target ≥ 0.62 colour, ≥ 0.89 LSB. ResNet LSB reliance ranks are noise (reliance ≈ 0).
- Run time 14 h per job (≈ 4× the estimate). No error bars yet.

## Learned-probe timing pilot (job 82277, gnode090, 2026-11-15)

Whole-node job, 4 configs in parallel (EPOCHS=1, LIMIT=200 training/validation models), all four
GPUs OK (driver 570.211 node; the single-GPU failures were on driver-595 nodes, see CLAUDE.md).
- 1 epoch = 4.7-4.8 s on a 2080 Ti (120 colour / 200 LSB differentiable models + validation).
- Whole run incl. loading + full comparison (2,000 models x 7 probe sets x 4 heads x 2 variants):
  8 min (LSB), 14 min (colour; slower because the HOG lr/svm compute HOG on every probe set).
- Learned probes after 1 epoch are far below random probes (colour mapping 0.31-0.42 vs 0.67-0.81;
  LSB 0.62-0.73 vs 0.96-0.99): expected, the probes have barely moved from their initialisation
  (near-grey for the generator). Not a result, only a check that the pipeline runs.
- Estimate for the full runs (k = 64, 50 epochs max, all training models): ~30-40 s/epoch ->
  <= 25-35 min training + ~3 min loading + 8-14 min comparison = ~35-50 min per run; the 4 runs in
  parallel on one node ~50 min.
- Decided next (user, 2026-11-16): 24 runs in `configs/learned_runs/all.txt` — 4 main + probe-init
  seeds 1, 2 + no quantisation + k = 16 / 128. Estimate ~4.5-5.5 h on one whole node (6 rounds of 4).
- Job 84094 (first try of the 24 runs) landed on gnode069, whose GPU 0 has crashed; that breaks
  /dev/nvidia-uvm (EIO) and so CUDA on the whole node. No run started. Resubmit excluding gnode066,
  gnode069, gnode076 (RESUBMIT=3 handles further bad nodes). Admins to be told about the dead GPUs.

## Learned probes, 24 runs (job 84109, gnode070, 2026-11-16; validation seeds 16-19)

All 24 runs OK in 2 h 53 min. Tables: `results/learned/SUMMARY_eval_s16-19.md`
(`scripts/summarise_learned.py`), probe images `results/learned/probes_{colour,lsb}.png`.
Seeds 16-19 also picked the stopping epoch, so these numbers slightly favour learned probes; the
clean test (seeds 20-23) is still to come.
- **Colour, generator: clear win on mapping.** 0.97-0.99 (all heads, sd over 3 init seeds <= 0.015)
  vs 0.67-0.81 for random_mix and 0.72-0.85 for the best single random type (mnist), and above the
  locked-test tier-0 result with 4x as many fixed probes (0.81-0.86). Reliance slightly better
  (ρ 0.86-0.93 vs 0.85-0.92; within-ρ 0.66-0.84 vs 0.67-0.79). Transfers to the HOG lr/svm models it
  never trained through (mapping 0.95 / 1.00). Already 0.97 at k = 16 (random at k = 128: 0.79-0.83);
  0.998 at k = 128. The probes turn into saturated coloured strokes on black: the generator found the
  colour cue without being told the cue type (tier 0 knowledge).
- **Colour, direct: fails** (mapping 0.58-0.67, reliance ρ 0.31-0.63, below random). The pixels
  barely move from their noise start at ProbeGen's lr 3e-4 (fixed, no tuning), so this mostly says
  "unstructured pixel probes don't train at this lr", consistent with ProbeGen's argument, but the
  lr confound must be stated.
- **LSB, both variants: worse than random** (mapping 0.84-0.85 vs 0.96-0.99; reliance 0.74-0.89 vs
  0.88-0.95). The whole mapping gap is the SVM kind: learned probes give chance mapping (0.25) on the
  LSB SVMs and ~1.0 on every other kind (4 x 1.0 + 0.25)/5 = 0.85. The RBF-kernel SVMs are flat far
  from the training images, so probes that drift off the MNIST manifold get constant outputs and no
  gradient; random mnist / mnist_noisy probes stay near the data.
- **Ablations:** no quantisation changes nothing (colour gen 0.993 vs 0.990; LSB within noise);
  k matters for colour gen (0.97 / 0.99 / 0.998 at 16 / 64 / 128), LSB flat at 0.85 (SVM ceiling).
- Entropy control is far below the logp descriptor on mapping for every learned set (as with fixed
  probes).
- **Checked against the paper (arXiv 2410.10811v2, App. C):** same latent size (32), lr (3e-4),
  batch (32), no activations, joint training. Differences: their image generator is a DCGAN stack of
  5 (32x32 Wild Park) or 6 transposed convs, each doubling size and halving channels, last layer 16
  input channels, no FC layer; ours is FC(32 -> 64x7x7) + 2 size-keeping 3x3 ConvT + 2 doubling ConvT
  (widths 64/64/64/32). Their reader is a 6-layer MLP (hidden 256); ours a 1-hidden-layer (128)
  two-output head. They train 30-150 epochs; we 50 with early stopping. The paper names no optimizer
  and no output clamp; our Adam, head weight decay 1e-2 and the [0,1] clamp + uint8 rounding are ours.
  Describe ours as "ProbeGen-style, adapted to 28x28", not a reproduction.
- **Paper-architecture runs (post-hoc; job 84823, gnode088, 66 min, 10/10 OK; seeds 16-19).**
  Variant `probegen` = the paper's 5 doubling ConvT (32 -> 128 -> 64 -> 32 -> 16 -> 3, centre crop 28);
  `--head-layers 5 --hidden 256` = the paper's 6-layer reader. Tables in `SUMMARY_eval_s16-19.md`.
  - *Paper generator + our 1-layer reader* (1 seed): colour mapping 0.975-0.995, reliance ρ 0.89-0.94,
    within-ρ 0.72-0.84, a little above our generator on every head (0.966-0.989 / 0.86-0.93 / 0.66-0.84);
    HOG-LR kind 0.97 / 0.88 vs 0.95 / 0.73. LSB the same as ours (0.83-0.85).
  - *Any generator + the 6-layer reader, colour: training never started.* Loss flat at 2.39 = ln 4 + 1
    (chance on both tasks) from epoch 0, validation mapping exactly 0.25, early stop at epoch 11-22;
    the evaluated probes are still the starting ones (mapping 0.29-0.44, below random). Cause: the
    starting probes carry almost no signal for colour (the paper generator's 64 starting probes are
    nearly identical: mean difference between probes 0.5 grey levels vs 11.4 for ours, because the
    ConvT biases dominate), and a deep reader with weight decay 1e-2 settles on a constant answer
    before the probes can move; the 1-layer reader escapes the plateau after ~10 epochs. This is an
    optimisation failure in our setting, not evidence against the paper's design.
  - *LSB with the 6-layer reader trains normally* (0.83-0.85; random probes already carry LSB signal).
  - *Retry (post-hoc; job 85500, gnode090, 33 min, 4/4 OK; seeds 16-19):* `configs/learned_runs/probegen_retry.txt`,
    colour, 6-layer reader, all 50 epochs run (`--patience 50`, best validation epoch kept), weight
    decay 1e-2 vs 0. **Weight decay is the whole story.**
    - *With weight decay 1e-2 (both generators): still stuck.* Loss 2.387 for all 50 epochs, validation
      mapping 0.25 throughout; from epoch 16-17 the reader's reliance output is constant (Spearman NaN).
      Best epochs are 2 and 20 (scores 0.17 / 0.14), eval mapping 0.28-0.45, reliance ρ 0.04-0.55,
      the same as the early-stopped runs. Patience was not the problem.
    - *Without weight decay, our generator: works.* Loss leaves 2.39 at epoch 3 (2.33), then follows
      the 1-layer-reader curve about 3 epochs behind (validation mapping 0.91 at epoch 12, 0.996 at
      21). Best epoch 41, score 0.884 (ours: 0.896-0.914). Eval mapping / ρ / within-ρ: mlp 0.985 /
      0.886 / 0.753, rf 0.968 / 0.899 / 0.756, lr 0.988 / 0.824 / 0.649, mtl 0.990 / 0.873 / 0.729.
      That is level with our 1-layer reader on mapping and 0.01-0.08 lower on reliance (1 seed).
    - *Without weight decay, paper generator: escapes, but slowly and only partly.* Loss also leaves
      2.39 at epoch 3, but only reaches 1.06 by epoch 50 (our generator: 0.10). Best epoch 44, score
      0.540. Eval mapping 0.68-0.71, ρ 0.27-0.58, within-ρ 0.26-0.41 (mlp 0.677 / 0.324 / 0.277, rf
      0.705 / 0.577 / 0.405). Mapping is about random_mix level (0.67-0.81), reliance far below it
      (random_mix ρ 0.85-0.90), and far below the paper generator with our reader (0.975-0.995 / 0.89-0.94).
      Its probes collapse onto one repeated pattern (green/yellow grid on black, plus a few blue
      blobs; 13% of probe pairs differ by < 5 grey levels): the generator's near-identical start
      survives training. Our generator's probes are sparse, varied yellow/red strokes on black.
      Sheet: `results/learned/probes_colour_paper_reader_retry.png`.
    - *For the report:* the colour failure of the paper's 6-layer reader comes from combining it with
      our head weight decay (1e-2, our addition: the paper names none), not from too few epochs. Without
      it, our generator + 6-layer reader matches our main setup. The paper generator needs more than 50
      epochs, or a more varied start, under a deep reader. The main results keep the 1-layer reader. All
      of this is post-hoc, 1 seed per setup, validation seeds 16-19 only.
  - **Decision (user, 2026-11-16): keep the 1-layer reader** (hidden 128, weight decay 1e-2) for all
    main learned-probe results; the 6-layer reader and paper-generator runs are reported as post-hoc
    ablations.
  - The LSB-SVM blind spot (mapping 0.25 on SVMs) is the same for every architecture and reader: it is
    not an architecture problem.
- Ideas (post-hoc, would be new runs): start probes from MNIST images or keep a few MNIST probes
  (fixes the LSB-SVM blind spot); give the direct variant its own lr. Not run: needs a user decision.

## Test zoo 2, seeds 20-23 (job 85720, gnode088, 2026-11-16)

960 / 960 models in `artifacts/zoo_test2` (Ada), 40 min of training, 63 min in total, all 4 GPUs
passed the check. Zoo-level reliance matches the main zoo for every kind (means within 0.02, similar
sd; e.g. colour cnn 0.385 vs 0.379, lsb svm 0.595 vs 0.598, lsb resnet 0.011 vs 0.017), so the new
seeds are a fair test set. Summary: `results/zoo_test2/`. No probes or detector run on it yet.
Next: the one-time scoring `slurm/eval_test2.sbatch` when the user decides all learned runs are final.

## CIFAR-10 extension (plan, 2026-11-16, user-approved)

Professor's suggestion. User decisions: everything on the Cloud Run RTX PRO 6000; neural targets only
(cnn, mlp, resnet_linear: classical ones would leave the GPU idle); zoo + meta-classifier (learned
probes not in scope yet). Defaults taken from my recommendations (user said "alright then"):
grayscale + centre crop 32 -> 28 so the colour cue and every shape stay as on MNIST; classes
airplane+automobile, bird+cat, deer+dog, frog+horse, ship+truck; same cues and mappings.
Zoo: dev seeds 0-7 + locked test 16-19 = 1,728 models. Estimated ≈ $15-30 in total.
Order: check -> pilot (stage 1 + ρ sweep, pilot seeds 100-102) -> **user picks the CIFAR ρ grid** ->
zoo -> descriptors -> tune (dev) -> test (once). Hyperparameter samplers unchanged; the pilot shows
whether CIFAR models hit the 15/30-epoch caps (MNIST median 8 of 15).

**Mac smoke test (2026-11-16, real CIFAR, ρ = 0.99, see log.md):** data checks pass. At ρ = 0.99 the
colour models are pure shortcut (acc A 0.99 = ρ, acc B 0.20 = chance, reliance 0.79 = the maximum),
so the CIFAR colour grid must go far below MNIST's 0.95-0.998 (the pilot sweeps 0.2-1.0). LSB is
weaker: CNN reliance 0.12 (it learns shape, acc B 0.69), MLP 0.60. Both LSB models used all 15 epochs
(the cap), so the pilot should check whether the cap limits LSB learning before the grid is fixed.

## CIFAR pilot (Cloud Run, executions cifar-d9p5x check + cifar-n6q2g pilot, 2026-11-16)

Check: RTX PRO 6000 OK, data checks pass in the container. Pilot: stage 1 24/24 + stage 2 198/198 ok,
7.7 min for stage 2 on one GPU (4 models at a time); ≈ 13 min and well under $1 in total.
Summaries: `results/cifar/pilot_stage{1,2}/`.
- **Stage 1 (cue only):** colour learned by every kind (1.00). LSB alone: CNN 0.20 and ResNet 0.20
  (not learned), MLP 0.70 ± 0.36 (2 of 3 seeds). On MNIST every kind except ResNet learned LSB alone.
- **Stage 2 (reliance vs ρ, mean of 3 seeds):** colour rises smoothly from ρ 0.4 and saturates at
  ≈ 0.80 (the maximum, 1 − 0.2) by 0.98 for cnn/mlp, by 0.998 for resnet. LSB cnn/mlp rise from 0.6-0.8
  to 0.58-0.78 at ρ 1 (so with shape present the CNN does use LSB, although it cannot learn it alone);
  LSB ResNet never uses LSB (reliance 0.00 at every ρ, as on MNIST).
- **Epoch cap:** LSB mlp hit the 15-epoch cap in 23/33 runs, LSB cnn 10/33; colour rarely (≤ 6/33).
- **Grid (user decision 2026-11-16): {0.6, 0.8, 0.9, 0.95, 0.98} + 1.0**, and cnn / mlp epoch cap 15 → 30
  for CIFAR only (`zoo/run.py:DATASET_OVERRIDES`). Pilot reliance at the grid points: colour reliance ≈ 0.16-0.29 /
  0.35-0.54 / 0.49-0.68 / 0.59-0.75 / 0.67-0.78, LSB cnn+mlp ≈ 0.01-0.09 / 0.19-0.29 / 0.34-0.43 /
  0.46-0.53 / 0.57-0.58 (pilot ran with cap 15; zoo LSB reliance may come out higher).
- **Zoo cost, re-estimated from the pilot:** 1,728 models ≈ 1 GPU-hour → ~25-30 min on 3 tasks, ≈ $5.

## CIFAR zoo + tuning (Cloud Run executions cifar-95grl, -rln2r, -sjt9m, -wvrsb, 2026-11-16)

Zoo: 1,728 / 1,728 ok in 30 min on 3 RTX PRO 6000 (≈ $5). Descriptors 864 + 864 models (500 s),
tuning on dev seeds 0-7 (480 dev / 240 test models per family; test seeds not touched).
`results/cifar/zoo/summary.md`, `results/cifar/final/chosen_hparams.json`.
- Colour reliance spreads as planned: 0.16-0.29 at ρ 0.6 → 0.68-0.78 at 0.98, 0.80 at 1.0; small
  seed sd (≤ 0.05).
- LSB: mlp 0.09 → 0.61 (sd ≈ 0.05); **cnn very seed-dependent** (0.29 ± 0.22 at 0.95, 0.56 ± 0.35 at 1.0),
  lower on average than the pilot at the same ρ (pilot 0.46 at 0.95, 3 seeds, cap 15); ResNet ≈ 0
  at every ρ (never uses LSB, as on MNIST and in the pilot).
- Shape accuracy (acc B at ρ 0.6): cnn 0.61-0.69, resnet 0.56-0.66, mlp 0.35-0.46.
- Tuned hyperparameters differ from MNIST's (e.g. colour mlp mapping alpha 0.1 / 64 units; lsb mtl
  hidden 256, λ 3). The tuning log records choices only, not CV scores; dev CV scores come from the
  optional `STAGE=dev` experiment.
- Next (user's call): score the locked CIFAR test seeds 16-19 once (`STAGE=test`).

## CIFAR dev CV, neural models only (cifar-qmdm4, tiers, dev seeds 0-7, 2026-11-16)

`results/cifar/detector/tiers_neural_only/` (superseded for the final protocol by the 5-kind zoo, kept
as a comparison). Leave-one-seed-out, 480 models per family, ρ = 1.0 excluded.
- Colour tier 0 / logp: mapping 0.85-0.94 (lr 0.94), reliance Spearman 0.93-0.94; entropy control
  mapping 0.68-0.74, reliance 0.89. Tier 1 and 2 solve mapping (1.00), reliance up to 0.985.
  Higher than MNIST's colour tier 0 (mapping 0.72-0.79), but MNIST also had lr/svm in the zoo.
- LSB tier 0 / logp: mapping 0.79-0.87 (rf best), reliance 0.83-0.86; entropy mapping 0.67-0.69,
  reliance 0.81-0.85 (RF entropy ≈ logp). Tier 1 is worse (mapping 0.62-0.67); tier 2 ≈ tier 0.
  Much lower than MNIST's LSB (0.97-0.98). By target: mlp 0.97 mapping, resnet 0.89 (yet reliance
  Spearman 0.13 — its reliance is ≈ 0 noise), cnn 0.53 / 0.72 (many CNNs ignore LSB).

## Learned probes: transfer test + LSB-SVM decision (2026-11-17)

- User decided: the LSB-SVM blind spot stays a stated limitation (no anchored-probe fix).
- Transfer test (user request): `configs/learned_runs/neural_only.txt`, LSB generator trained only through
  cnn / mlp / resnet_linear (early stopping on the same kinds), scored on all five kinds. Colour needs
  no run: colour lr / svm use HOG and were never trained through, and the colour main run already
  transfers to them (seeds 16-19, mlp head: lr 0.95, svm 1.00 mapping). Not run yet.
- Then the one-time test on seeds 20-23 (`eval_test2.sbatch`, 41 runs).

## CIFAR 5-kind zoo + dev CV (cifar-ddbdd retrain, -p4sjj, -zrz7n, -tz5cj, -ndsz9, 2026-11-16)

2,880 / 2,880 models (21 OOM retrains ok). Tuning redone on 5 kinds (800 dev / 400 test models per
family; `results/cifar/final/chosen_hparams.json` replaced). Dev CV: `results/cifar/detector/tiers/`.
- Classical reliance: colour lr 0.23 → 0.73 and svm 0.25 → 0.75 over ρ 0.6-0.98 (grid spreads them
  fine); lsb lr 0.35 → 0.78; **lsb svm ≈ 0.01 at every ρ** (raw-pixel RBF SVM never uses LSB on CIFAR).
- Tier 0 / logp: colour mapping 0.88-0.92, reliance Spearman 0.86-0.91 (entropy 0.67-0.76 / 0.81-0.87);
  lsb mapping 0.83-0.87, reliance 0.88-0.89 (entropy 0.67-0.75 / 0.83-0.90 — RF entropy ≥ logp).
  Adding classical lowered colour slightly (neural-only 0.85-0.94 / 0.93-0.94) and raised lsb
  (0.79-0.87 / 0.83-0.86). Tier 1/2 colour: mapping 1.00, reliance up to 0.988; lsb tier 1 worse
  (0.70-0.73), tier 2 0.83-0.85.
- By kind (headline lr head): lsb cnn mapping 0.44 (many CNNs ignore LSB), resnet / svm reliance
  Spearman 0.17 / 0.41 (reliance ≈ 0, nothing to rank).
- Next (user's call): CIFAR `STAGE=test` once.

## CIFAR final test, locked seeds 16-19 (cifar-r4lqp, 2026-11-17) — test seeds now spent

800 dev → 400 test models per family, scored once. `results/cifar/final/summary.md`.
- Colour tier 0 / logp: mapping 0.90-0.95, reliance Spearman 0.87-0.93; entropy 0.73-0.84 / 0.78-0.90.
- LSB tier 0 / logp: mapping 0.78-0.82, reliance 0.88-0.92; entropy 0.59-0.66 / 0.84-0.91.
- Agrees with dev CV (colour 0.88-0.92 / 0.86-0.91, lsb 0.83-0.87 / 0.88-0.89).

## CIFAR learned probes, validation seeds 16-19 (cifar-n2sp6, 15 runs, ~1 h, 2026-11-17)

Train dev 0-7, stop on 16-19 (so these numbers favour learned probes; clean test = seeds 20-23, pending).
`results/cifar/learned/SUMMARY_eval_s16-19.md`. Test zoo 20-23: 959/960 first (1 lsb lr OOM at 6 workers),
retrained with 2 workers; learn_test refused until complete (as designed).
- Colour generator: mapping 0.97-0.98 vs random_mix 0.82-0.89 and best random type 0.87-0.96 (smooth);
  reliance ρ 0.84-0.91 ≈ random (0.80-0.92); within-ρ lower than random (0.69-0.71 vs 0.75-0.86).
- Colour direct fails again (mapping 0.62-0.71), as on MNIST.
- LSB generator: mapping 0.86 vs random 0.65-0.76 — a clear win, unlike MNIST (where the LSB-SVM blind
  spot made learned < random). Reliance ρ 0.79-0.90 vs random 0.87-0.93 (no better; mlp/mtl worse).
  By kind (mlp head): cnn 0.76-0.80 mapping, resnet 0.55-0.65 (both mostly ignore LSB), lr 1.00, svm 0.92-0.95.
- LSB direct ≈ random_mix on mapping (0.64-0.70), worse on reliance.
- Transfer (neural-only training): mapping 0.72 vs 0.87; lr still 1.00, but **svm 0.38** (vs 0.92) and
  resnet 0.40 — on CIFAR the generator does need the classical SVMs in training to read them.

## CIFAR learned probes, clean test seeds 20-23 (cifar-q5vx6 retrain + cifar-f8cjw, 2026-11-17) — spent

15/15 runs scored once. `results/cifar/learned/SUMMARY_eval_s20-23.md`. Confirms validation:
- Colour generator mapping 0.95-0.98 vs random_mix 0.70-0.83, best random type 0.84-0.90 (smooth);
  reliance ρ 0.81-0.89 vs random 0.79-0.90 (tie or slightly lower).
- LSB generator mapping 0.85-0.87 vs random 0.63-0.76 / best type 0.71-0.78; reliance 0.80-0.88 vs
  0.86-0.91 (lower for lr/mlp/mtl, tie for rf).
- Direct fails for colour (0.56-0.63), ≈ random for LSB mapping; LSB direct + RF best reliance (0.93).
- Transfer (neural-only LSB): overall mapping 0.77 vs 0.86; svm 0.55 vs 0.95, lr 1.00 either way.

## MNIST learned probes, clean test seeds 20-23 (jobs 86436 + 86458, 2026-11-17) — test set spent

Neural-only runs (86436, gnode090, 17 min, 3/3 OK) chained the test (86458, gnode050, 104 min, 41/41
scored once). `results/learned/SUMMARY_eval_s20-23.md`. Validation results hold on the clean seeds:
- Colour generator mapping 0.96-0.99 (sd ≤ 0.007) vs random_mix 0.67-0.76, best random type
  0.73-0.83 (mnist); reliance ρ 0.86-0.92 vs random 0.85-0.91 (small gain or tie).
- Colour direct fails (mapping 0.61-0.68, reliance 0.35-0.61).
- LSB generator and direct: mapping 0.85-0.86 vs random 0.95-1.00, reliance 0.81-0.89 vs 0.93-0.97 —
  worse than random, entirely the LSB-SVM blind spot (svm mapping 0.25; every other kind 0.99-1.00).
- Paper architecture (post-hoc): paper generator + our reader 0.990; paper generator + 6-layer reader 0.33.
- Ablations: k 16 / 64 / 128 colour gen 0.963 / 0.988 / 1.000; no quantisation unchanged.
- Transfer (neural-only LSB): identical (0.847 vs 0.848 mapping, 0.83 vs 0.87 reliance); LSB svm 0.25 either
  way — on MNIST, training through the raw-pixel classical models adds nothing (unlike CIFAR: svm 0.55 vs 0.95).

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
| 2026-10-17 19:39 | 25384 | Zoo, seeds 0 1 2 3 | done | 960 ok, 0 failed (all seeds so far) | results/zoo/summary.md |
| 2026-10-17 20:21 | 25385 | Stage 3 mini detector | done | 960 ok, 0 failed zoo models | results/stage3/summary.md |
| 2026-10-18 14:26 | 26098 | Full zoo, seeds 0-19 | done | 4798 ok, **2 failed** (row said 0: workers died silently; reporting fixed) | results/zoo/summary.md |
| 2026-10-18 14:57 | 26291 | Full zoo, seeds 0-19 | done | 4800 ok, 0 failed (all seeds) | results/zoo/summary.md |
| 2026-10-28 19:54 | 45093 | Descriptors (k=64) | done | 4800 ok, 0 failed zoo models | artifacts/detector/ |
| 2026-10-29 03:36 | 45094 | Detector, types groups | done | dev seeds 0-15 | results/detector/types/summary.md |
| 2026-10-29 17:33 | 45095 | Detector, tiers groups | done | dev seeds 0-15 | results/detector/tiers/summary.md |
| 2026-10-30 07:50 | 45096 | Detector, cumulative groups | done | dev seeds 0-15 | results/detector/cumulative/summary.md |
| 2026-10-31 14:43 | 50291 | Final eval: tune (tier0/logp, LOSO) | done | dev seeds 0-15 | results/final/chosen_hparams.json |
| 2026-10-31 18:04 | 50767 | Final eval: test seeds 16-19 | done | test seeds 16-19 | results/final/summary.md |
| 2026-11-15 23:10 | 82277 | Learned probes, whole node: colour:generator colour:direct lsb:generator lsb:direct / k=64 | done | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-16 10:05 | 84094 | Learned probes, whole node: configs/learned_runs/all.txt | exit 3 | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-16 13:04 | 84109 | Learned probes, whole node: configs/learned_runs/all.txt | done | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-16 11:05 | 84823 | Learned probes, whole node: configs/learned_runs/probegen.txt | done | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-16 18:58 | 85500 | Learned probes, whole node: configs/learned_runs/probegen_retry.txt | done | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-16 14:59 | 85720 | Test zoo 2 (artifacts/zoo_test2), seeds 20 21 22 23 | done | 960 ok, 0 failed (expect 960) | results/zoo_test2/summary.md |
| 2026-11-17 01:57 | 86436 | Learned probes, whole node: configs/learned_runs/neural_only.txt | done | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-17 03:42 | 86458 | Learned probes, FINAL TEST on seeds 20-23 (41 runs) | done | test seeds 20-23 (scored once) | results/learned/SUMMARY_eval_s20-23.md |
| 2026-11-19 15:08 | 92739 | Explanations: attribution saliency cue_matrix | done | dev seeds | results/explain/*/summary.md |
| 2026-11-20 02:24 | 94030 | CelebA prepare | done | - | results/celeba/data/stats.md |
| 2026-11-20 02:32 | 94031 | CelebA features | done | - | artifacts/celeba/features/ |
| 2026-11-19 21:48 | 94032 | CelebA pilot | done | - | results/celeba/pilot/summary.md |
| 2026-11-20 01:10 | 94123 | CelebA head zoo | done | - | results/celeba/heads/summary.md |
| 2026-11-20 12:29 | 94124 | CelebA fine-tuned zoo | done | - | results/celeba/finetune/summary.md |
| 2026-11-20 13:12 | 94125 | CelebA meta-classifiers | done | - | results/celeba/meta/test/summary.md |

## Explanations, Grad-CAM-style (code written 2026-11-19; post-hoc, dev seeds only)

Three scripts, not yet run at full size (`sbatch slurm/explain.sbatch` for MNIST; Cloud Run `STAGE=explain` for CIFAR):
1. `explain_attribution.py`: which probe types and class outputs the heads use (gradient × input for lr/mlp/mtl,
   seed-grouped permutation for all 4 heads; tiers 0-2).
2. `explain_saliency.py`: d log p(mapping) / d pixel on the learned generator probes (head refit on dev models).
3. `explain_cue_matrix.py`: each model's cue → class matrix from the tier-2 cue_only probes (all kinds, ρ incl. 1.0).

Mac smoke runs only (MNIST, a few seeds; not results):
- Cue matrix, seed 0 (240 models): colour gives clean near-permutations as ρ rises for CNN/MLP. ResNet/LR rows are
  dominated by one class at low ρ. The mapping read off the matrix is right for 0.97 of colour models. On LSB only
  MLP/LR/SVM read right; CNN ≈ chance and ResNet = 0.25 (it never uses LSB).
- Saliency, seeds 0-1: the head's mapping is carried by a few probes (top-8 of 64 hold ~50 % of |grad|, uniform 12.5 %).
  CNN/MLP/LR gradients sit on the image border (pixels that are always black in training), so the figure also shows
  |grad × pixel|. LSB SVM gradient is exactly 0: the same blind spot as in the learned-probe training.
- Attribution, small cache from seeds 0-3: on LSB tier 0, `mnist_noisy` carries the most mapping attribution
  (0.35-0.40); shuffling `mnist` destroys within-ρ reliance (drop 0.46-0.66) but barely mapping. That is consistent
  with the earlier per-type results.

### CIFAR explanations (Cloud Run cifar-q5sjj, 2026-11-19, 36 min ≈ $2; dev seeds 0-7, post-hoc)

`results/cifar/explain/{attribution,cue_matrix}/`, `results/cifar/learned/{colour,lsb}_generator_k64/saliency_mtl/`.
- **Cue matrix:**
  - Colour: reading the mapping off the matrix (no training) is right for 0.96 of models on the main grid. That is
    1.00 for mlp/lr, 0.98 cnn, 0.99 svm, and 0.83 resnet (0.50 at ρ 0.6, rising to 1.00).
  - LSB: 0.61 overall. mlp 0.99 and lr 1.00, cnn 0.59 (rising with ρ), resnet 0.22 and svm 0.25 (chance: the CIFAR
    LSB SVMs and ResNets have reliance ≈ 0, so there is nothing to read).
  - cue_follow tracks reliance: Spearman 0.79 colour / 0.85 LSB overall, and 0.70 / 0.82 within ρ. So the matrix is
    a direct, readable picture of how much each model uses the shortcut (tier-2 knowledge).
- **Saliency (learned generator probes):**
  - Top-8 of 64 probes carry 0.29 (colour) / 0.34 (LSB) of |grad|; uniform is 0.125. That is less concentrated than
    MNIST (~0.5).
  - Unlike MNIST, the LSB SVMs have a non-zero gradient here. Their reliance is ≈ 0, though.
- **Attribution, tier 0:**
  - Colour: `smooth` carries the most mapping attribution (0.38-0.41), and shuffling it costs 0.41-0.51 mapping
    accuracy. Shuffling `mnist` (CIFAR images) leaves mapping nearly intact but destroys within-ρ reliance
    (drop ~0.5).
  - LSB: `mnist` + `mnist_noisy` dominate (≈ 0.8 of attribution). RF instead leans on `smooth`.
- **Attribution, tier 2:**
  - Colour: `cued` decides the mapping, while `cue_partial` decides reliance for lr/mlp/mtl (drop 0.71-0.83).
  - Tier-1 tables have one probe type, so their shuffle drop is just down to chance. They are not informative.

### Class visualisation demo (mac, 2026-11-19; post-hoc, dev seed 0, mapping 0)

`scripts/class_visualisation.py` → `results/explain/class_vis/`. One MNIST test image (class 0, blue tint) is pushed
towards each class by gradient ascent through a frozen model.
- **Plain ascent** (L2 pull to the start): every model reaches p ≈ 1.00 for every class after changing pixels by only
  about 0.4-2.4 %, mostly on the always-black border. These are adversarial examples, not explanations. On LSB the
  ResNet needs the biggest change (≈ 2.4 %, ~1,100 LSB flips): it does not use LSB, so it flips through visible noise.
- **Jitter + blur + TV** (`--robust`): the digit is wiped out, and what remains is a wash or blob in the colour of
  the target class's cue. That is clearest for MLP ρ 0.998 (blue / red / purple / green / orange) and CNN ρ 0.998
  (dark washes of the same colours), and it still scores p = 1.00. ResNet ρ 0.95 gives noise without a clear colour.
- Caveat: the blur also erases thin strokes, so the robust images are closer to "from scratch" visualisations than
  edits of the start digit.

## CelebA real-shortcut zoo (code written 2026-11-19, mac; not run)

Target Smiling; planted attribute ∈ {Male, Eyeglasses, Bangs, Black_Hair} × direction ± = 8 mappings
(chance 0.125). Reliance = acc A − acc B on the full official test split (max 0.5).

| Part | Count | Detector use |
|---|---|---|
| Head zoo: 3 backbones × lr/svm/mlp × 8 mappings × 6 ρ × seeds 0–19 | 8,640 | 5,760 dev + 1,440 test on the main grid |
| Fine-tuned ResNet-50: 8 × 6 ρ × seeds 0–7, 16–19 | 576 | 320 dev + 160 test |
| Pilot: 9 kinds × 8 × 9 ρ × seeds 100–102 | 1,944 | never (sets the ρ grid) |

Verified: 167 unit tests; the whole CLI chain (prepare → features → pilot → heads → finetune → meta
build/dev/tune/score-test, second score refused) and the CPU sbatch files on synthetic CelebA with a
tiny backbone. Not verified: GPU sbatch files on Ada (syntax only), real CelebA feasibility of every
(mapping, ρ) cell (prepare.py checks it and stops if one is short), real timings.

Ada setup (2026-11-20): official CelebA (202,599 images) in `artifacts/celeba`, all three backbones load.
Feasibility at n_val = 1000 failed for +Eyeglasses / val / ρ 1.0 (needs 500 smiling faces with glasses, 490
exist outside the probe pool) → `n_val` = 900, now every (mapping, split, ρ) cell fits (`results/celeba/data/stats.md`).
Proxies to keep in mind when reading detector errors: Male ↔ Wearing_Lipstick |φ| 0.79, Heavy_Makeup 0.67, No_Beard
0.52, so a planted Male correlation also plants these; Eyeglasses, Bangs and Black_Hair have no proxy above 0.25.

### CelebA pilot (job 94032, gnode066, 45 min, 1,944/1,944, 2026-11-20; pilot seeds 100-102)

Mean reliance (max 0.5), all 9 backbone × head kinds pooled by planted attribute:

| attribute | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 0.95 | 0.98 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| Male | 0.000 | 0.008 | 0.031 | 0.076 | 0.162 | 0.235 | 0.312 | 0.356 | 0.411 |
| Eyeglasses | 0.000 | 0.007 | 0.033 | 0.080 | 0.164 | 0.241 | 0.316 | 0.353 | 0.411 |
| Bangs | 0.000 | 0.005 | 0.020 | 0.050 | 0.102 | 0.147 | 0.189 | 0.205 | 0.236 |
| Black_Hair | 0.000 | 0.005 | 0.018 | 0.045 | 0.092 | 0.134 | 0.167 | 0.185 | 0.202 |

What this means:
1. **Every kind uses the planted attribute**, smoothly in ρ: ≈ 0 at 0.5-0.6, rising from 0.7, per-kind mean
   0.28-0.35 at ρ = 1.0. No flat kind (unlike ResNet on LSB on MNIST).
2. **Attributes differ:** Male and Eyeglasses reach ≈ 0.41 at ρ 1.0, Bangs / Black_Hair only ≈ 0.2-0.24 (inference, untested: the
   hair attributes may be less linearly separable in frozen features). So reliance labels depend on
   the mapping, and the detector cannot read reliance off ρ alone.
3. **Backbones:** frozen CLIP heads have the best balanced accuracy at low ρ (≈ 0.90 vs ResNet-50 0.74-0.79,
   ViT 0.81) and fall the most; SVMs on ViT / CLIP rely the most. ResNet-50 features saturate earliest (0.28).
4. Worst-group accuracy falls from ≈ 0.7-0.88 to ≈ 0.25-0.33 at ρ 1.0: the shortcuts are real.

**ρ grid (decided 2026-11-20, MNIST rule, user asked for it while away):** every 5-value grid from the tested
ρ < 1.0 scored by the normalised entropy of the pilot reliance values over 8 bins on [0, 0.348]
(`results/celeba/pilot/rho_grid.md`, on Ada). Winner **{0.7, 0.9, 0.95, 0.98, 0.99}** (0.965); runners-up
{0.7, 0.8, 0.95, 0.98, 0.99} 0.963 and {0.8, 0.9, 0.95, 0.98, 0.99} 0.962; ρ = 1.0 stays the extra level.

### CelebA head zoo (job 94123, gnode066, 3 h 21 min, 8,640/8,640, 0 failed, 2026-11-20)

Mean reliance per kind over the chosen grid (± sd over mappings and seeds; `results/celeba/heads/summary.md`):

| kind | 0.7 | 0.9 | 0.95 | 0.98 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|
| clip_b32_lr | 0.016 | 0.090 | 0.141 | 0.206 | 0.248 | 0.325 |
| clip_b32_mlp | 0.016 | 0.091 | 0.143 | 0.214 | 0.262 | 0.331 |
| clip_b32_svm | 0.023 | 0.138 | 0.219 | 0.296 | 0.326 | 0.353 |
| resnet50_lr | 0.026 | 0.128 | 0.185 | 0.236 | 0.260 | 0.289 |
| resnet50_mlp | 0.031 | 0.148 | 0.202 | 0.246 | 0.267 | 0.288 |
| resnet50_svm | 0.030 | 0.142 | 0.193 | 0.232 | 0.247 | 0.264 |
| vit_b16_lr | 0.029 | 0.145 | 0.207 | 0.266 | 0.295 | 0.331 |
| vit_b16_mlp | 0.030 | 0.154 | 0.222 | 0.280 | 0.308 | 0.338 |
| vit_b16_svm | 0.040 | 0.195 | 0.260 | 0.304 | 0.320 | 0.336 |

By planted attribute (all kinds): Male 0.033 → 0.417, Eyeglasses 0.034 → 0.411, Bangs 0.021 → 0.237,
Black_Hair 0.019 → 0.205 (ρ 0.7 → 1.0). Agrees with the pilot to ~0.01 per cell (independent seeds 0-19 vs
100-102), so the grid spreads the labels as planned. Within-cell sd (0.04-0.13) comes mostly from the attribute.

### CelebA fine-tuned zoo (job 94124, gnode060, 5 h 49 min, 576/576, 0 errors, 2026-11-20)

All 4 GPUs passed the start-up check; every shard trained on CUDA (the CPU guard in `train_zoo.py` never fired).
`resnet50_ft` (± sd; `results/celeba/finetune/summary.md`):

| ρ | 0.7 | 0.9 | 0.95 | 0.98 | 0.99 | 1.0 |
|---|---|---|---|---|---|---|
| reliance | 0.031 ± 0.025 | 0.154 ± 0.079 | 0.224 ± 0.091 | 0.285 ± 0.096 | 0.311 ± 0.097 | 0.338 ± 0.095 |
| acc_b | 0.841 | 0.757 | 0.707 | 0.661 | 0.641 | 0.621 |
| worst group | 0.725 | 0.519 | 0.403 | 0.312 | 0.279 | 0.245 |

Fine-tuning ends in the same reliance range as the frozen heads (0.26-0.35 at ρ 1.0); the grid spreads it evenly.

### CelebA detector — locked test seeds 16-19 scored once (job 94125, gnode060, 42 min, 2026-11-20)

9,216 models → descriptors; 6,080 dev (seeds 0-15) / 1,600 test models, all 10 kinds. Hyperparameters tuned on
dev by leave-one-seed-out on tier 0 + logp (MNIST protocol; `results/celeba/meta/chosen_hparams.json`), refitted
on all dev models, scored once. **CelebA test seeds 16-19 are now spent.** `results/celeba/meta/test/summary.md`:

| probes | head | mapping (logp) | mapping (entropy) | reliance ρ_s (logp) | reliance ρ_s (entropy) | within-ρ (logp) | R² (logp) |
|---|---|---|---|---|---|---|---|
| tier0 | lr | 0.991 | 0.958 | 0.912 | 0.914 | 0.777 | 0.775 |
| tier0 | mlp | 0.992 | 0.962 | 0.968 | 0.963 | 0.876 | 0.945 |
| tier0 | rf | 0.986 | 0.963 | 0.978 | 0.960 | 0.878 | 0.953 |
| tier0 | mtl | 0.991 | 0.968 | 0.951 | 0.962 | 0.848 | 0.916 |
| tier1 | mtl | 0.995 | 0.963 | 0.977 | 0.954 | 0.871 | 0.964 |
| tier2 | mlp | 0.994 | 0.963 | 0.980 | 0.957 | 0.898 | 0.966 |

Baselines: mapping chance 0.125 (8 mappings); ρ-only oracle reliance Spearman 0.786.

Interpretation:
- **Mapping (which attribute, which direction) is nearly solved** from tier-0 probes: 0.986-0.992 for every head,
  0.94-1.00 per model kind (weakest: `resnet50_lr`, 0.94-0.98). Much easier than MNIST colour (0.81-0.86): the
  probes are real CelebA images that carry the attributes, so the planted attribute shows up directly.
- **The entropy control is strong here** (mapping 0.96-0.975, reliance 0.90-0.96), unlike MNIST colour. Likely
  reason (inference): Smiling is visible in the probes, so confidence on probes whose attribute agrees or
  disagrees with the smile already reveals attribute and direction. logp still wins on mapping by ~0.02-0.03 for
  every head and tier, and on reliance for the nonlinear heads (rf/mlp ~+0.01-0.02; LR is a tie). No CIs yet.
- **Reliance** is predicted well beyond ρ: Spearman 0.95-0.98 (nonlinear heads) vs 0.786 for a ρ-only oracle,
  and 0.85-0.90 within a single ρ. Higher tiers add little (tier 0 rf 0.978 ≈ tier 2 mlp 0.980).
- **Fine-tuned ResNet-50** models are detected as well as frozen-feature heads (mapping 0.98-1.00, reliance
  0.95-0.99), although no meta-classifier stage ever looked inside the fine-tuned weights.
- `centred` + LR collapses for reliance (0.47-0.51): the ridge α = 1000 was tuned on logp and is far too strong
  for centred features. A consequence of the fixed tuning protocol, not a property of the descriptor.

Open / next:
1. ✅ CelebA downloaded + `setup_celeba.sh` run on Ada.
2. ✅ Pilot + ρ grid {0.7, 0.9, 0.95, 0.98, 0.99} + 1.0.
3. ✅ Heads (94123), fine-tune (94124), meta + locked test (94125).
4. Optional (post-hoc on spent test seeds unless re-tuned on dev): bootstrap CIs from `predictions.csv`
   (as `final_report.py` for MNIST); per-attribute breakdown; slides.


## Open-world output (code written 2026-11-20, mac; post-hoc, MNIST dev seeds only)

Goal (user): name, for every class, the cue it relies on (any of 5^5 per-class answers, or one of 120
permutations) instead of choosing one of the 4 training mappings. Leave-one-mapping-out is a true
open-world test here: the 4 mappings are mutually deranged, so each (class, cue) pair belongs to one mapping.

**Zero-training readout from the cue→class matrices** (`scripts/openworld_readout.py matrix`, tier-2
cue_only probes, 1,600 models per family, main ρ grid; `results/openworld/readout/matrix/summary.md`):

| family | per-class (chance 0.20) | perm. | all 5 classes right | closed-world mapping |
|---|---|---|---|---|
| colour | 0.90 | 0.93 | 0.67 | 0.99 |
| lsb | 0.48 | 0.51 | 0.07 | 0.72 |

Interpretation: for colour the open-world answer is nearly free: the cue_only images already say which
class each colour drives, and accuracy climbs with ρ (0.80 at ρ 0.95 → 0.97 at 0.998). For LSB it works
only for models that read the LSB in a cue-only image without a digit (mlp 0.72, lr 0.62); cnn 0.33 and
resnet_linear 0.26 are near chance, so the 4-way mapping answer (0.72) hides a lot of guessing. The
closed-world decoder needs much less evidence than naming each class.

**Cue synthesis (trigger inversion)** (`scripts/invert_cues.py`): for each class, optimise inputs through
the frozen model so it says that class, using the learned-probe generator (weights frozen, fresh latents)
as the image prior; read the colour (chroma) or bit-plane off the result and compare it with the 5
candidate cues afterwards only. Modes: free (tier 0, nothing known) and stamp (tier 1: the cue type is
known, one pattern per class applied to clean digits). Local smoke run, dev seed 0, ρ 0.998, cnn/mlp:
colour stamp per-class 0.97 (all 5 right 0.88), colour free 0.65; LSB stamp 1.00 for mlp/lr/svm, LSB free
0.35. Full run (seeds 0-3, 8 configs) + the leave-one-mapping-out head: `slurm/openworld.sbatch`, not run yet.

## Class visualisation as a mapping predictor (job 95477, 2026-11-20; post-hoc, MNIST dev seeds 0-1)

User decision 2026-11-20: **Way 1 (per-class readout of the fixed probes / per-class head) is abandoned**; cue synthesis is
kept as an extension of the class-visualisation demo (`scripts/class_visualisation.py`). New: `openworld/class_vis.py`,
`scripts/class_vis_mapping.py`, `slurm/class_vis_mapping.sbatch` → `results/openworld/class_vis/`.

Setup: seeds 0-1 × 4 mappings × ρ {0.95, 0.99, 0.998}, every differentiable model (colour cnn/mlp/resnet 72, LSB +lr/svm
120). One grey (uncoloured) test digit per class pushed towards each class (200 Adam steps, L2 0.05; robust = + jitter,
blur, TV 0.003: the demo's settings), cue read off the rounded result, averaged over the 5 starts, decoded.

| family | variant | mapping (chance 0.25) | per-class (0.20) | perm. | all 5 |
|---|---|---|---|---|---|
| colour | plain | 0.86 | 0.53 | 0.59 | 0.11 |
| colour | robust | **0.96** | 0.58 | 0.81 | 0.10 |
| lsb | plain | **0.91** | 0.74 | 0.83 | 0.56 |
| lsb | robust | 0.47 | 0.30 | 0.32 | 0.06 |

By kind: colour robust cnn 1.00 / mlp 1.00 / resnet 0.88 mapping; LSB plain mlp, lr, svm 1.00 mapping (per-class 0.97-1.00),
cnn 1.00 (per-class 0.51), resnet 0.54.

Interpretation:
- Class visualisation predicts the mapping well with no meta-classifier and no zoo: 0.96 (colour, robust) and 0.91 (LSB,
  plain). Naming each class's cue on its own is harder (0.53-0.74), so part of the mapping accuracy comes from matching
  to the 4 known tables.
- The colour change is a faint tint (mean |change| 0.01 plain, 0.07-0.13 robust); the chroma readout still finds its
  direction. Robust helps colour (cnn/mlp mapping 1.00).
- For LSB the robust regularisers destroy the cue (blur mixes pixels, so LSBs become noise): plain is the right setting.
  Plain ascent flips exactly the bits the model reads: mlp/lr/svm recover all 5 bit-planes.
- ResNet stays weakest (it barely uses colour and ignores LSB), consistent with every earlier experiment.
- Needs gradients, so colour lr/svm (HOG) are not covered: white-box comparison, not a replacement for the black-box
  probe method.
## Anchored learned probes for the LSB-SVM blind spot (job 107368, gnode078, 22 min, 2026-11-29; post-hoc, val seeds 16-19)

Why the old learned probes were blind on the LSB SVMs (measured on the Mac): the SVM is an RBF kernel on StandardScaler-ed
raw pixels. Border pixels have a tiny scale, so any probe that is not digit-like (noise, generator output) lands so far
away that every kernel value is exactly 0: constant output, zero gradient, nothing to learn from. Real digits keep the
largest kernel at 0.7-0.9; they survive changes of ≤ 2/255 everywhere or 16/255 on the digit only.

Fix (user's suggestion, start from a class image): `anchored_direct` / `anchored_generator`. Each of the 64 probes =
a real grey validation digit (balanced over classes, rng key 81) + eps·tanh(r)·mask, r = per-pixel parameters
(probe lr 1e-2) or the linear generator. Otherwise the main protocol: train seeds 0-15, stop on 16-19, heads on 0-15,
scored on 16-19 (400 models). Runs `configs/learned_runs/anchored.txt`; probe sheet `results/learned/probes_lsb_anchored.png`.

Mapping accuracy (chance 0.25), logp, mean over the 4 heads (SVM: min-max over heads):

| probes | cnn | mlp | resnet | lr | svm | all |
|---|---|---|---|---|---|---|
| old learned, generator | 0.99 | 1.00 | 1.00 | 1.00 | 0.24 [0.24-0.25] | 0.85 |
| old learned, direct | 0.95 | 1.00 | 1.00 | 1.00 | 0.23 [0.19-0.25] | 0.84 |
| random_mix (fixed) | 0.93 | 1.00 | 0.99 | 1.00 | 0.93 [0.86-0.99] | 0.97 |
| random_noise | 0.90 | 1.00 | 0.85 | 1.00 | 0.23 [0.17-0.25] | 0.80 |
| **anchored direct, ε 2, anywhere** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** [1.00-1.00] | **1.00** |
| **anchored generator, ε 2, anywhere** | 1.00 | 1.00 | 1.00 | 1.00 | **1.00** [1.00-1.00] | **1.00** |
| anchored direct, ε 8, digit only | 0.45 | 0.38 | 1.00 | 0.39 | 0.60 [0.41-0.85] | 0.56 |
| anchored generator, ε 8, digit only | 0.47 | 0.37 | 1.00 | 0.39 | 0.68 [0.53-0.85] | 0.58 |

Reliance Spearman (same layout): old generator 0.83 all / 0.56 svm; random_mix 0.92 / 0.73; anchored ε 2 direct 0.95 / 0.93,
generator 0.95 / 0.95; digit-only 0.92 / 0.87-0.88. ResNet reliance stays low for every probe set (0.19-0.38): it barely
uses the LSB.

Interpretation:
- The blind spot is gone: with probes anchored on real digits, the SVM mapping goes from chance (0.24) to 1.00 with every
  head, and the SVM reliance correlation from 0.56 to 0.93-0.95. Every other kind stays at or reaches 1.00, so anchoring
  costs nothing elsewhere. Overall the anchored ε 2 probes beat the best fixed set (random_mix: 0.97 mapping, 0.92 reliance).
- Direct pixels and the generator end equal; the generator moves more pixels (59 % vs 25 % changed) but the budget is the
  same.
- Digit-only is the wrong mask (inference from the probe sheet): the planted LSB pattern covers the whole image, mostly
  background, and the cnn/mlp/lr models read it there; probes that cannot write background bits cannot imitate the cue,
  so those kinds drop to ~0.4. The SVM is only partly rescued.
- Caveat: validation seeds 16-19 chose the stopping epoch, so learned probes are slightly favoured over the untuned random
  sets. MNIST test seeds 20-23 are spent; scoring there would be a clean, post-hoc check.


## CelebA learned probes (job 107506, gnode065, 1 h 31 min, 2026-11-30; post-hoc, scored on spent seeds 16-19)

User (2026-11-30): no new CelebA test seeds; train on dev seeds, score on 16-19. Code: `celeba/learned.py`,
`scripts/celeba/learn_probes.py`, `slurm/celeba/learn_probes.sbatch`, runs `configs/learned_runs/celeba.txt`; rng key 75.
Timing pilot 107477 (1 epoch, 300 models, 2 min): ~2 s per step through all 3 backbones on a 2080 Ti.

How: the saved head models (lr / svm / mlp on frozen ResNet-50, ViT-B/16, CLIP features) are rebuilt as torch modules
(match the saved probe outputs to 2e-3). One step: 64 probes go through each backbone once, the 64 sampled heads give
the descriptors, the joint multi-task head's loss is back-propagated to the features, then through each backbone (chunks
of 16 probes) into the probes. Train on the head zoo's seeds 0-11 (4,320 models, main ρ grid), stop on dev seeds 12-15
(1,440; patience 8, at most 40 epochs). Fine-tuned ResNet-50s are not included (their weights were never kept).
Evaluation as the CelebA meta job: exported uint8 probes embedded with fp16 autocast and fed to every saved head
(numpy); the 4 detector heads with the CelebA chosen hyperparameters are fitted on dev seeds 0-15 (5,760 head models)
and score seeds 16-19 (1,440). Same comparison set as the fixed probes, so the numbers are directly comparable.
Anchors of the anchored variants = the 64 fixed tier-0 `faces` probes.

Seeds 16-19, full descriptor (logp), range over the 4 detector heads (lr / mlp / rf / mtl):

| probes (64 each unless noted) | best epoch | mapping (chance 0.125) | reliance Spearman | within-ρ |
|---|---|---|---|---|
| faces + learned pixels, ≤ 16/255 | 2 | 0.990-0.996 | 0.945-0.984 | 0.80-0.90 |
| faces + learned pixels, ≤ 48/255 | 2 | **0.996-1.000** | 0.945-0.985 | 0.80-0.90 |
| faces + generator change, ≤ 32/255 | 22 | 0.990-0.997 | 0.939-0.985 | 0.79-0.89 |
| generator from scratch | 36 | 0.928-0.960 | 0.821-0.940 | 0.67-0.80 |
| fixed `faces` (= start of the anchored runs) | – | 0.979-0.988 | 0.916-0.979 | 0.76-0.88 |
| fixed tier 0 (4 types, 256 probes) | – | 0.987-0.991 | 0.918-0.978 | 0.77-0.88 |
| generator before training | – | 0.25-0.32 | 0.13-0.31 | 0.22-0.33 |

How far the anchored probes moved (out of 255): mean |change| 0.55 / 1.47 / 3.57, max 6 / 13 / 26 for ε 16 / 48 /
32-generator, so none used its full budget; the change is invisible at ×4 (probe sheets `results/celeba/learned/*/probes.png`).
Generator probes are low-contrast near-flat colour fields (pixel range 56-202).

Interpretation:
- **Anchored learned probes are the best CelebA probe set so far**, but the margin is small because fixed faces already
  reach 0.98-0.99 mapping. ε 48: mapping 0.996-1.000 vs 0.979-0.988 for the same faces unchanged, with 64 probes instead of
  tier 0's 256. Reliance gains are clearest for the linear detector (0.945 vs 0.916) and ≈ +0.005 for the others.
- The useful change is tiny (≤ 13/255 for direct pixels) and is found within 3 epochs: the faces already sit where the
  models disagree, and a small nudge sharpens how each model's smile score depends on the planted attribute.
- **The generator from scratch learns a lot** (mapping 0.25-0.32 → 0.93-0.96) but stays below real faces, as on MNIST
  colour before anchoring: flat colour fields cannot show glasses, fringes or gender. Real-image anchors matter.
- The entropy control on the learned anchored probes is 0.977-0.990 mapping, 0.938-0.971 reliance (vs logp 0.990-0.997 /
  0.939-0.985): the full descriptor still wins, mostly on mapping and within-ρ reliance.
- Caveats: seeds 16-19 were already spent on the fixed probes (job 94125) and dev seeds 12-15 chose the epoch, so this is
  a post-hoc comparison; no CIs yet; head zoo only (no fine-tuned models).

| 2026-11-29 23:41 | 107368 | Learned probes, whole node: configs/learned_runs/anchored.txt | done | val seeds 16-19 | results/learned/*/eval_s16-19/summary.md |
| 2026-11-30 02:04 | 107477 | CelebA learned probes: configs/learned_runs/celeba.txt | done | test seeds 16-19 (post-hoc) | results/celeba/learned/*/eval_test/summary.md |
| 2026-11-29 23:30 | 107506 | CelebA learned probes: configs/learned_runs/celeba.txt | done | test seeds 16-19 (post-hoc) | results/celeba/learned/*/eval_test/summary.md |
