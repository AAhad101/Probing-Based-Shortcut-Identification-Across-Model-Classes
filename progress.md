# Progress

The short version: what has been done, what we learned, what is decided, what is next.
Full outputs of every run are in [`log.md`](log.md); code/design docs in
[`README.md`](README.md). **Update this file after every run** (agents: see `CLAUDE.md`).
The run-history table at the bottom gets a row automatically from every Ada job.

_Last updated: 2026-10-16_

## Where we are

| Step | Status |
|---|---|
| Datasets (colour + LSB, 5 paired classes, TEST-A/B/C) | ✅ done, all checks pass |
| Target models (CNN, MLP, ResNet-18 linear, LR, SVM) | ✅ done, verified on real MNIST (Mac) |
| Pilot code (metrics, zoo runner, launcher, summaries) | ✅ unit tests pass (Ada, 73/73); not yet run at scale |
| Ada (cluster) environment + job scripts | ✅ setup done on Ada; ⬜ `test.sbatch` next |
| Pilot Stage 1 — can each model learn each cue? | ⬜ |
| Pilot Stage 2 — reliance vs ρ → choose ρ grid | ⬜ |
| Probes, descriptors, mini detector (Stage 3) | ⬜ |
| Full zoo (4,000 models) | ⬜ |
| Detector experiments, report | ⬜ |

## Key results so far (Mac, small runs — not pilot results yet)

**Which models can learn which cue** (cue-only data: only the cue predicts the label; chance = 0.2):

| Target | Colour | LSB |
|---|---|---|
| CNN | ✅ 1.00 | ✅ 1.00 (needs per-pixel input standardisation; now default) |
| MLP | ✅ 1.00 | ✅ 1.00 |
| LR (colour: HOG + histogram; LSB: raw pixels) | ✅ 1.00 | ✅ 1.00 |
| SVM (same features) | ✅ 1.00 | ✅ 0.99 |
| ResNet-18 linear probe (frozen) | ✅ 1.00 | ❌ 0.26 (barely sees LSB) |

- **They really use the cue**: zeroing the LSB drops every LSB-capable model to chance
  (0.20), and writing another cue's pattern into the same images makes them follow it
  99–100% of the time (CNN: 5 seeds; LR, SVM: 2 seeds; full training set).
- **Why LSB is learnable**: per-pixel standardisation scales near-constant background
  pixels up, so the ±1/255 bit becomes a large feature. LSB learnability depends on
  preprocessing, not only on architecture — worth stating in the report.
- **HOG negative control works**: HOG-LR on LSB cue-only reaches only 0.26.
- **Shortcut use at ρ = 0.95** (one seed, 6k subset): reliance ranges from ~0.10 (CNN,
  colour LR) to 0.70 (LSB SVM); ResNet on LSB ≈ 0.
- **Speed (Mac)**: CNN 41–169 s per model on full data; LR 1–2 s; SVM 10–13 s.

## Open decisions

1. **ResNet target and LSB** — keep as "a model class that cannot use the cue"
   (recommended), or add per-pixel standardisation / fine-tune the last block?
2. **ρ grid for the zoo** — 5 values per family, chosen from Stage 2's reliance curves.

## Next steps

1. ~~Push code to Ada, `bash slurm/setup_ada.sh`~~ ✅ done (73 tests pass).
2. `sbatch slurm/test.sbatch` → unit tests + a tiny parallel run on a GPU node.
3. `sbatch slurm/pilot_all.sbatch` (Stage 1 then Stage 2 in one job), or the two stages separately.
4. Read `results/pilot_stage2/summary.md` and the reliance-vs-ρ plots; pick the ρ grid.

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
