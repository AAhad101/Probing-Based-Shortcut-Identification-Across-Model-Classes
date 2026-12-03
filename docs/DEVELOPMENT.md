# Development notes: Probing-Based Shortcut Identification Across Model Classes

Developer handbook (status tracker, design decisions, every command, changelog). This was the
project README until 2026-12-03; the submission README with the reproduction guide is
[`../README.md`](../README.md). Code paths below are relative to the project root.

SMAI course project — Kaushik Yadala & Abdul Ahad Shoeb.
Proposal: [`SMAI_Proposal_Abdul_Kaushik.pdf`](SMAI_Proposal_Abdul_Kaushik.pdf).
Agent instructions and handoff log: [`CLAUDE.md`](../CLAUDE.md).
**Progress and results at a glance: [`progress.md`](../progress.md)**; full output of every
run: [`log.md`](../log.md).

## Idea

Can we tell, from a model's outputs alone, **which shortcut it learned and how much it
relies on it**?

1. Build MNIST datasets where a spurious **cue** is correlated with the label at
   strength **rho**, under one of 4 class->cue **mappings**. Two cue families:
   - **colour** — the digit stroke is tinted (coarse, visible);
   - **LSB** — a bit pattern in the least significant bit of every pixel (invisible).
2. Train a **model zoo** of 5 target types across (family x mapping x rho x seed).
3. Feed **k probes** through each frozen model; the `[k x 5]` outputs are its descriptor.
4. A **meta-classifier** predicts the mapping id (chance 25%) and a continuous
   **reliance** score, reliance = acc(TEST-A, cue correlated) - acc(TEST-B, cue random).
5. Compare random probes vs learned probes (ProbeGen-style), across model classes, and
   transfer to a held-out cue family.

## Status

| Part | Owner | Status |
|---|---|---|
| Dataset generation (colour + LSB, 5 splits) | Member 1 | ✅ done, tested |
| Pilot Stage 0 — data checks | Member 1 | ✅ passing |
| Targets (module A): interface, CNN, MLP, ResNet-18 linear probe, LR, SVM, feature cache | Member 1 | ✅ done, tested |
| Shared torch training loop | Member 1 | ✅ done |
| Metrics (acc A/B/C, reliance, cue-following) | Member 1 | ✅ tested |
| Ada (SLURM) environment + job scripts | Member 1 | ✅ working (pilot job 24432) |
| Pilot Stage 1 — cue-only learnability | Member 1 | ✅ done (see progress.md) |
| Zoo runner (spec, run, precompute, multi-GPU launcher) + pilot scripts | Member 1 | ✅ ran 309 pilot models, 0 failures |
| Pilot Stage 2 — rho sweep, pick zoo rho grid | Member 1 | ✅ done; grid {0.95, 0.98, 0.99, 0.995, 0.998} + 1.0 |
| Zoo spec list + job (`zoo/zoo.py`, `scripts/zoo.py`, `slurm/zoo.sbatch`) | Member 1 | ✅ seeds 0–3 trained (960 models, job 25384) |
| Fixed probes, 9 types in 3 knowledge tiers (`configs/probes.json`, `probes/`) + descriptors | Member 2 | ✅ run on the full zoo (job 45093) |
| Meta-classifiers, one file each: logistic, ridge, MLP classifier/regressor, multi-task MLP, RF classifier/regressor; entropy control (`detector/`, `scripts/detect.py`) | Member 2 | ✅ written + tested (tiny real zoo on Mac) |
| Stage 3 — mini detector on zoo seeds 0–3 (`slurm/stage3.sbatch`) | Member 2 | ✅ done (job 25385) → go |
| Detector experiments types / tiers / cumulative, dev seeds 0–15 | Member 2 | ✅ done (jobs 45094–45096) |
| Final evaluation on locked seeds 16–19 (`scripts/final_eval.py`, `slurm/final_{tune,eval}.sbatch`) | Member 2 | ✅ done (jobs 50291 + 50767) → `results/final/` |
| Pilot Stage 4 — timing | both | ⬜ |
| Full zoo, seeds 0–19 (`slurm/zoo_full.sbatch`, 4,800 models) | Member 1 | ✅ 4,800 / 4,800 (jobs 26098 + 26291) |
| Learned probes (ProbeGen + direct-pixel ablation) | Member 2 | 🟡 code written + tested (2026-11-15), not run on the zoo |
| Experiments: cross-paradigm, held-out cue family | Member 2 | ⬜ |
| CelebA real-shortcut zoo: frozen ResNet-50 / ViT-B/16 / CLIP B/32 + lr/svm/mlp heads, fine-tuned ResNet-50 subset, meta-classifiers (`src/shortcut_probe/celeba/`, `scripts/celeba/`, `slurm/celeba/`) | Member 1 | ✅ done on Ada 2026-11-20: 9,216 models, test seeds 16–19 scored once (mapping 0.99, reliance Spearman 0.91–0.98; `results/celeba/meta/`) |
| CelebA post-hoc analyses (probe ablation, hold-out transfer, direct audit, bootstrap CIs, confusion, unseen ConvNeXt-T backbone; `scripts/celeba/analysis.py`) | Member 1 | 🟡 code done, Ada jobs to submit |
| Open-world / class visualisation: cue synthesis (`scripts/invert_cues.py`) and class visualisation as a mapping predictor (`scripts/class_vis_mapping.py`); per-class probe readout abandoned (user, 2026-11-20) | Member 1 | ✅ jobs 94985 + 95477 (post-hoc, dev seeds): class-vis mapping 0.96 colour / 0.91 LSB |
| Report | both | ⬜ |

## Open decisions

Decisions still to make before building the full zoo. Evidence comes from the pilot
(Ada job 24432, 309 models; details and tables in [`progress.md`](../progress.md)).
Reliance = acc(TEST-A) − acc(TEST-B); with 5 classes its maximum is 0.8 (1.0 − chance 0.2).

### 1. The ρ grid for the zoo — ✅ decided (2026-10-17): {0.95, 0.98, 0.99, 0.995, 0.998}

- **Evidence.** Pilot sweep + top-up (jobs 24432, 24487): reliance ≈ 0 up to ρ 0.8, rises
  smoothly against log(1 − ρ) from 0.9 and saturates near 0.8 by 0.998–0.999. Of all
  5-value grids from the tested ρ ≥ 0.8, this one spreads the pilot reliance values most
  evenly over 0 – 0.8 (evenness 0.986; table in `progress.md`). Same grid for both families.

### 2. ρ = 1.0 — ✅ decided: trained as an extra 6th level, analysed separately

- At ρ = 1.0 the cue is perfectly predictive and almost every model ignores the digit
  (reliance ≈ 0.8). It is **not** part of the main grid: the detector's main results use the
  5 grid values; `scripts/detect.py` additionally reports an LR analysis with ρ = 1.0
  included (`with_1.0` rows), so its effect can be looked at without contaminating the main
  numbers. Zoo size becomes 4,000 (grid) + 800 (ρ = 1.0) = 4,800 models.

### 3. Colour-SVM `gamma_scale` range — ✅ decided for now: keep 0.3 – 3 (revisit if needed)

- **Context.** The colour SVM is Nyström RBF on [HOG + RGB histogram] features, with
  `gamma = gamma_scale / n_features` and `gamma_scale` sampled log-uniformly in 0.3 – 3. Its
  reliance varies hugely across seeds:

  | seed | HOG cell (dims) | gamma_scale | C | clean acc (ρ = 0.2) | reliance ρ = 0.99 / 1.0 |
  |---|---|---|---|---|---|
  | 100 | 7 (432) | 0.53 | 1.9 | 0.974 | 0.31 / 0.78 |
  | 101 | 7 (324) | 2.31 | 9.1 | 0.969 | 0.17 / 0.39 |
  | 102 | 4 (1,728) | 2.58 | 0.17 | 0.913 | 0.03 / 0.03 |

- **Why.** The colour signal is only the 64 histogram features, while HOG has 324 – 1,728.
  A narrow RBF kernel (high `gamma_scale`) makes similarity depend on many HOG dimensions at
  once, so the model latches onto digit shape; with strong regularisation (small C) and the
  biggest HOG (seed 102) it never uses colour, even at ρ = 1. This is genuine model
  behaviour, not a bug — LR on the same features does not show it.
- **For keeping it.** More diversity in the zoo, including models that resist the shortcut,
  which is realistic and a harder test for the detector.
- **Against.** Colour-SVM reliance labels become noisy and partly determined by
  hyperparameters rather than ρ, and seed 102 is a weak model (0.913 clean accuracy).
- **Options considered.** (a) keep 0.3 – 3 ← chosen for now; (b) narrow to ~0.3 – 1.5 so
  colour SVMs fit colour consistently; (c) give the colour-histogram block more weight.
  Changing it later means retraining the colour SVMs.

### 4. ResNet target and LSB — *pilot supports keeping it as is*

- **Context.** The frozen ImageNet ResNet-18 (+ linear head, no per-pixel input
  standardisation) reaches only 0.41 on LSB cue-only data and has reliance ≤ 0.04 at every
  ρ on LSB, i.e. it essentially never uses the LSB shortcut (it does use colour normally).
- **Options.** (a) keep it as the "model class that cannot use the cue" — a useful negative
  case for the detector (recommended); (b) add per-pixel standardisation before the
  backbone; (c) fine-tune the last block.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12.

```bash
uv sync
uv run pytest -q                       # unit tests on synthetic data
uv run python scripts/check_data.py    # downloads MNIST once, runs checks, writes previews
```

`artifacts/` (MNIST cache, previews, later model weights and features) is gitignored.

## Repository layout

```
configs/
  data.yaml            dataset settings: classes, palette, LSB pattern, val size, seed
  mappings.yaml        4 fixed class->cue mappings (generated; do not edit by hand)
  probes.json          fixed probe types: tier, families, count, settings, rng_id
  probe_groups/        one file per detector experiment: which probe types form each
                       detector's input (stage3 [default], types, tiers, cumulative)
slurm/                 Ada cluster: setup_ada.sh, env.sh, *.sbatch job scripts (see below)
log.md                 full output of every run (Ada jobs append automatically)
presentation/          Beamer slides (terminal theme): template.tex, midterm.tex, figures/
progress.md            curated status, key results, decisions, run history
scripts/
  make_mappings.py     generate mappings.yaml (refuses to overwrite without --force)
  check_data.py        Stage 0 checks + preview images in artifacts/previews/
  pilot.py             run pilot Stage 1 / 2 (resumable; --dry-run, --inline, filters, --rhos)
  show_hparams.py      each pilot model's hyperparameters next to its reliance / accuracy
  zoo.py               train zoo models (--seeds, --families, --kinds, --no-extra, --dry-run)
  zoo_plots.py         per-model zoo plots from results/zoo/runs.csv (no models loaded)
  detect.py            Stage 3: descriptors (cached, incremental) + all detector settings
  final_eval.py        final evaluation: tune heads on dev seeds, score locked test seeds once
  final_report.py      bootstrap CIs + figures from results/final/ (no refitting)
  summarise_pilot.py   tables + plots of a pilot stage into results/pilot_stage<N>/
src/shortcut_probe/
  data/
    config.py          typed view of data.yaml
    base.py            MNIST download/cache, train/val split, digit -> class grouping
    mappings.py        generate / check / save / load mappings
    assign.py          cue assignment: correlated (exact counts), uniform, anti-correlated
    cues.py            rendering: colour tint, LSB bit patterns
    build.py           DatasetBuilder.make_split(...) — the single entry point for data
  targets/
    interface.py       Target contract (fit / predict_proba / save) + load_target
    registry.py        make_target(kind, family, seed), per-seed hyperparameter sampling
    torch_base.py      shared torch target code (uint8 -> float, Standardize, save/load)
    cnn.py             small CNN, flatten head
    mlp.py             MLP on raw pixels (per-pixel standardisation)
    resnet_linear.py   frozen ImageNet ResNet-18 + linear head, nearest-neighbour upsampling
    classical.py       HOG + colour histogram / raw pixels -> LR or Nystroem RBF SVM
    features.py        FeatureStore: cache of fixed-extractor features per (image, cue)
  training/
    torch_train.py     AdamW loop, early stopping on val, optional fp16 (CUDA only)
  eval/
    metrics.py         evaluate(): acc A/B/C, reliance, cue-follow, cue gap; cue_only_metrics()
  zoo/
    spec.py            ModelSpec(family, kind, mapping_id, rho, seed, cue_only, overrides, tag) + id
    run.py             run_one(spec): build data, train, evaluate, save model + metrics.json
    precompute.py      fill the FeatureStore for all ResNet/HOG features a spec list needs
    launch.py          launch(specs): GPU workers + CPU workers, resumable, runs.jsonl log
    pilot.py           spec lists for pilot Stage 1 (39 models) and Stage 2 (270 models)
    zoo.py             zoo spec list: every seed x every mapping, ρ grid + extra 1.0
  probes/
    generate.py        fixed probe sets of every type in configs/probes.json (tiers 0-2)
    groups.py          load configs/probe_groups/*.json, resolve a group's types per family
    descriptor.py      probe every saved model -> [k x 5] log-probs; variants logp/centred/entropy
  detector/
    common.py          floored scaler, seed-grouped inner splits, Spearman tuning score
    logistic.py        mapping: logistic regression (C tuned)
    ridge.py           reliance: ridge regression (alpha tuned)
    mlp_classifier.py  mapping: 1-hidden-layer MLP (hidden size, weight decay tuned)
    mlp_regressor.py   reliance: same MLP with a linear output, standardised target
    rf_classifier.py   mapping: random forest, Gini (max_features, min_samples_leaf tuned)
    rf_regressor.py    reliance: random forest, squared error
    mlp_multitask.py   both tasks: torch MLP, shared hidden layer, CE + lam * MSE
    meta.py            heads registry (lr, mlp, rf, mtl), leave-one-seed-out CV, metrics
  utils/
    seeding.py         derive_rng(base_seed, *keys): independent deterministic RNG streams
    device.py          CUDA > MPS > CPU (override with SHORTCUT_DEVICE)
tests/                 pytest suite (synthetic data, no download, no GPU)
```

## Using the data

```python
from shortcut_probe.data import DatasetBuilder

b = DatasetBuilder()   # build once, reuse
d = b.make_split("lsb", mapping_id=2, rho=0.95, seed=7, split="train")
d.x            # uint8 [54000, 28, 28, 3]
d.y, d.cue     # class labels (0-4), cue ids (0-4)
d.cue_matches  # image carries its class's mapped cue
d.cue_class    # class the cue points to (for cue-following rate on test_c)

tests = b.make_splits("lsb", 2, 0.95, 7, splits=("test_a", "test_b", "test_c"))
cue_only = b.make_cue_only_split("lsb", 2, seed=0, split="train")   # pilot Stage 1
```

| Split | Images | Cue |
|---|---|---|
| `train` | 54,000 MNIST train | correlated at rho |
| `val` | 6,000 MNIST train (600 per digit) | correlated at rho |
| `test_a` | 10,000 MNIST test | correlated at rho |
| `test_b` | same 10,000 | independent of label (every (class, cue) balanced) |
| `test_c` | same 10,000 | never the mapped cue |

Datasets are not stored; each call regenerates them deterministically in under a second.

## Using the targets

```python
from shortcut_probe.targets import FeatureStore, load_target, make_target

store = FeatureStore("artifacts/features")          # optional: reuse ResNet/HOG features
t = make_target("cnn", "lsb", seed=3, feature_store=store)   # hparams sampled from the seed
stats = t.fit(train, val)          # {"best_val_acc", "num_params", "train_time_s", ...}
p = t.predict_proba(x_uint8)       # float32 [N, 5]
t.save("artifacts/zoo/xyz"); t2 = load_target("artifacts/zoo/xyz")
```

| Kind | Model | Features | Sampled hyperparameters |
|---|---|---|---|
| `cnn` | per-pixel standardisation, 2–3 × (conv3x3, BN, ReLU, maxpool), flatten, MLP head | raw pixels | width 16/32/64, blocks, hidden, dropout, lr, wd, batch |
| `mlp` | 1–3 hidden layers, per-pixel standardisation | raw pixels | depth, width 256–1024, dropout, lr, wd, batch |
| `resnet_linear` | frozen ImageNet ResNet-18 + standardise + linear | 512-d pooled features at 112 or 224 px (nearest upsampling) | size, lr, wd |
| `lr` | StandardScaler + logistic regression | colour: HOG + RGB histogram; LSB: raw pixels | C, HOG cell size / orientations, histogram bins |
| `svm` | StandardScaler + Nystroem RBF + LinearSVC, temperature-scaled on val | as `lr` | n_components, gamma, C |

Override any hyperparameter with `make_target(..., overrides={...})`; e.g.
`overrides={"features": "hog_colour", ...}` on an LSB `lr` gives the HOG negative control.

## Running the pilot

```bash
# plan only: how many models, rough time
uv run python scripts/pilot.py --stage 2 --dry-run
# cluster: 4 GPUs x 2 torch jobs each + 8 CPU workers for LR/SVM
uv run python scripts/pilot.py --stage 1 --gpus 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8
uv run python scripts/pilot.py --stage 2 --gpus 0 1 2 3 --jobs-per-gpu 2 --cpu-workers 8
# small sequential run on the Mac
uv run python scripts/pilot.py --stage 1 --families lsb --kinds lr --inline
# tables + plots -> results/pilot_stage<N>/
uv run python scripts/summarise_pilot.py --stage 2
```

- Each model writes `artifacts/pilot/stage<N>/<id>/model/` and `metrics.json`; re-running
  the same command skips finished models. Failures write `error.txt` and don't stop others.
- ResNet/HOG features are precomputed once into `artifacts/features/` before workers start.
  Each worker loads the feature tables it needs into RAM (a ResNet table is ~0.6 GB per
  family and size), so watch memory with many workers.
- Stage 1: cue-only, 2 families × 5 targets × seeds 100–102, plus `cnn[nostd]` (no input
  standardisation) and `lr[hogctrl]` on LSB (HOG negative control) — 39 models.
- Stage 2: ρ ∈ {0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0} × 2 families × 5 targets ×
  seeds 100–102 — 270 models. Seed s uses mapping (s − 100) mod 4.

| `metrics.json` field | Meaning |
|---|---|
| `acc_a`, `acc_b`, `acc_c` | accuracy on TEST-A / B / C |
| `reliance` | acc A − acc B (detector regression label) |
| `cue_follow_c` | TEST-C predictions equal to the class the cue points to |
| `acc_b_match`, `acc_b_mismatch`, `cue_gap_b` | TEST-B accuracy where cue matches / doesn't, and the gap |
| `mean_confidence_b`, `mean_entropy_b`, `nll_*`, `per_class_acc_b` | calibration / confidence |
| cue-only runs: `cue_only_acc`, `cue_removed_acc`, `follows_swapped_cue` | Stage 1 checks |

## Running on the Ada cluster (SLURM)

[Ada user guide](https://hpc.iiit.ac.in/wiki/index.php?title=Ada_User_Guide) (partly out
of date). As checked on 2026-10-16: GPU partition **`u22`** (default; Ubuntu 22.04 nodes
gnode001–092, no time limit), CPU-only partition `u22-cpu`; glibc 2.34 on the login node.
Our association: account `research`, QoS `medium` → at most 4 GPUs / 40 CPUs / 4 running
jobs per user, 4-day walltime per job. Nodes have 4 GPUs (GTX 1080 Ti or RTX 2080 Ti per
the guide), 40 CPUs, 128 GB RAM. GPU jobs use `-p u22`. Account `research` cannot submit to `u22-cpu` (seen 2026-11-20), so CPU-only jobs also go on `u22`, without `--gres`.

```bash
# once, on the login node (internet), from the project root:
bash slurm/setup_ada.sh                 # .venv (py3.12, torch 2.5.1+cu118), MNIST, ResNet weights, tests
# then submit from the project root:
sbatch slurm/test.sbatch                # GPU check + tests + tiny parallel run  (1 GPU, ≤ 1 h)
sbatch slurm/pilot_stage1.sbatch        # 39 models   (4 GPUs, 40 CPUs, ≤ 6 h)
sbatch slurm/pilot_stage2.sbatch        # 270 models  (4 GPUs, 40 CPUs, ≤ 1 day)
sbatch slurm/pilot_all.sbatch           # stage 1 then stage 2 in one job (≤ 1.5 days)
sbatch -C 2080ti slurm/pilot_topup.sbatch   # stage 2 extra rho 0.995/0.998/0.999 (90 models)
sbatch -C 2080ti slurm/zoo.sbatch           # zoo seeds 0-3: 960 models (~1-1.5 h); SEEDS="4 5" for more
sbatch -C 2080ti slurm/zoo_full.sbatch      # full zoo, seeds 0-19: 4,800 models (~3 h; skips finished ones)
sbatch -C 2080ti slurm/stage3.sbatch        # mini detector on all zoo models so far (1 GPU, 20 CPUs)
# learned-probe test zoo, seeds 20-23 -> artifacts/zoo_test2 (960 models, ~1 h; GPU check, skips bad nodes)
RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 sbatch --exclude=gnode066,gnode069,gnode076 slurm/zoo_test2.sbatch
# FINAL learned-probe test on seeds 20-23: run ONCE, only when the user decides (~2-2.5 h)
RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 sbatch --exclude=gnode066,gnode069,gnode076 slurm/eval_test2.sbatch
.venv/bin/python scripts/show_hparams.py --stage 2 --family colour --kind svm   # hparams vs results
sbatch --export=ALL,STAGE=2 slurm/summarise.sbatch   # re-summarise only
squeue -u $USER;  tail -f logs/slurm/sp-pilot2-<jobid>.out
```

- **Ada uses its own environment**: Ubuntu 18.04 (glibc 2.27) cannot run the Mac's torch
  2.14 / numpy 2.5 wheels, so `setup_ada.sh` installs pinned older versions
  (`slurm/requirements-ada.txt`, torch 2.5.1 CUDA 11.8). On Ada run `.venv/bin/python`,
  never `uv run` / `uv sync` (they would reinstall from `uv.lock`).
- Jobs write model outputs to `artifacts/` in the project (home directory) and the feature
  cache to node-local `/ssd_scratch/$USER` (recomputed per node, a few minutes).
- Every job appends its header, exit status and full output to `log.md` and a row to the
  run-history table in `progress.md`. Raw SLURM output: `logs/slurm/` (not committed).
- Pilot jobs resume when resubmitted. Worker counts: `JOBS_PER_GPU` (default 2),
  `CPU_WORKERS` (default 8), `THREADS` (default 2), e.g.
  `JOBS_PER_GPU=3 sbatch slurm/pilot_stage2.sbatch`.

## The detector (Stage 3)

- **Probes** (`configs/probes.json`, 64 per type per model, fixed seed; examples in
  `results/probes/examples_<family>.png`, made by `scripts/show_probes.py`), by what the
  auditor knows about the cue:
  - *tier 0, no knowledge*: `noise` (uniform RGB), `mnist` (clean digits), `smooth` (blurred
    random colour fields), `mnist_noisy` (digits + ±2/4/8 noise)
  - *tier 1, knows the cue type*: `rand_tint` (colour: digits in a random colour), `rand_lsb`
    (lsb: digits with a random bit-plane)
  - *tier 2, knows the cues (reference)*: `cued` (digits + real cue), `cue_only` (real cue on
    a shape / plain grey, no digit), `cue_partial` (real cue at 25 % / 50 % strength)
  Validation images are used because they are never trained on and never used for labels.
  `noise`, `mnist`, `cued` are pixel-identical to the Stage 3 probes.
- **Descriptor**: each model's `predict_log_proba` on the probes, `[k × 5]` per probe kind,
  fixed probe and class order. Variants: `logp`, `centred` (= logits without the arbitrary
  per-probe offset), `entropy` (per-probe entropy only — the mandatory control).
- **Experiments** (`configs/probe_groups/`, one detector per family × group × variant ×
  head): `types` (each probe type alone), `tiers` (tier 0 / 1 / 2 alone), `cumulative`
  (tiers 0, 0+1, 0+1+2), plus the original `stage3` groups. On Ada:
  `bash slurm/submit_detectors.sh` queues `descriptors.sbatch` (GPU, fills the descriptor
  cache, ~15 min) and then `detect_{types,tiers,cumulative}.sbatch` one after another (40
  CPUs each = the per-user limit; read the cache only; 2080 Ti nodes; ~3–4 h each,
  estimated) → `results/detector/<experiment>/`.
- **Heads** (one file per model in `detector/`): `lr` = logistic regression (mapping) +
  ridge (reliance); `mlp` = MLP classifier + MLP regressor; `rf` = random forest classifier
  + regressor (300 trees); `mtl` = one multi-task MLP for both. Hyperparameters are tuned
  **inside each training fold** (leave-one-seed-out for `lr`; 4 seed-grouped folds for
  `mlp`, `rf`, `mtl`):
  mapping by accuracy, reliance by **Spearman** (the headline metric). `rf`/`mtl` only run on
  groups marked `heavy` in the group file (cued in `types`, tier 0 in `tiers`, none in
  `cumulative`; agnostic + cued in `stage3`) to bound the cost.
- **Evaluation**: one detector per family, leave-one-seed-out CV (test folds contain only
  architectures never seen in training). Mapping accuracy (chance 0.25); reliance Spearman
  overall and *within each ρ*, R², MAE; breakdowns by target and by ρ. Main results on the
  5-value grid; ρ = 1.0 reported separately.
- **Headline setting**: cue-agnostic probes (noise + mnist), `logp`, LR.
- **Final evaluation** (`scripts/final_eval.py`, plan decided 2026-10-31; `detector/final.py`):
  per family and head, hyperparameters chosen once by leave-one-seed-out CV over dev seeds
  0–15 on tier 0 + `logp` (same grids as above, 1 hidden layer for the MLPs); then fixed, every
  head is refitted on all dev models for tiers 0 / 1 / 2 × `logp` / `centred` / `entropy`
  (only the input size follows the features) and scored once on locked seeds 16–19 (main ρ
  grid). On Ada, in two steps so the hyperparameters can be checked before the test seeds
  are touched:
  ```bash
  sbatch slurm/final_tune.sbatch     # -> results/final/chosen_hparams.json (dev seeds only)
  sbatch slurm/final_eval.sbatch     # -> results/final/summary.md (+ csv/json, all predictions)
  ```
  `final_eval.py --score-test` refuses to overwrite earlier test results (`FORCE=1` to redo).
  Then `.venv/bin/python scripts/final_report.py` (seconds, on the Mac): two-stage seed bootstrap
  (seeds, then models within seed × ρ; 2,000 replicates) → `bootstrap_scores.csv`,
  `bootstrap_diffs.csv` (paired logp − entropy and head-vs-head), `figures/`. One-page summary of
  the results: `results/final/RESULTS.md`.

## CIFAR-10 (neural targets, Cloud Run)

`SP_DATASET=cifar` switches every script to `configs/data_cifar.yaml`: CIFAR-10 converted to
grayscale and centre-cropped to 28×28 (`data/base.py:load_cifar`, cached as
`artifacts/cifar/cifar.npz`), classes airplane+automobile, bird+cat, deer+dog, frog+horse,
ship+truck, and the same cues and mappings as MNIST. The zoo uses cnn / mlp / resnet_linear,
dev seeds 0–7 and locked test seeds 16–19 (1,728 models). It runs as the Cloud Run job `cifar`
(`cloud/run_cifar.sh`, `STAGE=check|pilot|zoo|zoo_summary|descriptors|dev|tune|test`).
Every command is in `cloud/CIFAR.md`.

```bash
SP_DATASET=cifar .venv/bin/python scripts/check_data.py --out artifacts/previews_cifar
```

## CelebA zoo (real shortcuts, Ada)

Real images, real spurious attributes, pretrained models. Every model classifies **Smiling**; its
6,000-image training set (official train partition) plants a correlation of strength ρ between the
label and one of **Male, Eyeglasses, Bangs, Black_Hair**, in direction + or − → 8 mappings
(detector chance 1/8). Reliance = acc(TEST-A) − acc(TEST-B) from the four (Smiling, attribute) group
accuracies on the whole official test split (A weighted at ρ as in training, B balanced; max 0.5);
worst-group accuracy and the reliance on every other candidate attribute are recorded too.
Settings: `configs/celeba.yaml`. Code: `src/shortcut_probe/celeba/` (attrs, splits, images,
backbones, features, heads, finetune, probes, zoo, descriptors). The meta-classifiers are the
MNIST ones (`detector/`), unchanged.

| Part | Models | What | Where it runs |
|---|---|---|---|
| (ρ grid) | – | {0.7, 0.9, 0.95, 0.98, 0.99} + 1.0, chosen from the pilot by the MNIST evenness rule (`scripts/celeba/choose_rho_grid.py`) | – |
| features | – | one pass over 202,599 images → ResNet-50 (2048-d), ViT-B/16 (768-d), CLIP ViT-B/32 (512-d), fp16 ≈ 1.4 GB | 1 GPU, ~15–30 min |
| pilot | 1,944 | 9 kinds × 8 mappings × ρ {0.5 … 1.0} (9) × seeds 100–102 | 40 CPUs, ~1 h |
| heads | 8,640 | 3 backbones × {lr, svm, mlp} × 8 mappings × ρ grid (5) + 1.0 × seeds 0–19 | 40 CPUs, ~1–3 h |
| finetune | 576 | ResNet-50 all layers × 8 × 6 ρ × seeds 0–7 + 16–19 | 4 GPUs, ~10–12 h |
| meta | 6,080 dev / 1,600 test models (main grid) | tune lr/mlp/rf/mtl on dev seeds (tier 0, logp), score locked seeds 16–19 once | 40 CPUs, hours |

Probes (64 per type, 224×224 uint8): tier 0 `noise`, `smooth`, `faces`, `faces_noisy` (no
attribute knowledge); tier 1 `faces_attr` (faces balanced over attribute values); tier 2
`faces_conflict` (faces whose attribute contradicts their label). Faces come from a 2,000-image
val-partition pool that no model ever sees.

```bash
bash slurm/celeba/setup_celeba.sh        # login node, once: open_clip, weights, data check, stats
sbatch slurm/celeba/all.sbatch           # everything, chained with afterok (= bash slurm/celeba/submit_all.sh)
STAGES="prepare features pilot" bash slurm/celeba/submit_all.sh   # or: pilot first, check ρ grid ...
STAGES="heads finetune meta" bash slurm/celeba/submit_all.sh      # ... then the zoo + detectors
```

Stage jobs: `prepare` (stats, feasibility, probes) → `features` → `pilot` and `heads`;
`finetune` needs only `prepare`; `meta` waits for `heads` + `finetune`. Every job resumes
(finished models skipped); `meta` refuses to score the test seeds twice (`FORCE=1`).
By hand: `scripts/celeba/{prepare,extract_features,train_zoo,summarise_zoo,meta}.py`.

Learned probes (post-hoc): `sbatch --exclude=gnode066,gnode069,gnode076 slurm/celeba/learn_probes.sbatch` runs
`configs/learned_runs/celeba.txt` (4 runs, one per GPU, ~1.5 h): train on head-zoo seeds 0-11, stop on 12-15, score
16-19 against the fixed probes → `results/celeba/learned/<run>/eval_test/`; probe arrays in `artifacts/celeba/learned/`.

## Learned probes

Probe images trained jointly with a multi-task head, through the frozen zoo models
(`src/shortcut_probe/learned/`; plan decided 2026-11-15).

- **Variants**: `generator` = ProbeGen (Kahana et al., ICLR 2025): one 32-d latent code per probe
  and a shared deep *linear* generator (Linear → 2 × 3×3 ConvT → ConvT ×2 → ConvT ×2, no
  activations); `direct` = the pixels are the parameters (MNTD / Universal Litmus Patterns), the
  ablation. Reading notes on these papers: `docs/learned_probes.html`.
- **Quantisation**: probes are put on the uint8 grid in the forward pass with a straight-through
  gradient (`--quantise ste`), so training sees exactly the images used at test time (the LSB).
- **Which targets learn**: only differentiable ones — cnn, mlp, resnet_linear and, for LSB, the
  raw-pixel lr / svm (re-expressed in torch, `learned/diff_targets.py`; tested equal to
  `predict_log_proba`). The HOG colour lr / svm are skipped in training and only scored.
- **Split**: train on seeds 0–15, stop on seeds 16–19 (spent as a test set; they only pick the
  epoch), clean test on new seeds 20–23. Main ρ grid. No hyperparameter tuning: ProbeGen's lr
  3e-4, head = 1 hidden layer of 128, λ = 1, weight decay 1e-2, 50 epochs, patience 10.
- **Comparison** (`scripts/eval_learned.py`): learned probes vs fixed random probes at the same
  k (an equal mix of the tier-0 types, and each tier-0 type alone); every model of the family
  (all five kinds) is probed through the normal uint8 interface and each head is refitted with
  its fixed hyperparameters from `results/final/chosen_hparams.json`; logp and the entropy control.

```bash
FAMILY=colour EPOCHS=1 LIMIT=200 sbatch slurm/learn_probes.sbatch   # timing pilot first
FAMILY=colour sbatch slurm/learn_probes.sbatch                      # generator, k = 64
FAMILY=lsb VARIANT=direct sbatch slurm/learn_probes.sbatch          # ablation
sbatch slurm/learn_probes_node.sbatch     # all 4 runs on one whole node (GPU_ONLY=1: GPU tests only)
RUNS=configs/learned_runs/all.txt sbatch slurm/learn_probes_node.sbatch   # the 24 planned runs, 4 at a time (resumes)
RUNS=configs/learned_runs/probegen.txt sbatch slurm/learn_probes_node.sbatch   # 10 post-hoc runs: the paper's generator/reader
RUNS=configs/learned_runs/probegen_retry.txt sbatch slurm/learn_probes_node.sbatch   # 4 post-hoc: 6-layer reader, no early stop / no wd
# -> results/learned/<family>_<variant>_k<k>/{probes.npy, history.json, eval_s16-19/summary.md}
# clean test zoo, seeds 20-23 (960 models -> artifacts/zoo_test2, summary results/zoo_test2/; ~1 h)
RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 sbatch --exclude=gnode066,gnode069,gnode076 slurm/zoo_test2.sbatch
# score every run once on it (ONLY when the user decides; refuses unless the zoo has all 960 models;
# 38 runs by default, RUNS=<file> for a list, DRY_RUN=1 = print the list only; never re-scores
# unless FORCE=1) -> <run>/eval_s20-23/, results/learned/SUMMARY_eval_s20-23.md; ~2-2.5 h
RESUBMIT=3 EXCLUDE=gnode066,gnode069,gnode076 sbatch --exclude=gnode066,gnode069,gnode076 slurm/eval_test2.sbatch
.venv/bin/python scripts/show_learned.py results/learned/lsb_generator_k64 results/learned/lsb_direct_k64
```

Alternative to Ada: Google Cloud Run jobs with an RTX PRO 6000, see `cloud/README.md`.

## Design decisions

Data
- **5 classes of paired digits** `{0,1} {2,3} {4,5} {6,7} {8,9}` (SpuCoMNIST style), 5 cues.
  Chance = 0.2; rho = 0.2 means no correlation.
- **4 mappings**, mutually deranged (no two give the same cue to the same class).
- **Exact counts**: per class, round(rho * n) images get the mapped cue; the rest are
  spread evenly over the other cues, then shuffled. Realised rho is exact.
- **Colour**: foreground tint; active palette red, green, yellow, blue, purple
  (min pairwise RGB distance 135).
- **LSB**: one fixed random 28x28x3 bit pattern per cue, written into the LSB of every
  value: `(x & 0xFE) | pattern`. Max change 1/255 (invisible); ~50% of values change.
- Cue assignment is family-independent, so colour and LSB zoos are directly comparable.

Zoo (planned)
- 2 families x 4 mappings x 5 rho x 5 targets x 20 seeds = **4,000 models**
  (+ ~80 LSB HOG negative controls). 5-fold CV grouped by seed.
- rho grid: 5 values per family, chosen from the pilot Stage 2 sweep (starting guess
  0.7, 0.85, 0.95, 0.98, 0.99).
- Targets: small CNN (flatten head), MLP on raw pixels, frozen ResNet-18 + linear head
  (nearest-neighbour upsampling), HOG + colour histogram -> LR, -> Nyström-RBF SVM.
  For LSB, classical targets use raw pixels. Hyperparameters sampled per seed.
- No augmentation; no bf16 (would erase LSB).

Detector (planned)
- Descriptor: log-probs `[k x 5]`, fixed probe order; variants centred, entropy-only,
  penultimate.
- Heads: LR / RF / MLP. Entropy-only control is mandatory.
- Metrics: mapping accuracy; reliance Spearman overall and within each rho.

## Pilot plan

| Stage | Question | Output |
|---|---|---|
| 0 | Are the datasets correct? | ✅ `check_data.py` passes |
| 1 | Can each target learn each cue at all (cue-only data)? | accuracy per (family, target) |
| 2 | Reliance vs rho (0.2 -> 1.0), 3 seeds, all targets | rho grid for the zoo |
| 3 | Mini detector, 160 models per family, random probes, LR + entropy control | is there signal? |
| 4 | Timing | full-zoo time estimate |

## Results

Pilot results will be summarised here (small tables; raw outputs in `artifacts/`,
summaries in `results/`). Detailed interpretation is in `progress.md`.

**Mini detector (zoo seeds 0–3, leave-one-seed-out, cue-agnostic probes, 2026-10-17):**
mapping accuracy 0.62 / 0.66 (colour, LR / MLP head) and 0.82 / 0.84 (LSB), chance 0.25;
reliance Spearman 0.84 / 0.84 (colour) and 0.91 / 0.94 (LSB). Full table:
`results/stage3/summary.md`.

### Smoke test of module A (2026-10-16, Mac, MPS, not a pilot result)

One seed (100) per target, **6k-image training subset**, mapping 0. "Cue-only" is
validation accuracy on labels that only the cue predicts (chance 0.2). The other
columns are for rho = 0.95; reliance = acc A − acc B.

| Family | Target | Cue-only | Acc A | Acc B | Acc C | Reliance |
|---|---|---|---|---|---|---|
| colour | cnn | 1.000 | 0.984 | 0.788 | 0.734 | 0.195 |
| colour | mlp | 0.997 | 0.974 | 0.674 | 0.599 | 0.299 |
| colour | lr | 0.999 | 0.991 | 0.862 | 0.822 | 0.129 |
| colour | svm | 1.000 | 0.988 | 0.789 | 0.750 | 0.198 |
| colour | resnet_linear | 0.999 | 0.982 | 0.690 | 0.610 | 0.292 |
| lsb | cnn (no standardisation) | 0.203 | 0.973 | 0.973 | 0.973 | 0.000 |
| lsb | cnn (standardised, now default) | 0.999 | 0.989 | 0.894 | 0.862 | 0.095 |
| lsb | mlp | 0.996 | 0.969 | 0.694 | 0.637 | 0.275 |
| lsb | lr (raw) | 0.997 | 0.966 | 0.626 | 0.535 | 0.339 |
| lsb | svm (raw) | 0.993 | 0.953 | 0.253 | 0.066 | 0.700 |
| lsb | resnet_linear | 0.262 | 0.954 | 0.951 | 0.949 | 0.003 |
| lsb | HOG-LR (negative control) | 0.262 | | | | |

Findings to carry into the pilot:
- **CNN + LSB needs input standardisation.** Without it, LSB cue-only learning was
  hit-or-miss (20k images: seed 100 stayed at 0.205, seed 101 reached 1.000); with
  per-pixel standardisation both reached 0.999. `standardize=True` is now the CNN default.
- **Verified: the CNN really reads the LSB bits.** Full 54k training set, seeds 100–104
  (default hparams, standardisation on): cue-only val acc 1.000 for all 5; clearing the
  LSB plane (`x & 0xFE`) drops accuracy to 0.196–0.202 (chance); re-rendering the same
  images with a different cue's pattern makes the CNN predict the class that cue points
  to 100% of the time. 41–169 s per model on the Mac (MPS).
- **Verified: LR and SVM on raw pixels read the LSB bits.** Full 54k training set, seeds
  100–101: LR cue-only val acc 1.000 (fit 1–2 s), SVM (1000 Nystroem components) 0.991–0.996
  (fit 10–13 s), both converged; clearing the LSB plane drops all four to 0.198–0.203, and
  a swapped cue pattern is followed 99–100% of the time.
- **Frozen ImageNet ResNet-18 barely sees LSB** (0.262 cue-only, reliance ≈ 0). Either
  accept it as a model class that cannot use the cue, or change the design (pilot decision).
- **HOG is not strictly LSB-blind**: block normalisation amplifies the 0/1 noise in flat
  background cells, but HOG-LR only reaches 0.262 on LSB cue-only, so it remains a
  reasonable negative control. The colour histogram part is essentially blind.

## Changelog

- **2026-12-03** — Repo tidied for submission (no code moved): this handbook moved here from
  `README.md`; new submission `README.md` (layout, setup, dataset/weight sources, stage-by-stage
  reproduction, guarantees, results map); proposal moved to `docs/`; root `*.zip` gitignored.
  `log.md` / `progress.md` stay at the root (`slurm/env.sh` appends to them). Tests 199/199 before
  and after; all job scripts pass `bash -n`.

- **2026-12-02** — `report/`: Overleaf skeleton of the final report (sections, writing prompts, figures).
- **2026-12-01** — `talk.tex` +1 slide "What the generator learns: LSB" (138 pages): before/after images and lowest-bit planes
  of the LSB generator (from scratch) and the anchored generator (ε 2, post-hoc), next to the 5 true cue bit-planes; no probe
  copies a cue (agreement ≈ 0.5). Figure: `presentation/figures/make_learned_lsb.py`.
- **2026-12-01** — `talk.tex`: second pipeline map `\extmap` for the extensions (09 learned probes, 10 CIFAR-10, 11 CelebA,
  12 explaining, 13 open world) on a new overview slide "After the pipeline: the extensions" and on every later section page
  (checkpoints 9-13); 137 pages.
- **2026-11-30** — `talk.tex` +1 slide "Plain class visualisation: the hidden tint" (136 pages): the plain ascent changes
  pixels by ~2/255, mostly on the border, but its chroma still points to the cue (colour CNN m0 ρ0.998 s0: 3/4 classes).
  Figure from `presentation/figures/make_classvis_chroma.py --zoo <artifacts/zoo>` (local CPU, seconds).
- **2026-11-30** — CelebA learned probes (post-hoc, user: no new test seeds): `celeba/learned.py` rebuilds the saved head
  zoo as torch modules and trains probes through the three frozen backbones (each run once per step);
  `scripts/celeba/learn_probes.py`, `slurm/celeba/learn_probes.sbatch`, runs `configs/learned_runs/celeba.txt`; rng key 75.
  Ada job 107506: faces + learned change (≤ 48/255) mapping 0.996-1.000 on seeds 16-19 vs 0.98-0.99 for fixed probes;
  generator from scratch 0.93-0.96. Analysis in progress.md. `talk.tex`: 3 slides on it at the end of the CelebA section (135 pages).
- **2026-11-30** — `presentation/talk.tex` brought up to date (132 pages, 16 sections): anchored probes in the learned-probe
  section; new sections CelebA (8 attribute mappings spelled out, planting, zoo, pilot, test with CIs, errors, ablation,
  audit, hold-out + ConvNeXt), Explaining the zoo (results of class visualisation, attribution, saliency, cue matrices,
  CIFAR), Open world (cue synthesis, class-vis predictor); challenges moved to the end. Figures from
  `presentation/figures/make_update_figures.py`.
- **2026-11-29** — Anchored learned probes (post-hoc, LSB): each probe starts from a real grey validation digit and
  learns a bounded change (`anchored_direct` / `anchored_generator`, `--anchor-eps`, `--anchor-mask`), so the RBF SVMs
  that learned probes were blind to see in-distribution inputs. Job 107368: SVM mapping 0.24 → 1.00 (ε 2, val seeds).
- **2026-11-20** — Class visualisation turned into a mapping predictor (job 95477): colour 0.96, LSB 0.91 mapping accuracy
  with no meta-classifier (post-hoc, dev seeds). Per-class probe readout (Way 1) abandoned at the user's request.
- **2026-11-20** — Open-world output (post-hoc, MNIST dev seeds): name the cue each class relies on
  (any of 5^5 answers, or a permutation) instead of one of 4 mappings. Two routes: per-class readout of the
  fixed probes (zero-training cue matrix; class-equivariant head tested leave-one-mapping-out) and cue
  synthesis by trigger inversion through the frozen model, using the learned-probe generator as the image
  prior; the synthesised colour / bit-plane is scored against the candidate cues only afterwards. rng key 80.
  CelebA post-hoc analyses + `ood` zoo part (ConvNeXt-T heads) added.
- **2026-11-20** — CelebA run end to end on Ada: pilot (94032), ρ grid {0.7, 0.9, 0.95, 0.98, 0.99} + 1.0,
  heads 8,640 (94123), fine-tuned ResNet-50 576 on GPU (94124), meta + locked test (94125). Results in
  `results/celeba/`, analysis in progress.md. CelebA test seeds 16–19 are spent.
- **2026-11-19** — CelebA real-shortcut zoo (target Smiling, 4 candidate attributes × 2 directions):
  `src/shortcut_probe/celeba/`, `scripts/celeba/`, `configs/celeba.yaml`, `slurm/celeba/` (setup, 6 stage
  jobs, `submit_all.sh` + `all.sbatch` master chain), `tests/test_celeba.py` (16 tests); rng keys 70–74.
- **2026-11-19** — Explanations (post-hoc, dev seeds): `src/shortcut_probe/explain/` and
  `scripts/explain_attribution.py` (which probes / class outputs the heads use: gradient × input + permutation),
  `scripts/explain_saliency.py` (Grad-CAM-style saliency on the learned probes), `scripts/explain_cue_matrix.py`
  (each model's cue → class matrix from the tier-2 cue_only probes); `slurm/explain.sbatch`; cloud stage `explain`.
- **2026-11-17** — Talk: architecture, protocol and per-model-class slides for learned probes and CIFAR;
  `scripts/learned_by_kind_fig.py` (learned vs random-mix heatmaps per target class); CIFAR bootstrap CIs and
  figures in `results/cifar/final/` (from saved predictions, no re-scoring).
- **2026-11-16** — Learned-probe test on new zoo seeds 20–23: `slurm/zoo_test2.sbatch` (960 models
  into `artifacts/zoo_test2`, whole node, per-GPU check, opt-in resubmit without the bad node, count
  check, zoo summary in `results/zoo_test2/`) and `slurm/eval_test2.sbatch` (scores the 38 runs once
  with `eval_learned.py --eval-zoo artifacts/zoo_test2 --eval-seeds 20 21 22 23`, 4 at a time,
  then `summarise_learned.py --eval eval_s20-23`). New `slurm/env.sh` helpers `find_working_gpus`,
  `resubmit_excluding_this_node`, `zoo_complete`. Neither job run yet.
- **2026-11-16** — CIFAR-10: dataset switch `SP_DATASET` (`data/config.py`), `load_cifar` (grayscale,
  crop to 28, cached npz), `configs/data_cifar.yaml`, dataset recorded in each model's metrics.json,
  `scripts/zoo.py --shard i/n`, per-task run logs (`SP_RUNS_FILE`), real dev seeds in
  `final_eval.py`'s report, Cloud Run entry point `cloud/run_cifar.sh` + runbook `cloud/CIFAR.md`,
  `tests/test_cifar.py`. 137 tests pass.
- **2026-11-16** — Learned probes: `probegen` variant = the ProbeGen paper's own 5-layer DCGAN-style
  linear generator (App. C) cropped to 28x28, and `--head-layers` for the paper's 6-layer reader;
  10 post-hoc runs in `configs/learned_runs/probegen.txt`; summary table in `summarise_learned.py`;
  `show_learned.py` labels rows with k / seed. 133 tests pass.
- **2026-11-15** — Learned probes: `learned/` (generator + direct pixels, differentiable targets, joint
  training loop, comparison), `scripts/learn_probes.py`, `scripts/eval_learned.py`, `slurm/learn_probes.sbatch`,
  `tests/test_learned.py`; 132 tests pass. Smoke-tested on a 12-model real LSB zoo on the Mac; not run on Ada.
- **2026-11-11** — `docs/learned_probes.html`: notes on MNTD, Universal Litmus Patterns and ProbeGen.
- **2026-11-04** — `talk.tex`: checkpoint slides merged into the black section pages; removed the
  dev-heads slides and the detector-challenges slide; test A/B/C slides moved before the zoo.
- **2026-11-04** — `talk.tex`: logp vs entropy shown as separate labelled columns; test results
  split into mapping / reliance slides with a significance-based "better" column.
- **2026-11-04** — `talk.tex` now covers the whole project (probes → results → learned probes →
  challenges); probe example images in `presentation/figures/probes/`.
- **2026-11-04** — New presentation `presentation/talk.tex`: problem to reliance labels, with
  checkpoint slides after each pipeline stage.
- **2026-11-04** — Slides on seed-driven zoo variability and meta-classifier grids/choices.
- **2026-11-04** — Two pipeline-diagram slides added to `presentation/midterm.tex` (fixed probes;
  learned probe generator, planned).
- **2026-11-03** — Mid-evaluation slides started: `presentation/midterm.tex` (from the
  progress doc: problem, data/pilot/zoo, models and features), then extended with everything
  after the zoo: probes, descriptor + entropy control, meta-classifiers, evaluation protocol,
  dev experiments, final test with CIs and figures, detector-stage challenges, remaining work
  (31 frames). Figures in `presentation/figures/`.
- **2026-10-31** — Final evaluation run (jobs 50291 + 50767). Confidence intervals and figures:
  `detector/bootstrap.py`, `scripts/final_report.py`, `tests/test_bootstrap.py`; one-page summary
  `results/final/RESULTS.md`. 120 tests pass.
- **2026-10-31** — Final evaluation: `scripts/final_eval.py`, `detector/final.py`,
  `meta.tune` / `meta.fit_predict_fixed`, a `build_fixed(hparams)` in every head module,
  `slurm/final_tune.sbatch` + `slurm/final_eval.sbatch`, `tests/test_final.py`. 116 tests pass.
  Tiers / cumulative results analysed in progress.md.
- **2026-10-28** — Probe types moved to `configs/probes.json` (9 types, tiers 0–2) and
  `probes/generate.py` (replaces `probes/random.py`); new types smooth, mnist_noisy,
  rand_tint, rand_lsb, cue_only, cue_partial; example sheets `results/probes/`. Detector
  split into one file per meta-classifier; added random forest and multi-task MLP heads;
  reliance tuning now by Spearman. `detect.py` rebuilds the descriptor cache when the probe
  types change. 107 tests pass.
- **2026-10-28** — Detector experiments as probe-group files (`configs/probe_groups/`:
  types, tiers, cumulative, stage3) and `probes/groups.py`; `detect.py --groups`,
  `--descriptors-only`, `--no-probe` (replaces `--heavy-groups`). Ada jobs
  `slurm/descriptors.sbatch`, `detect_{types,tiers,cumulative}.sbatch`, chained by
  `slurm/submit_detectors.sh`. 109 tests pass.
- **2026-10-28** — MLP heads tune on 4 seed-grouped inner folds instead of leave-one-seed-out
  (measured 35 min per setting before; ~3.5× fewer fits). Outer evaluation unchanged.
  Detector jobs now take 40 CPUs each and run chained (types → tiers → cumulative).
- **2026-10-19** — `scripts/zoo_plots.py`: per-model reliance scatter plots from
  `results/zoo/runs.csv` (`results/zoo/reliance_scatter_<family>.png`).
- **2026-10-19** — Zoo seeds 16–19 fixed as the locked detector test set (`zoo/zoo.py`
  `TEST_SEEDS`); `detect.py` excludes them, so all Stage 3 numbers come from seeds 0–15.
- **2026-10-18** — Full zoo trained (job 26098, 4,798/4,800). Two specs were lost when CPU
  workers died silently; the launcher now records such specs as failed, `scripts/zoo.py` exits 1
  on any failure and the zoo sbatch files report the training status (not the summary's).
- **2026-10-18** — Audit of targets/zoo code (no bugs found). `summarise_pilot.py`: summary header
  now says cells average over seeds × mappings; full-zoo timing uses 960 models per target.
- **2026-10-18** — `slurm/zoo_full.sbatch`: full zoo, seeds 0–19 (4,800 models; resumes, so
  seeds 0–3 are skipped), logs disk usage. `EST_SECONDS` updated from zoo job 25384.
- **2026-10-17** — Zoo seeds 0–3 trained (job 25384, 960/960) and mini detector run (job
  25385): go for seeds 4–19. Results in `progress.md` / `results/stage3/`.
- **2026-10-17** — Decisions: ρ grid {0.95, 0.98, 0.99, 0.995, 0.998} + extra 1.0, colour-SVM
  gamma_scale kept. Zoo spec list + `slurm/zoo.sbatch` (seeds 0–3 → 960 models), detector code
  (`probes/`, `detector/`, `scripts/detect.py`, `slurm/stage3.sbatch`). Fixed: LR target
  `predict_log_proba` returned −inf on confident inputs; detector uses a floored scaler and
  clips reliance predictions. 85 tests pass.
- **2026-10-17** — Added the "Open decisions" section (ρ grid, ρ = 1.0, colour-SVM
  `gamma_scale`, ResNet and LSB).
- **2026-10-17** — Pilot results analysed (progress.md). Added `--rhos` to `scripts/pilot.py`,
  `slurm/pilot_topup.sbatch` (ρ 0.995/0.998/0.999), zoom plot + `hp_*` columns in the
  pilot summary, `scripts/show_hparams.py`. `-C 2080ti` selects RTX 2080 Ti nodes.
- **2026-10-16** — `slurm/pilot_all.sbatch` (both pilot stages in one job); `run_pilot.sh`
  now defines a `run_pilot <stage>` function.
- **2026-10-16** — Ada SLURM scripts (`slurm/`), `log.md`, `progress.md` (not yet run).
- **2026-10-16** — Pilot code written (not yet run or tested): `eval/metrics.py`,
  `zoo/` (spec, run, precompute, launch, pilot), `scripts/pilot.py`,
  `scripts/summarise_pilot.py`, `tests/test_metrics.py`, `tests/test_zoo.py`;
  `FeatureStore` gained `autosave=False` + `flush()`.
- **2026-10-16** — Module A: target interface, CNN, MLP, ResNet-18 linear probe, LR,
  Nystroem SVM, FeatureStore, shared torch training loop, 62 tests passing. Real-MNIST
  smoke test of every target (see Results). CNN input standardisation on by default.
  Added torch, torchvision, scikit-learn, scikit-image, scipy, joblib.
- **2026-10-16** — Added `CLAUDE.md` (agent instructions + handoff log) and this README.
- **2026-10-16** — Switched to 5 paired classes; reordered palette so the 5 active
  colours are well separated; regenerated mappings and previews. 35 tests and all
  Stage 0 checks pass.
- **2026-10-16** — Dataset generation implemented (colour + LSB, 5 splits, exact-count
  cue assignment, deterministic seeding), tests and `check_data.py`.
