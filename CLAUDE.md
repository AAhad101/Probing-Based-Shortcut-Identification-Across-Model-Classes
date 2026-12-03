# CLAUDE.md — agent instructions for this repo

This file is read by every Claude agent working on the project (one on the Mac, one or
more on the GPU cluster). It holds the rules and the shared state agents need to
coordinate. The submission README (reproduction guide) is `README.md`; the developer handbook (progress
tracker, every command, decisions, changelog) is `docs/DEVELOPMENT.md`.

**Project:** "Probing-Based Shortcut Identification Across Model Classes" (SMAI course
project, Kaushik Yadala & Abdul Ahad Shoeb). Proposal: `docs/SMAI_Proposal_Abdul_Kaushik.pdf`.
Train a zoo of models on MNIST with a planted shortcut cue (colour or LSB), feed
probes through each frozen model, and train a meta-classifier on the probe outputs to
predict (i) which class->cue mapping the model was trained under and (ii) how much it
relies on the cue (reliance = acc(TEST-A) - acc(TEST-B)).

## Keeping docs current (required)

After any change that adds/removes files, changes behaviour, changes a config, finishes
a pilot stage or produces results:
1. Update `docs/DEVELOPMENT.md` (status tracker, structure, usage, decisions, changelog), and
   `README.md` if a reproduction step, path or result in it changed.
2. Update this file if a rule, invariant, command or the current state changed.
3. Add an entry to the **Handoff log** below.

After anything is **run** (checks, training, pilot stages, zoo):
4. `log.md`: append a dated section with the command, machine and the full output /
   result tables (Ada jobs do this automatically; add runs done by hand).
5. `progress.md`: update the status table, key results (with interpretation), open
   decisions and next steps, and add a row to the run-history table (Ada jobs add the
   row automatically; you still update the interpretation).

Keep this file short: rules and current state only. History goes in the changelog of `docs/DEVELOPMENT.md`.

## Machines

| Name | Hardware | Use for |
|---|---|---|
| `mac` | MacBook (CPU / Apple MPS), sandboxed Claude Code | code, tests, small runs, docs |
| `cluster` | IIIT Ada (SLURM 26.05): nodes of 4x GTX 1080 Ti or RTX 2080 Ti, 40 CPUs, 128 GB, Ubuntu 22.04 since the Nov 2026 maintenance (the pinned 18.04-era env still works) | zoo training, pilot runs |

Storage on Ada: home (`/home2/$USER`, 50 GB, backed up) holds the project. Finished artifacts that no
job needs go to `/share1/$USER/smai_project_archive/` (login node only, quota 25 GB **and 3,000 files**:
always one tar per folder, plus `SHA256SUMS`) and a copy to `artifacts/ada_archive/` in the Mac checkout.
Archived 2026-11-20: `pilot`, `pilot_test`, `zoo_test2` (restore: `tar -xf /share1/$USER/smai_project_archive/<name>.tar -C artifacts`).
Never touch `/share1/$USER/rahul` (not this project). The project is synced between machines with git. **Never commit `artifacts/`** (MNIST
cache, model weights, features, previews); it is gitignored. Results that other agents
need go in a small summary file under `results/` (committed) or in the Handoff log.

## Environment

```bash
uv sync                                 # Python 3.12 venv in .venv
uv run pytest -q                        # unit tests (synthetic data, < 1 s)
uv run python scripts/check_data.py     # Stage 0 checks on real MNIST + previews
```

- Python is pinned to 3.12 (`requires-python = ">=3.12,<3.13"`).
- `mac` sandbox only: set `UV_CACHE_DIR=$TMPDIR/uv-cache` and `MPLCONFIGDIR=$TMPDIR/mpl`;
  `~/.cache` and `~/.matplotlib` are not writable there. If an unrelated venv is active,
  uv warns about `VIRTUAL_ENV`; it is harmless (or run `deactivate`).
- MNIST is downloaded once to `artifacts/mnist/mnist.npz` (mirrors in `data/base.py`).
- **Ada (`cluster`)**: one-time `bash slurm/setup_ada.sh` on the login node, then submit
  `slurm/*.sbatch` from the project root (see `docs/DEVELOPMENT.md` "Running on the Ada cluster"). Ada
  has its own pinned env (`slurm/requirements-ada.txt`, torch 2.5.1+cu118) because
  Ubuntu 18.04 cannot run the lock file's wheels: use `.venv/bin/python` there, **never
  `uv run` / `uv sync`**. Code must keep working with those older versions (torch 2.5,
  numpy 2.2, sklearn 1.6, skimage 0.25). Partition `u22` (GPU, default); `u22-cpu` exists but rejects
  account `research` (2026-11-20), so CPU-only jobs go on `u22` without `--gres`. The
  guide's `short`/`long` partitions do not exist. Account `research`, QoS `medium`: max 4
  GPUs / 40 CPUs per user, 4-day jobs.
- ResNet-18 ImageNet weights come from torch hub (`$TORCH_HOME/hub/checkpoints/`). In the
  `mac` sandbox torch's own download gets corrupted by the proxy (hash mismatch); fetch
  `https://download.pytorch.org/models/resnet18-f37072fd.pth` with curl into that folder
  and set `TORCH_HOME`. On `cluster`, download it once before launching parallel jobs.

## Invariants — do not break these

Data
- Images are `uint8 [N, 28, 28, 3]` RGB for both families. Labels are class ids.
- Dataset: `SP_DATASET` (unset/`mnist` -> `configs/data.yaml`, `cifar` -> `configs/data_cifar.yaml`).
  CIFAR-10 is grayscale + centre crop 32 -> 28 so every invariant here holds unchanged; its class ids
  play the digits' role. Never point a CIFAR run at MNIST folders or vice versa (CIFAR uses
  `artifacts/cifar*`, `results/cifar/`). CIFAR zoo: all five kinds (lr/svm added 2026-11-16 at the user's request), seeds 0-7 dev + 16-19 test.
- **5 classes, paired digits** `[[0,1],[2,3],[4,5],[6,7],[8,9]]`, so 5 cues. Chance
  accuracy and the uninformative rho are both **0.2**. Model outputs are `[N, 5]`.
- `configs/mappings.yaml` holds 4 mutually deranged class->cue mappings (detector chance
  25%). Regenerate only with `scripts/make_mappings.py --force`, and only if `classes`,
  `num_mappings` or `seed` change — doing so invalidates every trained zoo model.
- Datasets are never written to disk: `DatasetBuilder.make_split(family, mapping_id,
  rho, seed, split)` regenerates them deterministically. A zoo model only needs to
  record those arguments.
- Cue assignment is family-independent: colour and LSB with the same args share labels
  and cue ids.
- Splits: `train`/`val` (MNIST train, correlated at rho), `test_a` (MNIST test, rho),
  `test_b` (same images, every (class, cue) balanced), `test_c` (same images, never the
  mapped cue).
- All randomness goes through `utils.seeding.derive_rng(base_seed, *keys)`. Keys in use:
  1 val split, 2 LSB patterns, 3 mappings, 10 cue assignment, 11 cue-only labels,
  20 target hyperparameters, 30 probe sets (sub-key = each type's `rng_id` in
  `configs/probes.json`: never renumber or reuse one), 40 bootstrap replicates (`final_report.py`), 50 learned-probe init and model order (`learned/train.py`), 60 permutation shuffles (`explain_attribution.py`), CelebA: 70 train/val subsets, 71 head hyperparameters, 72 probes, 73 fine-tune hyperparameters, 74 probe pool; 75 CelebA learned-probe init and model order (`celeba/learned.py`), 80 open-world clean digits (`scripts/invert_cues.py`), 81 anchor digits for anchored learned probes (`scripts/learn_probes.py`). Pick
  a new unused key for new purposes and list it here.
- Seeds: zoo seeds 0-19, pilot seeds 100+. **Zoo seeds 16-19 are the locked detector test set**
  (`zoo.zoo.TEST_SEEDS`): never used to train, tune, compare or choose detectors (probes,
  variants, heads, hyperparameters) — `detect.py` drops them; they are scored once, at the end.
  Develop on `DEV_SEEDS` 0-15 only, and don't look at detector results on 16-19 before then. Zoo specs (`zoo/zoo.py`) cross every seed with
  every mapping (pilot specs do not: there seed fixed the mapping — never use pilot models
  for detector training). Zoo ρ grid {0.95, 0.98, 0.99, 0.995, 0.998} + extra 1.0
  (analysed separately); detector main results exclude ρ = 1.0.
- Detector: descriptors are `predict_log_proba` on fixed probes (`probes/`); every target's
  log-probs must be finite (no log(predict_proba)). CV is leave-one-seed-out; detector
  hyperparameters are tuned only inside training folds.

CelebA (`src/shortcut_probe/celeba/`, `configs/celeba.yaml`) — separate pipeline, none of the MNIST
invariants on image shape / 5 classes apply. Binary target Smiling, mappings = (attribute, ±) over
the config's `attributes`, `mapping_id = 2*attr_idx + (0 if + else 1)`; changing `target`,
`attributes`, `seed`, `n_train`, `n_val` or `probe_pool` invalidates the whole CelebA zoo. Images
uint8 [224, 224, 3] (centre crop + bilinear), backbones normalise internally. Model subsets are
regenerated from (mapping, rho, seed), never saved. Seeds 16–19 are the locked CelebA test set as
on MNIST; meta.py `--score-test` runs once. Data, features and the zoo live in `artifacts/celeba/`.

Models (`src/shortcut_probe/targets/`)
- Every target implements `targets.interface.Target`: `fit(train, val) -> stats`,
  `predict_proba(x_uint8) -> [N, 5]`, `predict_log_proba`, `num_params`, `save`;
  reload with `load_target(path)`. Build with `make_target(kind, family, seed)`; kinds
  are `cnn`, `mlp`, `resnet_linear`, `lr`, `svm`.
- Hyperparameters depend only on (kind, family, seed), so one seed = one architecture
  across all mappings and rho values. Torch init is seeded from the same seed.
- ResNet/HOG features for training go through `FeatureStore` (cache keyed by family,
  source, base_idx, cue). It is not multi-process safe: fill it in one process first.
- **LSB must survive the pipeline:** no augmentation, no bf16 (fp32 or fp16 only),
  nearest-neighbour upsampling for the ResNet target, no blur/resize that mixes pixels.
- LSB-family classical targets use raw pixels (HOG cannot see LSB); keep a small
  HOG-LR LSB run as a negative control.

Code style
- Match the existing code: type hints, short docstrings, numpy-first, small modules.
- Every new module gets tests in `tests/` that run on synthetic data (see
  `tests/conftest.py`), without downloading MNIST or needing a GPU.

## Current state

- Done: data, targets, pilot (Stages 1–2 + top-up), ρ grid decided, zoo seeds 0–3 (960
  models in `artifacts/zoo` on Ada), probes/descriptors/detector, Stage 3 mini detector
  (`results/stage3/`, verdict: go).
- Full zoo complete: 4,800/4,800 (jobs 26098 + 26291, `artifacts/zoo` 14 GB on Ada); locked
  test seeds 16–19 dropped by `detect.py`.
- Probes: 9 fixed types in 3 tiers (`configs/probes.json`), 64 each; meta-classifiers one file
  each in `detector/` (lr, mlp, rf, mtl heads).
- Experiments (user-approved): `types`, `tiers`, `cumulative` probe groups
  (`configs/probe_groups/`); rf/mtl only on groups marked heavy, 300 trees; mlp/rf/mtl tune
  on 4 seed-grouped inner folds (lr: leave-one-seed-out). Outer CV: leave-one-seed-out.
  All three ran on Ada (jobs 45093–45096; `results/detector/`; analysis in progress.md).
- **Final-evaluation plan (user decided 2026-10-31, script not written yet):** keep all 4 heads;
  per family and per head, pick hyperparameters by leave-one-seed-out CV on dev seeds 0–15 using
  **tier 0 + logp** only (existing grids); fix those, train on all dev seeds and score locked
  seeds 16–19 once for tiers 0, 1, 2 × variants logp, centred, entropy. Then compare.
  MLPs keep 1 hidden layer (user, 2026-10-31). **Done**: jobs 50291 (tune) + 50767 (test seeds
  scored once) → `results/final/`, analysis in progress.md. The test seeds are now spent:
  any change to probes/heads/grids made after this must be reported as post-hoc.

- **CelebA (2026-11-20):** CelebA downloaded + set up on Ada (`artifacts/celeba`, weights in `artifacts/torch`,
  `artifacts/hf/open_clip`); `n_val` 900. Pilot chain submitted (jobs 94030 prepare → 94031 features → 94032
  pilot, 1,944/1,944, 45 min). ρ grid chosen 2026-11-20 by the MNIST evenness rule: {0.7, 0.9, 0.95, 0.98, 0.99}
  + 1.0 (`scripts/celeba/choose_rho_grid.py`). **Done**: 94123 heads (8,640), 94124 finetune (576, all on GPU),
  94125 meta → `results/celeba/meta/` (test mapping 0.99, reliance Spearman 0.91–0.98). **CelebA test seeds
  16–19 are spent**: any later CelebA probe/head/grid change is post-hoc. Learned probes (post-hoc, job 107506) in
  `results/celeba/learned/`.

## Handoff log

Newest first. One entry per work session: date, machine, what changed, what is next,
anything blocking. Keep about 10 entries; move older ones into the changelog of `docs/DEVELOPMENT.md`.

- **2026-12-03 · mac (report polish)** — `report/` synced from the user's Overleaf export, then: grammar/spelling pass
  (American spelling throughout), outlines above written text commented out (`\showoutlinefalse`), floats paired into
  shared rows and anchored (`[!htb]`, two `[H]`), ProbeGen cited (`kahana2025probegen`) and the bibliography re-enabled.
  Local compile: content ends mid page 8. `local_compile.sh` now stubs `\citep`/`\citet`. Abstract is empty (user's).
  Then (user): no abstract, appendix line removed; added protocol/metrics, pilot + zoo findings, head comparison,
  ConvNeXt-T transfer, open-world method descriptions; 14 citations (6 new bib entries); no table beside an image.
- **2026-12-03 · mac (tidy)** — Submission tidy, no code moved: old README → `docs/DEVELOPMENT.md` (handbook +
  changelog; update it instead of README from now on), new `README.md` = reproduction guide (keep its
  commands/paths in sync), proposal → `docs/`, root `*.zip` gitignored. Hugging Face upload and meta-classifier
  refit-and-save: user said skip for now (the meta-classifiers were never saved; they would need a refit on
  dev seeds + check against `results/*/predictions.csv`). Report: Results and Explaining sections written.
- **2026-12-03 · mac (later)** — Report scrapped and rebuilt as a conference-paper outline (user's structure:
  Intro / Methodology (base: MNIST, ρ+reliance, zoo, fixed probes, heads, learned probes; extensions: CIFAR,
  CelebA) / Results (MNIST + SVM anchored fix, CIFAR, CelebA) / Explaining / Open world / Conclusion). 10 pt,
  5.5 × 9 in text block; 6 tables filled from the talk's result slides, single-example figures from
  `report/figures/paper/make_paper_figures.py`, new diagram `diagrams/pipeline_full.tex` (learned-probe branch).
  Previous drafts in `report/sections/unused/`. Bibliography commented out until the first \cite.
  Later: 2 cm margins, compact captions/float gaps, learned-pipeline diagram at 0.7 width, colour learned probe
  = index 7. **Full report context for a new conversation: `docs/report_handoff.md`**; helper scripts
  `tools/report/{local_compile.sh,make_zips.sh,texlyre_zip.py,wrap_tex.py}`.
- **2026-12-03 · mac** — Report restructured for the 8-page single-column conference format (user): sections
  00-08 (abstract, intro, related work, setup+data, method, MNIST results, extensions, discussion, conclusion),
  page budget in a comment at the top of each file; old section/appendix files kept in `report/sections/unused/`;
  no TOC, appendices off. The user's own text kept verbatim; §1.2 + §2 condensed into one Related Work section;
  §4 folded into §3. Later: Related Work taken out of the build (file kept), new sections 07_explanations and
  08_open_world (outlines with real numbers from progress.md / results summaries); learned probes dropped from
  the report (user: not an important extension). Backup of the pre-restructure report in `$TMPDIR/report_backup_pre8p` (Mac, temporary).
- **2026-12-02 · mac** — Report skeleton `report/` for Overleaf (user writes it by hand: structure only, no text):
  `main.tex` + `sections/` (00-15, appendices A-E) with grey `outline` writing prompts, skeleton tables, 119 figures
  copied into `report/figures/<section>/`; the talk's diagrams redrawn natively in TikZ, one file each in
  `report/diagrams/` (`\diagram{file}{label}`, styles in `diagrams/styles.tex`). Uploads (not committed): `report.zip`
  (Overleaf), `report_texlyre.zip` (TeXlyre project-export layout: manifest.json, projects.json, projects/<id>/files/).
  Written as prose at the user's request: §1.2 prior work (8 method families, R1-R6, filled ✓/✗ table) and §2
  Related Work (6 subsections; fixed lonely \item errors after the outline lines had been deleted); §2 restructured; `references.bib` 35 entries (one field per line); all report sources reflowed to
  ≤ 80 columns, one sentence per line (checked: LaTeX input and PDF text unchanged) (proposal refs + standard papers), bibliography on. Compiles (checked locally with uncached packages skipped).
- **2026-11-30 · mac → Ada** — CelebA learned probes (user: train on dev seeds, score on the spent seeds 16-19, no new
  test seeds): `celeba/learned.py` (TorchHead = saved lr/svm/mlp heads as torch, FaceGenerator / AnchoredFaces at 224,
  one backbone pass per step), `scripts/celeba/learn_probes.py`, `slurm/celeba/learn_probes.sbatch`,
  `configs/learned_runs/celeba.txt`; rng key 75; 199 tests pass. Train head-zoo seeds 0-11, stop on 12-15. Jobs 107477
  (pilot) + 107506 (1 h 31 min, 4/4 OK): anchored on faces ≤ 48/255 → mapping 0.996-1.000 (fixed 0.98-0.99), generator
  from scratch 0.93-0.96. Analysis in progress.md. Also: CIFAR artifacts copied from the GCS bucket to the user's
  `artifacts/` (cifar_zoo 2,880, cifar_zoo_test2 960, cifar_pilot, cifar_detector). Later: `talk.tex` +3 CelebA
  learned-probe slides (how, results, probe images; 135 pages), `results/celeba/learned/generator_k64/start_end.png`.
- **2026-12-01 · mac** — `talk.tex` +1 slide after "What the generator learns": LSB probes as lowest-bit planes (from scratch
  vs anchored ε 2), figure `presentation/figures/make_learned_lsb.py`; 138 pages.
- **2026-12-01 · mac** — `talk.tex`: `\extmap{k}` (extensions map, stages 09-13) + overview slide at the start of LEARNED
  PROBES; section pages switch to it when the checkpoint is > 7 (checkpoints 9-13 now). 137 pages.
- **2026-11-30 · mac** — `talk.tex` +1 slide after "Class visualisation: results": hidden tint of the plain class-vis
  (change ×20, chroma swatch, cosine to the 5 cues), figure script `presentation/figures/make_classvis_chroma.py`; 136 pages.
- **2026-11-30 · mac** — `talk.tex` updated to 132 pages / 16 sections (user: everything not yet in the deck, CelebA
  with its mappings, Grad-CAM-style work): anchored-probe slides (section 11), sections 13 CelebA, 14 Explaining the zoo
  (now results, not proposals), 15 Open world, 16 Challenges (+ CelebA rows) and a one-table summary. New figures via
  `presentation/figures/make_update_figures.py` (the class-vis demo crop comes from the user's uncommitted
  `results/explain/class_vis/` in the main checkout). Compiles with tectonic.
- **2026-11-29 · mac → Ada** — Anchored learned probes (user: fix the LSB-SVM blind spot by starting from a real
  digit): variants `anchored_direct` / `anchored_generator` (`learned/generator.py:AnchoredProbes`): probe = grey val
  digit (rng key 81) + eps·tanh(r)·mask, `--anchor-eps` (1/255 units), `--anchor-mask all|digit`. Cause measured: noise
  / generator probes give RBF kernel 0 on the scaled raw pixels, so SVM output and gradient are constant; real digits
  keep kernel 0.7-0.9, tolerate ≤ 2/255 everywhere or 16/255 on the digit only. 4 post-hoc LSB runs
  (`configs/learned_runs/anchored.txt`), eval on val seeds 16-19 only; 192 tests pass. Done: job 107368 (22 min):
  ε 2 anywhere → SVM mapping 0.24 → 1.00, all kinds 1.00, reliance 0.95 (random_mix 0.97 / 0.92); digit-only mask fails
  (LSB cue lives on the background). Analysis in progress.md. Optional next: score on spent seeds 20-23 (post-hoc).
- **2026-11-20 · mac → Ada** — User: Way 1 (per-class probe readout / head) abandoned; cue synthesis kept as an extension
  of the class-vis demo. `openworld/class_vis.py`, `scripts/class_vis_mapping.py`, `slurm/class_vis_mapping.sbatch`; job
  95477 (14 min): colour mapping 0.96 (robust), LSB 0.91 (plain). Results `results/openworld/class_vis/`, analysis in
  progress.md. Also: openworld job 94985 done (inversion results), CelebA analyses 94888-94891 fetched (not yet written
  up); `run_logged` now in `slurm/env.sh`. Run GPU work on Ada, not on the user's Mac (user, 2026-11-20).
- **2026-11-20 · mac** — Open-world output written (user: per-class cue instead of 4 mappings, plus cue
  synthesis with the learned generator): `openworld/` (readout: per-class argmax / Hungarian / closed-world
  decoding, class-equivariant rows; inversion: free (tier 0) and stamp (tier 1, cue type known) trigger
  inversion through frozen zoo models, sources generator (frozen weights, fresh z) / generator_free / direct),
  `scripts/invert_cues.py`, `scripts/openworld_readout.py` (matrix: zero-training from the cue matrices;
  head: leave-one-mapping-out per-class head), `slurm/openworld.sbatch`; rng key 80; 185 tests pass. All
  post-hoc, MNIST dev seeds only. Matrix readout (local): colour per-class 0.90, LSB 0.48. CelebA post-hoc
  analyses (commit 1814491) also pending submission on Ada; `ood` zoo part = convnext_t heads, seeds 16-19,
  held out of every detector fit. Submitted on Ada: 94888 convnext features → 94889 ood heads → 94890 ood analysis;
  94891 CelebA analysis (default steps); 94892 open-world (MNIST). Next: fetch `results/celeba/analysis/`,
  `results/openworld/`, analyse, update progress.md.
- **2026-11-20 · mac → Ada (ssh)** — CelebA chain finished: fine-tune 94124 (gnode060, 5 h 49 min, 576/576,
  0 errors, CUDA on all 4 shards), meta 94125 (42 min) scored the CelebA test seeds once. Tier-0 mapping
  0.986-0.992 (chance 0.125), reliance Spearman 0.91-0.98 (ρ-only oracle 0.786); entropy control strong here
  (0.96 mapping), logp ahead by ~0.02-0.03. Analysis in progress.md; results copied to `results/celeba/` on the
  Mac. Job 94126 `predict_test` belongs to the user's `rahul/` work, not this project: never touch it.
  Next (optional, user's call): bootstrap CIs from `results/celeba/meta/test/predictions.csv`, slides.
- **2026-11-20 · mac → Ada (ssh)** — CelebA on Ada: official files downloaded with gdown (into `.venv`) to
  `artifacts/celeba`; `setup_celeba.sh` OK (resnet50 / vit_b16 / CLIP weights, 16 tests). Fixes: `n_val` 1000 → 900
  (+Eyeglasses val cell at ρ 1.0 has 490 images), MLP head weights fp16, open_clip cache → `HF_HOME/open_clip`
  (it had written to `~/.cache/clip`; file moved into the project), CPU jobs on `u22` with 38 CPUs (`research`
  is rejected by `u22-cpu`; 40 CPUs never schedulable). uv cache cleaned (5 GB). Submitted 94030 → 94031 → 94032
  (Slurm estimate: start 2026-11-22, low fair-share). Next: read `results/celeba/pilot/summary.md`, fix the ρ grid,
  then `STAGES="heads finetune meta" bash slurm/celeba/submit_all.sh`.
  Later (03:20): pilot done (94032, 1,944/1,944); grid {0.7, 0.9, 0.95, 0.98, 0.99} by the MNIST rule (user asked
  for it while asleep); submitted 94123 heads → 94124 finetune → 94125 meta. Fine-tuning has never run on a GPU
  before: check the first shard logs (`logs/slurm/celeba-ft-94124-shard*.txt`). Archive: `pilot`, `pilot_test`,
  `zoo_test2` moved to share1 + Mac copy (see Storage note).
- **2026-11-19 · mac** — CelebA real-shortcut zoo written (user: features, heads, fine-tuned subset,
  meta-classifiers, sbatch + master): `celeba/` package, `scripts/celeba/`, `configs/celeba.yaml`,
  `slurm/celeba/` (`setup_celeba.sh`, prepare/features/pilot/heads/finetune/meta `.sbatch`,
  `submit_all.sh`, `all.sbatch`); rng keys 70–74; 167 tests pass. Full CLI chain + the CPU sbatch files
  ran on synthetic CelebA (tiny backbone); GPU sbatch files only syntax-checked. Zoo: 8,640 head models
  + 576 fine-tuned + 1,944 pilot. Next: user downloads CelebA to `artifacts/celeba` on Ada, runs
  `setup_celeba.sh`, then the pilot (`STAGES="prepare features pilot"`) before fixing the ρ grid.
- **2026-11-19 · mac** — Class visualisation demo `scripts/class_visualisation.py` (start from one test image, push
  to each class; `--robust` = jitter + blur + TV) → `results/explain/class_vis/`. Plain ascent = adversarial
  examples; robust version shows each class as a wash of its cue colour. Merge of Ada job 92739 resolved.
- **2026-11-19 · mac** — Grad-CAM-style explanations written (user: code all three, we run them): `explain/`
  (heads → torch, attribution, saliency, cue_matrix), `scripts/explain_{attribution,saliency,cue_matrix}.py`,
  `slurm/explain.sbatch` (PARTS), cloud stage `explain`; rng key 60; 13 new tests. All post-hoc, dev seeds only.
  Smoke runs on the Mac (MNIST seeds 0-1): cue matrix 80 s/seed; saliency shows the LSB-SVM gradient is exactly 0
  and CNN/MLP/LR gradients peak on the always-black border. Slides: cue_only is tier 2 (was wrongly tier 1).
  CIFAR done on Cloud Run (cifar-q5sjj, 36 min): `results/cifar/explain/`, analysis in progress.md.
  Next: user runs `sbatch slurm/explain.sbatch` (MNIST, Ada).
- **2026-11-18 · mac** — `talk.tex`: new last section 14 EXPLAINING THE ZOO (6 frames incl. section page): Grad-CAM
  primer + 3 proposed ideas (descriptor attribution, probe-pixel saliency on learned probes, cue→class matrix from
  tier-1 cue_only probes) + comparison table. Proposals only: nothing implemented or run; diagrams are illustrations.
- **2026-11-17 · mac** — `talk.tex` +13 slides (96 PDF pages): learned probes now have generator / reader
  architecture diagrams, a seed-role strip (MNIST vs CIFAR) and per-model-class heatmaps; CIFAR has a models + Cloud
  Run pipeline slide, protocol strip, dev CV table, chosen hparams, test CIs, fixed and learned per-class heatmaps.
  `final_report.py --dir results/cifar/final` (SP_DATASET=cifar) made CIFAR bootstrap CIs + figures from saved
  predictions (nothing re-scored); `scripts/learned_by_kind_fig.py` makes the learned per-class heatmaps.
- **2026-11-17 · mac** — `presentation/talk.tex` brought up to date (70 frames + section pages, compiles with
  tectonic): section 11 now LEARNED PROBES with results (protocol, 3 sources, probe images, MNIST 20-23 mapping /
  reliance vs random, SVM blind spot, ProbeGen + reader weight decay, ablations + transfer, conclusions); new section
  12 CIFAR-10 (setup, pilot ρ grid, zoo, fixed-probe test, why LSB is harder, learned probes, MNIST vs CIFAR);
  challenges split in two. New figures `presentation/figures/{learned_probes_colour,cifar_*}.png`.
- **2026-11-17 · mac** — Analysed Ada jobs 86436 (neural-only, 3/3) + 86458 (FINAL test seeds 20-23, 41/41).
  MNIST seeds 20-23 are now spent; any later learned-probe change is post-hoc. Results in progress.md.
- **2026-11-17 · mac** — CIFAR test seeds 16-19 scored once (cifar-r4lqp, `results/cifar/final/`). CIFAR learned
  probes, MNIST protocol (user): train dev 0-7, stop on 16-19, test once on a new CIFAR zoo 20-23
  (`artifacts/cifar_zoo_test2`, kept out of cifar_zoo). `--rhos` added to learn_probes / eval_learned (default
  MNIST grid); `configs/learned_runs/cifar.txt` (12 main + 3 neural-only); stages `learn`, `learn_test` in
  run_cifar.sh; 138 tests pass. Done: 15 runs validated (16-19) and scored once on CIFAR test seeds 20-23
  (spent); analysis in progress.md.
- **2026-11-17 · mac** — User: leave the LSB-SVM blind spot as a limitation; add a transfer test. New
  `configs/learned_runs/neural_only.txt` (3 LSB generator runs, `--kinds cnn mlp resnet_linear`, seeds 0-2; colour
  needs none: its lr/svm are HOG, never trained through). `summarise_learned.py` gains a transfer table. Next: user
  runs it on Ada, then `eval_test2.sbatch` (now 41 runs incl. these). Not run yet. `THEN_TEST2=1` on
  learn_probes_node.sbatch submits eval_test2 automatically once all runs succeed (user wants both overnight).
- **2026-11-16 · mac** — User asked for classical models on CIFAR too: `cloud/run_cifar.sh` KINDS now all five
  (lr/svm on `CPU_WORKERS`=16 per task, 1 thread). No target code change (dataset-agnostic); Mac smoke 16/16
  ok (lr 12-36 s, svm 38-66 s). Zoo top-up (1,152 models) running; descriptors + tune must be redone with
  them (the earlier neural-only hparams are superseded). Test seeds still unscored.
- **2026-11-16 · mac** — Test zoo 2 done (job 85720, gnode088): 960/960 in `artifacts/zoo_test2` (Ada),
  zoo-level reliance matches the main zoo per kind. Next: `eval_test2.sbatch` once, user's call.
- **2026-11-16 · mac** — CIFAR on Cloud Run: data + ResNet weights uploaded, job `cifar` deployed,
  check OK (RTX PRO 6000), pilot done (13 min, analysis in progress.md). User decided the CIFAR grid
  {0.6, 0.8, 0.9, 0.95, 0.98} + 1.0 and cnn/mlp cap 30 on CIFAR (`DATASET_OVERRIDES`, 138 tests).
  Zoo started (3 tasks). Next: zoo_summary, descriptors, tune, then test once.
- **2026-11-16 · mac** — Seed 20-23 test jobs written, not run: `slurm/zoo_test2.sbatch` (960 models →
  `artifacts/zoo_test2`, GPU check, exit 3 + opt-in `RESUBMIT`, fails if < 960, summary `results/zoo_test2/`)
  and `slurm/eval_test2.sbatch` (FINAL test: 38 runs with eval_s16-19 minus `*_limit*`, or `RUNS=<file>`;
  refuses unless 960 models; skips runs with `eval_s20-23/results.csv`; `DRY_RUN=1` lists only). env.sh:
  `find_working_gpus`, `resubmit_excluding_this_node`, `zoo_complete`. Seeds 20-23 need no code change
  (hparams/data derive from any int seed); keep them out of `artifacts/zoo` (detect.py/final_eval.py
  would count them as dev seeds). Next: user submits zoo_test2 (`--exclude=gnode066,gnode069,gnode076`);
  eval_test2 only when the user decides — it spends the test set.
- **2026-11-16 · mac** — User decided: learned probes keep the 1-layer reader (hidden 128, wd 1e-2);
  paper-generator / 6-layer-reader runs are post-hoc ablations only. Next: seeds 20-23, CIFAR cloud runs.
- **2026-11-16 · mac** — Analysed the 6-layer-reader retry (job 85500, gnode090, 33 min, 4/4 OK,
  post-hoc, val seeds 16-19). With weight decay 1e-2, both generators stay stuck at loss 2.387 for all
  50 epochs. With weight decay 0, our generator trains (mapping 0.97-0.99, ρ 0.82-0.90, ≈ our 1-layer
  reader); the paper generator escapes only partly (mapping 0.68-0.71, ρ 0.27-0.58; probes collapse
  to one pattern). So the cause is our head weight decay, not patience. Probe sheet
  `results/learned/probes_colour_paper_reader_retry.png`; analysis in progress.md. No new runs pending.
- **2026-11-16 · mac** — CIFAR-10 extension written (user: everything on the Cloud Run RTX PRO 6000,
  neural targets only, zoo + meta-classifier): `SP_DATASET=cifar`, `load_cifar`, `configs/data_cifar.yaml`,
  `zoo.py --shard`, `SP_RUNS_FILE`, `cloud/run_cifar.sh` (stages check/pilot/zoo/…/test), runbook
  `cloud/CIFAR.md`; 137 tests pass. Not run on the cloud yet. Next: user uploads `cifar.npz`, deploys
  the `cifar` job, runs check + pilot, then picks the CIFAR ρ grid before the zoo.
- **2026-11-16 · mac** — Analysed the 10 paper-architecture runs (job 84823, gnode088, 66 min, all OK):
  paper generator + our reader slightly beats ours on colour (mapping 0.995 mlp); the paper's 6-layer
  reader never starts training on colour (loss stuck at chance, early stop by epoch 22; paper
  generator's starting probes are nearly identical), fine on LSB; LSB-SVM blind spot unchanged.
  Analysis in progress.md. User chose a retry: `configs/learned_runs/probegen_retry.txt` (4 colour
  runs, no early stop, ± weight decay). Next: user runs it on Ada, then seeds 20-23.
- **2026-11-16 · mac** — Read the ProbeGen paper (App. C): ours matches latent 32 / lr / batch / no
  activations, but not the layer stack or the reader. Added variant `probegen` (paper's generator,
  cropped to 28) + `--head-layers` (paper's 6-layer reader); 10 post-hoc runs in
  `configs/learned_runs/probegen.txt`; 133 tests pass, Mac smoke OK. Next: user runs
  `RUNS=configs/learned_runs/probegen.txt sbatch --exclude=gnode066,gnode069,gnode076 slurm/learn_probes_node.sbatch`,
  then `summarise_learned.py`; still before seeds 20-23.
- **2026-11-16 · mac** — Analysed the 24 learned-probe runs (job 84109, gnode070, 2 h 53 min, all OK;
  validation seeds 16-19): colour generator mapping 0.97-0.99 vs 0.67-0.85 random (also on HOG
  models it never saw); colour direct fails (pixels barely move at lr 3e-4); LSB both ~0.85 < random
  0.96-0.99 because learned probes are blind for the RBF SVMs (chance) — all other kinds ~1.0.
  `scripts/summarise_learned.py` → `results/learned/SUMMARY_eval_s16-19.md`; analysis in progress.md.
  Next: test zoo seeds 20-23 (not trained yet), then score once; user to decide on any post-hoc runs.
- **2026-11-16 · mac** — Job 84094 (24-run list) landed on gnode069 and did nothing: GPU 0 there has
  crashed ("Unable to determine the device handle for GPU0 0000:02:00.0"), which makes /dev/nvidia-uvm
  fail with EIO, so CUDA fails (999) for all 4 GPUs. Same fault as gnode066; driver version was a red
  herring (gnode069 runs 570). Bad nodes: gnode066, gnode069 (gnode076 suspect). Ada is now Ubuntu
  22.04.5 / Slurm 26.05. `learn_probes_node.sbatch`: opt-in `RESUBMIT=n` (+ `EXCLUDE`) resubmits
  itself with the bad node excluded; gpu_check explains uvm errno 5. Next: resubmit with the excludes.
- **2026-11-16 · mac** — Analysed whole-node timing pilot (job 82277, gnode090, driver 570): all 4
  GPUs OK, 4.8 s/epoch at LIMIT=200, 8-14 min per run incl. full comparison. Full-run estimate
  ~35-50 min per run, ~50 min for all 4 on one node. Cloud Run also verified (RTX PRO 6000 GPU
  check OK, `cloud/README.md`). User decided 2026-11-16: 24 learned-probe runs = 4 main (k=64) + init seeds 1,2 + `--quantise none`
  + k=16/128 (all ablations, fixed before seeds 20-23), list in `configs/learned_runs/all.txt`;
  `learn_probes_node.sbatch` now takes `RUNS=<file>` (family variant k tag [extra args]), runs 4 at a
  time and skips finished runs. Next: `RUNS=configs/learned_runs/all.txt sbatch slurm/learn_probes_node.sbatch`.
- **2026-11-15 · mac** — Timing pilot job 81808 ran on CPU: torch reported "CUDA unknown error" on
  gnode069 although nvidia-smi saw the 2080 Ti (1 epoch / 120 models = 269 s; ResNet descriptors
  ~12 s/model). `env.sh:gpu_diagnostics` + `slurm/gpu_check.py` (nvidia-smi, device files, ulimits, cgroup, raw cuInit code, torch init) run at the start of `learn_probes.sbatch` and `test.sbatch`; the job exits 3 when CUDA is unusable (`GPU_ONLY=1 sbatch slurm/test.sbatch` = check only). Jobs 82235 (gnode066) / 82257 (gnode076), driver 595.99: the job can't reach the GPU Slurm assigns (cuInit 999 / 100); gnode050 (driver 570) works. New `slurm/learn_probes_node.sbatch`: whole node (4 GPUs), tests each GPU, runs the 4 configs in parallel on the working ones (not yet run; scheduler loop untested locally, Mac bash is 3.2). Resubmit with
  `--exclude=gnode069`.
- **2026-11-15 · mac** — Cloud Run (RTX PRO 6000) option for the learned-probe runs: `Dockerfile`
  (Ada pins + torch 2.8 cu128 for Blackwell), `.gcloudignore`, `cloud/run_learned.sh` (task index →
  family:variant), `cloud/README.md` (bucket, deploy, execute). Not built or run yet.
- **2026-11-15 · mac** — Learned probes written (user's plan: ProbeGen generator + direct-pixel
  ablation, train seeds 0–15, validate 16–19, test on new seeds 20–23, no tuning): `learned/`,
  `scripts/{learn_probes,eval_learned}.py`, `slurm/learn_probes.sbatch`; rng key 50; 132 tests pass;
  Mac smoke run OK; `show_learned.py` renders probe sheets; `zoo.sbatch` takes `ZOO_OUT` (test zoo seeds 20–23 → `artifacts/zoo_test2`, kept out of the main zoo). Not run on Ada. Next: timing pilot, then 4 runs at k = 64. Open: Grad-CAM-style
  maps and CIFAR (professor's suggestions) not scoped yet.
- **2026-11-11 · mac** — Reading notes `docs/learned_probes.html` (also a private artifact): how
  MNTD, Universal Litmus Patterns and ProbeGen generate probes, and what maps to our zoo. No code
  changed. Open for the user: which variant(s) to build, probe count, uint8/LSB quantisation.
- **2026-11-04 · mac** — `talk.tex` (68 pages): checkpoints merged into the black section pages
  (`\checkpoint` now stores its content; `\AtBeginSection` in talk.tex draws a white-on-black
  pipeline map + status; theme loaded with `nosectionpages`). Removed the dev-heads slides and
  "Challenges in the detector stage". Test A/B/C + reliance slides moved to the end of section 04
  (before the zoo).
- **2026-11-04 · mac** — `talk.tex`: logp vs entropy-control comparisons now in labelled
  side-by-side columns (dev exp 1/2); test results split into mapping and reliance slides with
  a "better" column from the paired 95 % interval (logp / tie / entropy); wording elsewhere says
  "full descriptor vs entropy control" and calls non-significant gaps ties.
- **2026-11-04 · mac** — `talk.tex` extended to 76 pages: probes (3 example images per type,
  `figures/probes/`, made by `figures/probes/make_probe_images.py`), descriptor variants, one slide
  per meta-classifier, dev CV + final config + test results, learned-probe motivation and next
  pipeline, challenges; checkpoints now cover all 8 stages.
- **2026-11-04 · mac** — New deck `presentation/talk.tex` (36 pages): problem → pipeline → cues →
  mappings/ρ → zoo → reliance labels, with 4 pipeline checkpoint slides (`\pipemap{k}`); new
  figures `zoo_*.png` from `results/zoo/`. Compiles with tectonic. No math at \footnotesize
  (cmmi8 missing in the offline tectonic cache on the Mac).
- **2026-11-04 · mac** — Slides: "What the seed decides" (zoo variability) and "Meta-classifier
  hyperparameters: swept and chosen" (grids + `results/final/chosen_hparams.json`).
- **2026-11-04 · mac** — Added 2 diagram-only slides to `presentation/midterm.tex` (Remaining
  Work): pipeline with fixed probes, and with a learned probe generator. Compiled OK with tectonic.
- **2026-11-03 · mac** — Mid-eval slides `presentation/midterm.tex` (terminal theme, XeLaTeX, 31
  frames): progress doc + probes, protocol, dev experiments, final test + CIs, challenges,
  remaining work. Not compiled (no TeX on the Mac); compile on Overleaf.
- **2026-10-31 · mac** — CIs + figures + one-page summary: `detector/bootstrap.py` (two-stage seed
  bootstrap), `scripts/final_report.py` → `results/final/{bootstrap_*.csv, figures/, RESULTS.md}`;
  rng key 40. 120 tests pass. No refit, test seeds not re-scored.
- **2026-10-31 · mac** — Analysed final evaluation (jobs 50291/50767): test agrees with dev CV;
  colour tier-0 mapping 0.81–0.86, LSB 0.97–1.00; reliance beats entropy for colour (clearly
  from tier 1), not for LSB except RF. Next: CIs from saved predictions (user decides), write-up.
- **2026-10-31 · mac** — Final evaluation written (user's plan): `final_eval.py` + `detector/final.py`,
  `build_fixed` per head, `final_tune.sbatch` → `final_eval.sbatch`; 116 tests pass. Not run.
  Next: user confirms tiers 0/1/2, then runs final_tune, checks hparams, runs final_eval.
- **2026-10-31 · mac** — Analysed tiers (45095) + cumulative (45096): tier-0 mapping 0.72–0.79
  colour / 0.97–0.98 LSB, tier 1 solves colour mapping; tier-0 reliance does not beat entropy
  for any head; heads within a few hundredths (RF best tier-0 reliance). progress.md updated.
- **2026-10-29 · mac** — Analysed job 45094 (types experiment, `results/detector/types/`):
  mapping beats entropy for every type (best tier 0: colour mnist 0.77, lsb mnist_noisy 0.98);
  reliance beats entropy clearly only for cued / cue_only, not cue_partial. Interpretation in
  progress.md. tiers (45095) running, cumulative (45096) queued.
- **2026-10-28 · mac** — Detector split into one file per meta-classifier + RF and multi-task
  MLP heads; reliance tuned by Spearman. Probes moved to `configs/probes.json` +
  `probes/generate.py` (9 types, tiers 0–2), examples in `results/probes/`. 107 tests pass;
  smoke `detect.py` run on a 24-model real zoo OK. Next: user decides probe groups and the open
  items in Current state, then stage3 on Ada (all descriptors get re-probed: types changed).
  Later same day: probe groups → experiment files (types / tiers / cumulative) + Ada jobs
  `descriptors.sbatch`, `detect_*.sbatch`, `submit_detectors.sh`; 109 tests pass, chain
  smoke-tested on a 24-model zoo. Next: user submits on Ada.

- **2026-10-19 · mac** — Added `scripts/zoo_plots.py` (per-model reliance scatter from runs.csv).
- **2026-10-19 · mac** — Locked test seeds 16-19 (`zoo.zoo.TEST_SEEDS`/`DEV_SEEDS`); `detect.py`
  drops them before fitting; test added (87 pass). Final-evaluation step not written yet.
- **2026-10-18 · mac** — Re-run job 26291 trained the 2 missing colour SVMs: zoo is 4,800/4,800.
- **2026-10-18 · mac** — Analysed full zoo (job 26098): 4,798/4,800, 2 colour SVMs lost to dead
  CPU workers that were reported as "0 failed"; fixed the launcher/exit-status reporting (86 tests
  pass). Colour-SVM spread is driven by HOG pixels_per_cell (7 → ~0.8, 4 → 0.04–0.6), not gamma.
  Next: re-run zoo_full for the 2 models; decide on the SVM cell size; then stage3 on 20 seeds.
- **2026-10-18 · mac** — Code audit of targets + zoo runner: no correctness bugs found;
  data invariants re-verified on real MNIST, zoo runs.csv consistent. Fixed summary text
  (zoo cells = seeds × mappings, 960 models per target). Tests 85 pass.
- **2026-10-18 · mac** — Wrote `slurm/zoo_full.sbatch` (seeds 0–19 → 4,800 models, resumes;
  dry-run estimate 2.9 h on 4 GPUs × 2 + 8 CPU workers). Open: colour-SVM gamma sweep
  (3 of 4 colour SVM seeds plateau at reliance ≈ 0.3 even at ρ = 1). Next: user runs it.
- **2026-10-17 · mac** — Analysed zoo seeds 0–3 (job 25384, 960 ok) + mini detector (job
  25385). Headline (agnostic probes, LR): mapping 0.62 colour / 0.82 LSB, reliance Spearman
  0.84 / 0.91; entropy control nearly matches on reliance but not mapping. Verdict: go. Next:
  zoo seeds 4–19, then re-run stage3.sbatch.
- **2026-10-17 · mac** — Decisions made (grid {0.95,0.98,0.99,0.995,0.998} + extra 1.0;
  SVM gamma kept). Wrote zoo spec list + `slurm/zoo.sbatch` (seeds 0-3 → 960 models) and the
  detector (`probes/`, `detector/`, `scripts/detect.py`, `slurm/stage3.sbatch`); fixed LR
  −inf log-probs, MLP head underfitting, scaler blow-up. 85 tests pass; end-to-end trial on a
  tiny real zoo OK. Next: user runs zoo.sbatch then stage3.sbatch on Ada.

- **2026-10-17 · mac** — Top-up (job 24487) analysed: curves smooth, saturate by ρ ≈
  0.998–0.999. Recommended zoo grid {0.95, 0.98, 0.99, 0.995, 0.998} (most even reliance
  spread). Awaiting user decision on grid, ρ = 1.0 and colour-SVM gamma_scale; then
  probes/descriptors/mini detector.
- **2026-10-17 · mac** — Wrote the ρ top-up (`slurm/pilot_topup.sbatch`, `pilot.py --rhos`),
  summary zoom plot + hp_* CSV columns, `scripts/show_hparams.py`. Colour-SVM spread
  explained by hyperparameters (progress.md); fix on hold, ρ = 1.0 decision on hold. Next:
  user runs `sbatch -C 2080ti slurm/pilot_topup.sbatch` on Ada.
- **2026-10-17 · mac** — Pilot Stages 1+2 done on Ada (job 24432, 309/309 ok, ~45 min).
  Analysis in `progress.md`: reliance ≈ 0 below ρ 0.8, rises sharply 0.9→1.0, biggest jump
  between 0.99 and 1.0 (unsampled); LSB LR/SVM rely far more than CNN/MLP; ResNet never
  uses LSB; colour SVM very seed-dependent. Next: user decides on a top-up sweep at ρ
  0.995/0.998/0.999 before fixing the zoo ρ grid; then probes/descriptors/mini detector.

- **2026-10-16 · mac** — Added Ada SLURM scripts (`slurm/`), `log.md` (full run output,
  Mac runs back-filled) and `progress.md` (curated status + run history). Not run. Next:
  user pushes to Ada, runs `setup_ada.sh`, `sbatch slurm/test.sbatch`.
- **2026-10-16 · mac** — Wrote the pilot code (metrics, zoo runner/launcher, pilot spec
  lists, pilot + summary scripts, tests). Nothing run yet, by request — the new tests
  have never been executed. Next agent: `uv run pytest -q`, fix, then
  `scripts/pilot.py --stage 1 --dry-run` and a small `--inline` run before the cluster.
- **2026-10-16 · mac** — Module A done: `targets/` (cnn, mlp, resnet_linear, lr, svm,
  FeatureStore, registry) + `training/torch_train.py`; 62 tests pass; real-MNIST smoke
  test passes for every target on MPS. Not yet run on CUDA — first `cluster` task: `uv
  sync`, `uv run pytest -q`, then time one full-size fit per target on a 2080 Ti. Open
  question: what to do about the ResNet target not seeing LSB.
- **2026-10-16 · mac** — Switched to 5 paired classes, regenerated mappings and
  previews; all tests and data checks pass. Created `CLAUDE.md` and `README.md`. Next:
  target interface + CNN + training loop for pilot Stage 1. Open question: pilot runs
  on `cluster` (CUDA); code should also run on CPU/MPS for tests.
