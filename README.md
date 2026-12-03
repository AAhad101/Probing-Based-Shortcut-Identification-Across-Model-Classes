# Probing-Based Shortcut Identification Across Model Classes

SMAI course project — Kaushik Yadala and Abdul Ahad Shoeb.
Proposal: [`docs/SMAI_Proposal_Abdul_Kaushik.pdf`](docs/SMAI_Proposal_Abdul_Kaushik.pdf) ·
report: [`report/`](report/) · slides: [`presentation/talk.pdf`](presentation/talk.pdf).

**Question.** Given only black-box access to a trained classifier, can we tell *which*
shortcut it learned and *how much* it relies on it?

**Method.** We train zoos of models on data with a planted (or real) shortcut whose
class → cue mapping and strength ρ we control, feed a fixed or learned set of probe images
through each frozen model, and train a meta-classifier on the probe outputs to predict
(i) the class → cue mapping and (ii) the reliance, `acc(TEST-A) − acc(TEST-B)`.

| Dataset | Shortcut | Zoo | Mapping accuracy (tier-0 probes) | Reliance (Spearman) |
|---|---|---|---|---|
| MNIST | colour / invisible LSB, 4 mappings (chance 0.25) | 4,800 models, 5 model classes | 0.81–0.86 / 0.97–1.00; learned probes 0.96–0.99 colour | 0.68–0.92 within ρ |
| CIFAR-10 | colour / LSB | 2,880 models | 0.90–0.95 / 0.78–0.82 | 0.73–0.91 within ρ |
| CelebA | real attribute (Male, Eyeglasses, Bangs, Black hair) × direction, 8 mappings (chance 0.125) | 9,216 models | 0.986–0.992 | 0.91–0.98 |

All numbers are on locked test seeds that were never used for training or model selection
(ranges over the four meta-classifier heads). Full tables: [`results/final/RESULTS.md`](results/final/RESULTS.md),
[`progress.md`](progress.md).

## Contents

1. [Repository layout](#repository-layout)
2. [Setup](#setup)
3. [Datasets and pretrained weights](#datasets-and-pretrained-weights)
4. [Reproducing the results](#reproducing-the-results)
5. [Reproducibility guarantees](#reproducibility-guarantees)
6. [Where the results are](#where-the-results-are)
7. [Model checkpoints](#model-checkpoints)
8. [Further documentation](#further-documentation)

## Repository layout

```
configs/            data (MNIST, CIFAR), class->cue mappings, probe types, probe groups,
                    CelebA settings, learned-probe run lists
src/shortcut_probe/ the library (installed as a package by `uv sync`)
  data/             dataset generation: base images, cue rendering, cue assignment, splits
  targets/          the five target model classes (cnn, mlp, resnet_linear, lr, svm)
  training/         shared torch training loop
  eval/             accuracy on TEST-A/B/C, reliance, cue-following
  zoo/              model specs, training runner, multi-GPU launcher, pilot and zoo spec lists
  probes/           fixed probe sets (3 knowledge tiers) and descriptors
  detector/         meta-classifiers (linear, MLP, random forest, multi-task MLP) + evaluation
  learned/          learned probes (ProbeGen-style generator, direct pixels, anchored probes)
  explain/          attribution, saliency and cue-matrix explanations
  openworld/        cue synthesis (trigger inversion) and class visualisation
  celeba/           the CelebA pipeline (features, heads, fine-tuning, probes, meta-classifiers)
  utils/            seeded random streams, device selection
scripts/            command-line entry points for every stage (scripts/celeba/ for CelebA)
slurm/              job scripts for the IIIT Ada cluster (SLURM); slurm/celeba/ for CelebA
cloud/              Google Cloud Run jobs (CIFAR-10 and learned probes), with runbooks
tests/              pytest suite on synthetic data (no downloads, no GPU)
results/            small committed outputs: summaries, tables, figures, predictions
report/             the LaTeX report (see report/README.md)
presentation/       slides (Beamer)
tools/report/       report helpers: local test compile, Overleaf/TeXlyre zips
docs/               development handbook, reading notes, proposal
log.md              full output of every run (cluster jobs append automatically)
progress.md         curated status, results with interpretation, run history
artifacts/          NOT committed: datasets, model zoos, feature caches (all regenerable)
```

## Setup

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                  # creates .venv from uv.lock
uv run pytest -q                         # 199 tests on synthetic data, ~1 min
uv run python scripts/check_data.py      # downloads MNIST, checks every data invariant, writes previews
```

**On the Ada cluster** (or any older Linux / CUDA 11.8 machine) use the pinned environment
instead of `uv sync`: `bash slurm/setup_ada.sh` on a node with internet (creates `.venv`
with torch 2.5.1+cu118 from `slurm/requirements-ada.txt`, downloads MNIST and the ResNet-18
weights, runs the tests). There, always call `.venv/bin/python`, never `uv run`. CelebA needs
one extra step: `bash slurm/celeba/setup_celeba.sh` (open_clip and backbone weights).

All job scripts are run from the project root, e.g. `sbatch slurm/zoo_full.sbatch`. Each job
logs its full output to `log.md` and a row to the run history in `progress.md`.

## Datasets and pretrained weights

| Data | Source | How it is obtained |
|---|---|---|
| MNIST | <http://yann.lecun.com/exdb/mnist/> (mirrors used: `ossci-datasets.s3.amazonaws.com/mnist`, `storage.googleapis.com/cvdf-datasets/mnist`) | downloaded automatically to `artifacts/mnist/mnist.npz` |
| CIFAR-10 | <https://www.cs.toronto.edu/~kriz/cifar.html> | downloaded automatically (`SP_DATASET=cifar`) to `artifacts/cifar/cifar.npz`; converted to greyscale, centre crop 32 → 28 |
| CelebA | <https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html> (or Kaggle `jessicali9530/celeba-dataset`) | **manual** (non-commercial research licence): put `img_align_celeba.zip`, `list_attr_celeba.txt` and `list_eval_partition.txt` (or the Kaggle CSV equivalents) in `artifacts/celeba/` |
| ResNet-18 (MNIST/CIFAR target) | torchvision ImageNet weights, <https://download.pytorch.org/models/resnet18-f37072fd.pth> | `setup_ada.sh`, or torch hub on first use |
| ResNet-50, ViT-B/16, ConvNeXt-T (CelebA) | torchvision ImageNet weights (`IMAGENET1K_V2`, `IMAGENET1K_V1`, `IMAGENET1K_V1`) | `setup_celeba.sh` |
| CLIP ViT-B/32 (CelebA) | OpenAI CLIP via [open_clip](https://github.com/mlfoundations/open_clip) | `setup_celeba.sh` |

No derived dataset is ever stored: every training and test set is regenerated on demand from
(cue family, mapping, ρ, seed, split).

## Reproducing the results

The stages below run in order; each reads the previous stage's `artifacts/` and writes a
summary to `results/`. Times are measured on one Ada node (4 × RTX 2080 Ti, 40 CPUs); – = not recorded. Every training
job resumes (finished models are skipped). The commands are the ones that produced the
committed results; the job IDs and outputs of each run are in `log.md`.

### MNIST

| # | Stage | Command | Output | Time |
|---|---|---|---|---|
| 0 | data checks | `uv run python scripts/check_data.py` | `artifacts/previews/` | 1 min |
| 1 | pilot (cue learnability, ρ sweep) | `sbatch slurm/pilot_all.sbatch`, then `sbatch -C 2080ti slurm/pilot_topup.sbatch` | `results/pilot_stage{1,2}/` | ~45 min + top-up |
| 2 | model zoo, seeds 0–19 (4,800 models) | `sbatch -C 2080ti slurm/zoo_full.sbatch` | `artifacts/zoo/`, `results/zoo/` | 2 h 34 min |
| 3 | fixed probes + descriptors, detector experiments (dev seeds 0–15) | `bash slurm/submit_detectors.sh` | `artifacts/detector/`, `results/detector/` | – |
| 4 | final evaluation: tune on dev seeds, score locked seeds 16–19 once | `sbatch slurm/final_tune.sbatch`, then `sbatch slurm/final_eval.sbatch` | `results/final/` | – |
| 5 | confidence intervals and figures (no refitting) | `uv run python scripts/final_report.py` | `results/final/{bootstrap_*.csv,figures/,RESULTS.md}` | seconds |
| 6 | learned probes (train 0–15, stop on 16–19) | `RUNS=configs/learned_runs/all.txt sbatch slurm/learn_probes_node.sbatch` | `results/learned/<run>/` | 2 h 53 min (24 runs) |
| 7 | fresh test zoo, seeds 20–23, and the one-time learned-probe test | `sbatch slurm/zoo_test2.sbatch`, then `sbatch slurm/eval_test2.sbatch` | `artifacts/zoo_test2/`, `results/learned/SUMMARY_eval_s20-23.md` | – |
| 8 | anchored learned probes (LSB SVM fix, post-hoc) | `RUNS=configs/learned_runs/anchored.txt sbatch slurm/learn_probes_node.sbatch` | `results/learned/lsb_anchored_*` | 22 min |
| 9 | explanations (attribution, saliency, cue matrix; post-hoc) | `sbatch slurm/explain.sbatch` | `results/explain/` (saliency: `results/learned/*/saliency_mtl/`) | – |
| 10 | open world (cue synthesis, class visualisation; post-hoc) | `sbatch slurm/openworld.sbatch`, `sbatch slurm/class_vis_mapping.sbatch` | `results/openworld/` | – / 14 min |

Small local runs work on any machine (CPU or Apple MPS), e.g.
`uv run python scripts/pilot.py --stage 1 --families lsb --kinds lr --inline` or
`uv run python scripts/zoo.py --seeds 0 --kinds lr --dry-run`.

### CIFAR-10

Same pipeline with `SP_DATASET=cifar` (configuration `configs/data_cifar.yaml`, outputs under
`artifacts/cifar*` and `results/cifar/`). It was run as a Google Cloud Run job:
`cloud/run_cifar.sh` with `STAGE=check|pilot|zoo|zoo_summary|descriptors|dev|tune|test|learn|learn_test|explain`.
Every command is listed in [`cloud/CIFAR.md`](cloud/CIFAR.md); the same scripts run on Ada or
locally with `SP_DATASET=cifar` set.

### CelebA

```bash
bash slurm/celeba/setup_celeba.sh                                   # once, with internet
STAGES="prepare features pilot" bash slurm/celeba/submit_all.sh     # probes, backbone features, pilot
STAGES="heads finetune meta" bash slurm/celeba/submit_all.sh        # 8,640 heads + 576 fine-tuned, meta-classifiers
sbatch slurm/celeba/learn_probes.sbatch                             # learned probes (post-hoc)
```

Outputs: `artifacts/celeba/` (features, zoo) and `results/celeba/` (pilot, zoo summary,
meta-classifier results, analyses, learned probes). The ρ grid is chosen from the pilot with
`scripts/celeba/choose_rho_grid.py`.

### Report figures

`uv run python report/figures/paper/make_paper_figures.py` remakes the single-example figures
of the report from saved results (needs `artifacts/mnist` and the saved learned probes);
`bash tools/report/local_compile.sh` test-compiles the report.

## Reproducibility guarantees

- **Seeds.** All randomness goes through `utils.seeding.derive_rng(base_seed, *keys)`, one
  independent stream per purpose (the list of keys is in [`CLAUDE.md`](CLAUDE.md)). A model's
  data, hyperparameters and initialisation are fully determined by (kind, cue family,
  mapping, ρ, seed).
- **Locked test sets.** MNIST zoo seeds 16–19 were never used to train, tune or compare
  meta-classifiers and were scored once (`scripts/detect.py` drops them; `final_eval.py`
  refuses to re-score without `FORCE=1`). Learned probes were tested once on a separately
  trained zoo (seeds 20–23). CIFAR-10 and CelebA follow the same protocol. Results obtained
  after a test set had been scored are marked *post-hoc*.
- **Cross-validation.** Development uses leave-one-seed-out CV, so every test fold contains
  architectures (hyperparameter draws) never seen in training; meta-classifier
  hyperparameters are tuned only inside training folds.
- **Environments.** `uv.lock` pins the local environment; `slurm/requirements-ada.txt` pins
  the cluster one (torch 2.5.1, numpy 2.2, scikit-learn 1.6). The code supports both.
- **Tests.** `uv run pytest -q` checks the data invariants, every target, probes,
  meta-classifiers, learned probes and the CelebA pipeline on synthetic data.

## Where the results are

| Folder | Contents |
|---|---|
| `results/pilot_stage1/`, `results/pilot_stage2/` | pilot tables and ρ-sweep plots |
| `results/zoo/` | per-model metrics of the MNIST zoo (`runs.csv`) and plots |
| `results/detector/` | development experiments (probe types, tiers, cumulative) |
| `results/final/` | MNIST locked-test results, chosen hyperparameters, all predictions, bootstrap CIs |
| `results/learned/` | learned-probe runs: probes, training history, validation and test scores |
| `results/cifar/` | the CIFAR-10 counterparts of the above |
| `results/celeba/` | CelebA pilot, zoo, meta-classifier results, analyses, learned probes |
| `results/explain/`, `results/openworld/` | explanations and open-world results |

## Model checkpoints

The trained zoos (MNIST 4,800 models, CIFAR-10 2,880, CelebA 9,216) are not stored in the
repository (`artifacts/` is gitignored, about 30 GB). They can be retrained exactly with the
commands above; a public download link will be added here once they are uploaded.

## Further documentation

- [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) — developer handbook: every module and script,
  all job options, design decisions and the changelog.
- [`progress.md`](progress.md) — results with interpretation, decisions and the run history.
- [`log.md`](log.md) — the full output of every run.
- [`cloud/README.md`](cloud/README.md), [`cloud/CIFAR.md`](cloud/CIFAR.md) — Cloud Run setup.
- [`report/README.md`](report/README.md) — how the report is built.
- [`docs/learned_probes.html`](docs/learned_probes.html) — reading notes on MNTD, Universal
  Litmus Patterns and ProbeGen.
