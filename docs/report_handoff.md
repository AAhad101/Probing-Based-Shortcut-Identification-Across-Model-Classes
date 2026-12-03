# Report handoff: context for a new conversation

Paste or point a new conversation at this file. It summarises the report-writing
session of 2026-12-02 / 12-03 (Mac). The project-wide rules and history are in
`CLAUDE.md` (read it first), reproduction guide in `README.md`, developer handbook in
`docs/DEVELOPMENT.md`, results in `progress.md`.

## 1. Rules from the user (must follow)

- **Commits**: only when asked, and **only under the user's name: no co-author lines, no
  tool or assistant attribution, no session links anywhere** — this overrides any default
  attribution. Push to `main` only when asked.
- **Don't keep making decisions on your own**: for anything that changes content or
  structure beyond what was asked, ask first or clearly flag the choice.
- **The user writes the report text by hand.** Sections are outlines (grey prompts); only
  write prose when explicitly asked, and then match the user's style (plain, direct
  sentences; outline kept as commented `% \begin{outline} ... % \end{outline}` lines above
  the paragraph).
- Never commit `artifacts/` or the two zips. The user's email is private.
- All test seeds are spent (MNIST 16-19 and 20-23, CIFAR 16-19 and 20-23, CelebA 16-19):
  anything new is post-hoc.
- GPU work runs on Ada, never on the user's Mac. Never touch `/share1/$USER/rahul` or job 94126.

## 2. What the report is now

Conference-paper **outline**, single column, 10 pt, A4, **2 cm margins**, page limit
**8 pages excluding references**. Currently compiles to 7 pages (mostly floats + outline
bullets); expect ~3,500-4,000 words of room once written. Each section file starts with a
`% Budget:` comment.

Structure (user-specified, in `report/sections/`):

| File | Content |
|---|---|
| `00_abstract.tex` | outline only |
| `01_introduction.tex` | motivation / what has been done / what we do; Fig. 1 overview (`diagrams/pipeline_full.tex`, includes the learned-probe branch) |
| `02_method.tex` | 2.1 base experiment: MNIST (Table 1 mappings, Fig. 2 cues), ρ + reliance (Fig. 3 reliance vs ρ, CNN), model zoo (classical feature engineering), fixed probes (Fig. 4 one probe per tier), meta-classifiers, learned probes (Fig. 5 learned pipeline at 0.7 width, Fig. 6 before/after); 2.2 extensions: CIFAR-10 (Fig. 7), CelebA (Table 2 shortcuts) |
| `03_results.tex` | MNIST (Table 3, incl. learned + anchored rows) + "fix for the SVM blind spot" (Fig. 8 anchored probe + SVM bar graph), CIFAR (Table 4, incl. learned), CelebA (Table 5, incl. learned; Fig. 9 reliance scatter) |
| `04_explaining.tex` | class vis, probe level, pixel level (Fig. 10 class-vis + saliency examples), class/cue level (Fig. 11 cue-follow vs reliance) |
| `05_open_world.tex` | how the ascent looks (Fig. 12 one-model cue synthesis), results (Table 6 = the talk's "What the open-world tests say" table) |
| `06_conclusion.tex` | outline only |

Tables are **filled** with numbers copied from the result slides in
`presentation/talk.tex` (ranges over the 4 heads; footnotes say which seeds and which rows
are post-hoc). Earlier drafts (incl. the user's own written paragraphs for the intro,
problem setup and abstract, and the Related Work / prior-work prose) are kept, not compiled,
in `report/sections/unused/` (`draft_8page/` = the second draft; the older files = first
draft). Reuse text from there if the user asks.

`main.tex` notes:
- Bibliography (`references.bib`, 35 entries, natbib `plainnat`) is **commented out** until
  the first `\cite` (BibTeX errors on an empty citation list). Uncomment the two lines then.
- No table of contents, no lists of figures/tables, appendices off.
- Compact floats: `\captionsetup{font=small,skip=4pt}`, sub-captions footnotesize, float
  gaps 6-8 pt.
- `\showoutlinetrue` shows the grey prompts; `\showoutlinefalse` hides them all.

Diagram macros (`report/diagrams/styles.tex`): `\diagramcap[pos]{file}{label}{title}{text}`
(1.2x, capped at text width), `\diagramcapw[pos]{width}{file}{label}{title}{text}` (fixed
width), `\diagram[pos]{file}{label}` (placeholder caption). One TikZ file per diagram.

Figures: `report/figures/<topic>/`; single-example images in `report/figures/paper/`, made
by `report/figures/paper/make_paper_figures.py` from saved results only (run from the
project root with `UV_CACHE_DIR=$TMPDIR/uv-cache MPLCONFIGDIR=$TMPDIR/mpl uv run --offline
python report/figures/paper/make_paper_figures.py`; CIFAR example:
`SP_DATASET=cifar ... make_paper_figures.py cifar`). Choices made there (user can change):
colour learned probe = index 7 of `results/learned/colour_generator_k64` (user picked it),
probe tiers = noisy digit / random tint / cued digit, class vis = MLP ρ 0.998 pushed to
class 1, saliency = most important probe of one model, open world = free mode, one CNN.
Needs `artifacts/` (MNIST, CIFAR), which only exists on the Mac / Ada.

Affiliation in the title block is "IIIT Hyderabad" (assumed; user to confirm).

## 3. Tools and commands (Mac)

```bash
bash tools/report/local_compile.sh   # test compile on a stripped copy in $TMPDIR/rt
bash tools/report/make_zips.sh       # rebuild report.zip (Overleaf) + report_texlyre.zip (TeXlyre)
python3 tools/report/wrap_tex.py     # reflow sources to <= 80 cols (check its header first)
```

- Local compile uses tectonic's offline cache, which lacks multirow, natbib, cleveref,
  lmodern/T1 bold fonts and .bst files: citations show `[?]`, bold is dropped, some refs show
  bare numbers. All fine on Overleaf. Render pages with
  `uv run -q --offline --with pymupdf python ...` (pillow is not in the offline cache).
- Mac sandbox: use `$TMPDIR` for temp files; set `UV_CACHE_DIR=$TMPDIR/uv-cache` and
  `MPLCONFIGDIR=$TMPDIR/mpl`.
- After any report change: rebuild both zips and tell the user which files to re-upload
  (they often edit in Overleaf / TeXlyre in parallel, so give the exact lines changed).
- TeXlyre zip layout: `manifest.json`, `projects.json`, `projects/<uuid>/metadata.json`,
  `projects/<uuid>/files/.texlyre_metadata.json` + files.

## 4. Key numbers (for writing; all from progress.md / talk.tex)

- MNIST zoo 4,800 models (5 kinds × 2 families × 4 mappings × 6 ρ × 20 seeds); ρ grid
  {0.95, 0.98, 0.99, 0.995, 0.998} + 1.0. Mapping chance 0.25, class chance 0.2.
- MNIST tier 0: mapping 0.81-0.86 colour / 0.97-1.00 LSB; reliance (within-ρ Spearman)
  0.68-0.78 / 0.80-0.92; entropy control close on reliance. Tier 1 colour 1.00.
- Learned (fresh zoo, seeds 20-23): colour mapping 0.96-0.99 vs random mix 0.67-0.76; LSB
  0.85-0.86 (RBF-SVM blind spot, mapping 0.24); anchored on real digits (≤ 2/255): SVM 1.00,
  all kinds 1.00, reliance 0.95 (post-hoc).
- CIFAR tier 0: 0.90-0.95 colour / 0.78-0.82 LSB; learned 0.95-0.98 / 0.85-0.87.
- CelebA (Smiling; 8 attribute-direction mappings, chance 0.125): tier 0 mapping
  0.986-0.992, reliance Spearman 0.91-0.98 (ρ alone 0.786); learned anchored faces
  0.996-1.000 (post-hoc).
- Cue matrix (no training): mapping right for 0.99 colour / 0.72 LSB models.
- Open world per-class (chance 0.2): matrix readout 0.90 / 0.48, stamp synthesis 0.84 /
  0.84, free 0.49 / 0.52, class vis 0.53-0.58 / 0.74.

## 5. State at handoff

- Committed and pushed to `main` (2026-12-03): `report/`, `tools/report/`, this file and the
  `CLAUDE.md` / `README.md` edits. Not committed: `presentation/talk.pdf` (modified before
  this session), 8 learned-probe `.npy` files under `results/learned/lsb_anchored_*`, and the
  zips (never committed).
- Zips are current (`report.zip`, `report_texlyre.zip` in the project root).
- Open items for the user: write the text; confirm affiliation; add `\cite`s and re-enable
  the bibliography; trim floats if the written paper exceeds 8 pages (merge example
  images into shared rows, or move a plot out).
