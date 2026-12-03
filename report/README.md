# Report (Overleaf project)

Skeleton of the final report: structure, writing prompts and figures only. No text is written yet.

## Import into Overleaf
Zip this folder (or use `../report.zip`), then in Overleaf: New Project → Upload Project → choose the zip.
Main document: `main.tex`. Compiler: pdfLaTeX (default) or XeLaTeX.

## Layout
- `main.tex` — preamble, title page, contents, list of figures/tables, `\input` of every section.
- `sections/` — conference-paper outline, one file per section (`00_abstract`, `01_introduction`, `02_method`, `03_results`, `04_explaining`, `05_open_world`, `06_conclusion`); 8-page single-column limit, references excluded; each file starts with its page budget. Earlier drafts are in `sections/unused/` (not compiled).
- `figures/paper/` — single-example images and the one-model reliance plot, made by `figures/paper/make_paper_figures.py` from saved results (run from the project root; CIFAR example with `SP_DATASET=cifar ... cifar`).
  Split this way so two people can edit different sections at the same time.
- `figures/` — every image the report needs, grouped by section:
  `data/`, `zoo/`, `probes/` (+ `probes/gallery/`: 3 examples of every probe type), `results_mnist/`,
  `learned/`, `cifar/`, `celeba/`, `explain/`, `openworld/`.
- `diagrams/` — native TikZ diagrams, one file each (pipeline, test sets, protocols, learned-probe
  pipeline / generator / reader / seeds, CelebA planting, Grad-CAM) + the two mapping tables;
  shared styles and cue colours in `diagrams/styles.tex`.
- `references.bib` — the proposal's references + the papers cited in the outline of §1.2 and §2 (natbib, `plainnat`);
  check each entry against the paper; `wsca2026` still needs its authors.

## Source layout
Every source file stays within 80 columns, so nothing needs horizontal scrolling. Written prose has one
sentence per line (an edit then touches only that sentence, which keeps merges between the two of us
clean). A single line break is a space to LaTeX; only a blank line starts a new paragraph.

## Writing helpers (defined in `main.tex`)
- `\begin{outline} \item … \end{outline}` — grey "To write" box with the points a subsection should cover.
  Delete it once written, or set `\showoutlinefalse` to hide all of them.
- `\fig{path}{width}{label}` — figure with a red "[caption to be written]" placeholder.
- `\diagram{file}{label}` — a figure holding `diagrams/<file>.tex` (shrunk to the text width if wider).
- `\diagramcap[H]{file}{label}{Title}{caption text}` — the same with a written caption (the bold
  title is also the list-of-figures entry). Optional placement `[H]` pins a figure where it is written
  (default `htbp`, which lets LaTeX float it); `\diagram[H]{...}` works too.
- Tables are skeletons (column headers only).

Figures not yet placed in the text are in `figures/` too (for example every attribution tier, every
inversion example, the CelebA learned-probe sheets); appendix D lists where they are.
