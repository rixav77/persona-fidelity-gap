# Workshop paper sources

LaTeX sources for the workshop paper on the persona fidelity gap.

## Files

```
paper/
  main.tex                  -- top-level LaTeX, inputs sections/* and bibliography
  main.bib                  -- BibTeX, 42 entries, 29 cited
  icml2026.sty / .bst       -- ICML 2026 conference template (anonymous review)
  algorithm.sty
  algorithmic.sty
  fancyhdr.sty
  PLAN.md                   -- paper planning notes
  CONTEXT.md                -- master context shared across writing agents
  README.md                 -- this file
  make_paper_figures.py     -- regenerates the matplotlib figures
  make_overview.py          -- regenerates the overview pipeline diagram
  sections/
    abstract.tex
    intro.tex
    related.tex
    method.tex
    experiments.tex
    results.tex
    discussion.tex
    conclusion.tex
    impact.tex              -- mandatory ICML Impact Statement
    appendix.tex
  images/
    fig_overview.pdf / .png
    fig_fgi_grid.pdf / .png
    fig_coverage_homogeneity.pdf / .png
    fig_local_vs_global.pdf / .png
    fig_paired_distance_violin.pdf / .png
    fig_norm_ratio.pdf / .png
    fig_umap_combined.png
```

## Building the PDF

The system used for drafting did not have a local TeX installation, so the
PDF has not been built here. Two recommended ways:

1. Overleaf. Upload everything in `paper/` to a new project. The root file
   is `main.tex`. The bibliography is `main.bib`. Build with `pdfLaTeX +
   BibTeX + pdfLaTeX + pdfLaTeX`.

2. Local build, once a TeX distribution is installed:

   ```bash
   cd paper
   pdflatex -interaction=nonstopmode main.tex
   bibtex main
   pdflatex -interaction=nonstopmode main.tex
   pdflatex -interaction=nonstopmode main.tex
   ```

3. Tectonic, single-shot:

   ```bash
   cd paper
   tectonic main.tex
   ```

## Reviewer mode vs preprint vs camera-ready

`main.tex` currently uses `\usepackage{icml2026}` (anonymous review with line
numbers; expected for initial submission). To switch to a non-anonymous
preprint, change that line to `\usepackage[preprint]{icml2026}`. For
camera-ready, use `\usepackage[accepted]{icml2026}`.

## Style sweeps already run

- All section files are ASCII-only (verified).
- No em-dash characters in prose; double-hyphens appear only inside math or
  BibTeX page ranges (verified).
- Humanizer pass run to remove common AI writing tells.
- All `\citep`/`\citet` keys resolve against `main.bib`.
- All `\cref` targets resolve against in-source `\label`s.
- All figures in `images/` are referenced from the body text.
- All tables in the appendix are referenced.

## Result data sources

Numbers in tables come from
`/home/shivank_g/projects/human-persona-alignment/results/{split}/{model}/`
where each combination contributes a `fidelity_metrics.json` and a
`grounded_fidelity_metrics.json`. The cross-split tables in the appendix
mirror those JSON files row by row.
