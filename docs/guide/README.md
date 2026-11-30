# Source of the project guide

`project_guide.tex` and the five section files produce `docs/project_guide.pdf`.

Compile from this folder with pdfLaTeX (Overleaf: upload `docs/guide/` and `docs/figs/`, keeping the folder
structure) or with tectonic:

    tectonic -X compile project_guide.tex && mv project_guide.pdf ../project_guide.pdf

Figures are read from `../figs/`. Two of them are produced by `scripts/bench/make_slide_fig.py` and
`scripts/bench/make_guide_figs.py`.
