# Folder 1 - A* Search (Route Finding)

Author: Manidip Debnath, Oakland University (manidipdeb@oakland.edu) - Assignment 3, Part 1

| Path | Content |
|---|---|
| `notebook/A-star_Debnath.ipynb` | The final executed notebook (graded line: `return best_first_search(problem, f=lambda n: g(n) + h(n))`) |
| `outputs/code/` | Every code cell as its own file (`cell_NN.py`, NN = cell index in the notebook) |
| `outputs/text/` | Every printed output and plain-text result (`cell_NN_stdout_k.txt`, `cell_NN_result_k.txt`) |
| `outputs/tables/` | Every table as CSV |
| `outputs/figures/` | Every figure as PNG (cells 19, 21, 31, 36, 38, 40) |
| `outputs/ALL_OUTPUTS.md` | Notebook text, code and outputs in notebook order, in one file |
| `outputs/supplementary/` | Values the notebook only plots, recomputed with the notebook's own code: weight sweep, expansion orders for r1-r4, A* trace for r1 |
| `report/report.pdf` | 16-page IEEE-style report (two columns, Roman-numeral sections) |
| `report/report.tex` | LaTeX source (compiles with plain pdflatex) |
| `report/report_IEEEtran.tex` | Same content for the official `IEEEtran.cls` (use on Overleaf; not compiled here) |
| `report/body.tex`, `body_full.tex` | Report text; `body_full.tex` adds the generated appendices |
| `report/tables/` | LaTeX tables generated from the CSV files |

## Rebuild the report
```
cd report
pdflatex report.tex
pdflatex report.tex     # second pass for references
```
Needs a standard TeX Live (packages: titlesec, listings, booktabs, enumitem, microtype, hyperref, mathptmx). Figures are read from `../outputs/figures`, code from `../outputs/code`, text from `../outputs/text`.

## Key results
A* optimal costs r1 418, r2 910, r3 805, r4 445; nodes expanded 5/14/13/8 (UCS 12/18/19/11); heuristic admissible and consistent (0 violations).
