# Folder 2 - Minimax, Alpha-Beta and Monte Carlo Tree Search

Author: Manidip Debnath, Oakland University (manidipdeb@oakland.edu) - Assignment 3, Part 2

| Path | Content |
|---|---|
| `notebook/Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb` | The final executed notebook (graded: `min_value` loop body, `child = expand(leaf)`, `backprop(child, result)`) |
| `outputs/code/` | Every code cell as its own file (`cell_NN.py`) |
| `outputs/text/` | Every printed output and plain-text result |
| `outputs/tables/` | Every table as CSV (cells 25, 33, 36, 46, 52, 55) |
| `outputs/figures/` | Every figure as PNG (cells 28, 37, 49, 53) |
| `outputs/ALL_OUTPUTS.md` | Notebook text, code and outputs in notebook order, in one file |
| `report/report.pdf` | 17-page IEEE-style report |
| `report/report.tex` | LaTeX source (compiles with plain pdflatex) |
| `report/report_IEEEtran.tex` | Same content for the official `IEEEtran.cls` (use on Overleaf; not compiled here) |
| `report/body.tex`, `body_full.tex`, `tables/` | Report text and generated tables |

## Rebuild the report
```
cd report
pdflatex report.tex
pdflatex report.tex
```

## Key results
Minimax 549,945 result calls, alpha-beta 23,177, depth-limited alpha-beta 3,838; minimax never loses (188 games as X, 733 as O); depth-limited play loss-free from depth 5; MCTS vs random 46/1/3 of 50, vs perfect 0/6/14 of 20; MCTS variant (draw 0.5, most visited) vs perfect 0/16/0.

Note: tournament, depth, budget and variant tables use random playouts. They are reproducible only with the same Python version and random sequence; the report uses the numbers saved in the notebook.
