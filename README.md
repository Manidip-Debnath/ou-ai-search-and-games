<p align="center">
  <img src="assets/banner.png" alt="Search & Games AI - an Oakland University (OU) AI project" width="100%">
</p>

<h1 align="center">Search &amp; Games AI</h1>
<p align="center"><b>A* · Minimax · Alpha-Beta · Monte Carlo Tree Search</b><br>
An Oakland University (OU) AI project by Manidip Debnath</p>

<p align="center">
  <a href="https://github.com/Manidip-Debnath/ou-ai-search-and-games/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/Manidip-Debnath/ou-ai-search-and-games/actions/workflows/tests.yml/badge.svg"></a>
  <img alt="python" src="https://img.shields.io/badge/python-3.10%2B-blue">
  <img alt="notebooks" src="https://img.shields.io/badge/notebooks-2-orange">
  <img alt="reports" src="https://img.shields.io/badge/IEEE--style%20reports-2-b59a57">
  <img alt="tests" src="https://img.shields.io/badge/pytest-15%20tests-brightgreen">
</p>

> **Student coursework.** This is a class project (Assignment 3). It is not an official Oakland University publication. The OU wordmark, monogram and grizzly logo are Oakland University marks, shown only to identify the school affiliation.

---

## What this project is

One question runs through the whole repository: **how much work does extra knowledge about a problem save?**

| Method | What it knows | Where |
|---|---|---|
| **A\*** | a distance heuristic (straight-line distance) | `projects/1_A-star` |
| **Minimax → Alpha-Beta** | the full game tree, plus which branches cannot matter | `projects/2_Games_Minimax_MCTS` |
| **MCTS** | nothing, only random playouts | `projects/2_Games_Minimax_MCTS` |

Everything is reproducible: both notebooks were executed, **every output was extracted** (code, text, tables, figures), two IEEE-style reports explain it all, a slide deck summarises it, and the code is covered by 15 automated tests.

## Results at a glance

**A\* route finding (20 cities, four problems)**

| Problem | A\* cost | A\* expanded | UCS expanded |
|---|---|---|---|
| r1 A→B | 418 | 5 | 12 |
| r2 N→L | 910 | 14 | 18 |
| r3 E→T | 805 | 13 | 19 |
| r4 O→M | 445 | 8 | 11 |

The straight-line heuristic is **admissible and consistent** on this map (0 violations of either, for every possible goal).

**Tic-tac-toe game play**

| Measure | Result |
|---|---|
| Minimax work | 549,945 `result` calls |
| Alpha-beta work | 23,177 calls (4.2% of minimax), same value |
| Depth-limited alpha-beta | 3,838 calls (0.7%); no losses vs random from depth 5 |
| Perfect player never loses | exhaustive: 188 games as X, 733 as O, worst result 0 |
| MCTS vs random | 46 wins / 1 draw / 3 losses (50 games) |
| MCTS vs perfect player | 0 / 6 / 14 (20 games) |
| MCTS variant (draw = 0.5, most visited child) vs perfect | 0 / 16 / 0 (16 games) |

The MCTS losses come from two choices in the provided scaffolding (a draw is scored like a loss, and the move played is the highest-UCB child), not from the graded lines. Details: [report 2](reports/Games_MCTS_IEEE_report.pdf).

## Pipeline

<p align="center"><img src="assets/pipeline.png" alt="Pipeline diagram" width="55%"></p>

```mermaid
flowchart TD
    T[Course templates<br/>provided notebooks] --> A1[Part 1: graded astar_search]
    T --> G1[Part 2: graded min_value, expand, backprop]
    A1 --> A2[r1..r4, weight sweep, heuristic proof]
    G1 --> G2[Minimax, alpha-beta, depth-limited, MCTS, tournaments]
    A2 --> X[Execute notebooks]
    G2 --> X
    X --> E[Extract every output<br/>code, text, tables, figures]
    E --> V[Verify: self-tests, pytest, CI]
    V --> R[IEEE-style reports PDF]
    V --> S[Slide deck PPTX]
    R --> H[GitHub repository]
    S --> H
    E -. raw outputs .-> H
```

## Project map

```
ou-ai-search-and-games/
├── README.md                      you are here
├── assets/                        banner, OU logos, pipeline diagram
├── docs/
│   ├── BRAINSTORM.md              ideas considered and decisions
│   ├── SCOPE.md                   objectives, in/out of scope, success criteria
│   └── PROJECT_MAP.md             where every output lives
├── projects/
│   ├── 1_A-star/                  Part 1
│   │   ├── notebook/              executed notebook
│   │   ├── outputs/               code/ text/ tables/ figures/ supplementary/ ALL_OUTPUTS.md
│   │   └── report/                IEEE-style report (PDF + LaTeX)
│   └── 2_Games_Minimax_MCTS/      Part 2 (same layout)
├── reports/                       both report PDFs in one place
├── slides/                        deck (PPTX + PDF)
├── src/ou_search_games/           tested Python modules (astar.py, games.py)
├── tests/                         15 pytest tests
├── tools/build_deck.py            rebuilds the slide deck
└── .github/workflows/tests.yml    CI: runs the tests on every push
```

Full detail: [docs/PROJECT_MAP.md](docs/PROJECT_MAP.md) · Scope: [docs/SCOPE.md](docs/SCOPE.md) · Brainstorm: [docs/BRAINSTORM.md](docs/BRAINSTORM.md)

## The graded code

```python
# Part 1 - astar_search (10 pts)
return best_first_search(problem, f=lambda n: g(n) + h(n))

# Part 2 - min_value loop body (20 pts)
v2, _ = max_value(game.result(state, a))
if v2 < v:
    v, move = v2, a

# Part 2 - MCTS (10 + 10 pts)
child = expand(leaf)
...
backprop(child, result)
```

## Read the results

| What | File |
|---|---|
| Report 1: A\* (16 pages) | [reports/A-star_IEEE_report.pdf](reports/A-star_IEEE_report.pdf) |
| Report 2: Minimax, alpha-beta, MCTS (17 pages) | [reports/Games_MCTS_IEEE_report.pdf](reports/Games_MCTS_IEEE_report.pdf) |
| Slide deck | [slides/OU_AI_Search_and_Games.pptx](slides/OU_AI_Search_and_Games.pptx) · [PDF](slides/OU_AI_Search_and_Games.pdf) |
| Notebook 1 | [projects/1_A-star/notebook](projects/1_A-star/notebook/A-star_Debnath.ipynb) |
| Notebook 2 | [projects/2_Games_Minimax_MCTS/notebook](projects/2_Games_Minimax_MCTS/notebook/Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb) |
| Every output of notebook 1 in one file | [ALL_OUTPUTS.md](projects/1_A-star/outputs/ALL_OUTPUTS.md) |
| Every output of notebook 2 in one file | [ALL_OUTPUTS.md](projects/2_Games_Minimax_MCTS/outputs/ALL_OUTPUTS.md) |

The reports use an IEEE conference look (two columns, Roman-numeral sections, IEEE-style references) built on the standard LaTeX `article` class, because the official `IEEEtran.cls` was not available when they were built. Each report folder also has `report_IEEEtran.tex` for the official class (not compiled by the author).

## Quick start

```bash
git clone https://github.com/Manidip-Debnath/ou-ai-search-and-games.git
cd ou-ai-search-and-games
pip install -r requirements.txt
pytest                         # 15 tests, a few seconds
```

Run the notebooks (Colab or Jupyter):

```bash
pip install -r requirements-notebooks.txt
jupyter lab projects/
```

Rebuild a report or the deck:

```bash
cd projects/1_A-star/report && pdflatex report.tex && pdflatex report.tex
python tools/build_deck.py     # needs python-pptx and Pillow
```

## Verification

- **Notebook self-tests:** both notebooks end with assertions that print "All checks passed."
- **pytest (15 tests):** A\* equals the Dijkstra optimum on r1..r4; the heuristic is admissible and consistent; weighted A\* respects its bound; minimax equals alpha-beta on random positions; the perfect player never loses (exhaustive, as X and as O); MCTS returns legal moves and beats a random player.
- **Output completeness:** every output of every code cell (21 in notebook 1, 24 in notebook 2) is matched to a file under `outputs/`.

## Reproducibility notes

- The A\* notebook has no randomness, so its tables and figures reproduce exactly.
- Minimax, alpha-beta and the exhaustive checks are deterministic.
- The tournament, depth, budget and variant tables use random playouts. They match the saved outputs only with the same Python version and random sequence; small differences on a re-run are normal. The reports quote the saved outputs.
- `src/` holds the notebook code assembled verbatim from the executed cells, so the tests exercise exactly what was graded.

## Acknowledgements

The notebook templates and scaffolding (`Problem`, `Node`, `PriorityQueue`, `best_first_search`, `Map`, `Game`, `TicTacToe`, and the MCTS skeleton) were provided by the course. The analysis, reports, slides and repository documentation were prepared with assistance from Claude (Anthropic). Edit this note as your course's policy requires.

## Author

**Manidip Debnath** · Oakland University · manidipdeb@oakland.edu
