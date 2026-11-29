# Project map

## Tree

```
ou-ai-search-and-games/
├── README.md
├── assets/            banner.png, pipeline.{png,svg,dot}, logos/
├── docs/              BRAINSTORM.md, SCOPE.md, PROJECT_MAP.md
├── projects/
│   ├── 1_A-star/
│   │   ├── notebook/A-star_Debnath.ipynb
│   │   ├── outputs/{code,text,tables,figures,supplementary}, ALL_OUTPUTS.md
│   │   └── report/    report.tex, report.pdf, report_IEEEtran.tex, tables/
│   └── 2_Games_Minimax_MCTS/
│       ├── notebook/Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb
│       ├── outputs/{code,text,tables,figures}, ALL_OUTPUTS.md
│       └── report/    (same layout)
├── reports/           both report PDFs
├── slides/            OU_AI_Search_and_Games.pptx / .pdf
├── src/ou_search_games/   astar.py, games.py
├── tests/             test_astar.py, test_games.py
├── tools/build_deck.py
└── .github/workflows/tests.yml
```

## File naming in `outputs/`

Files are named `cell_<N>_<kind>_<k>.<ext>`, where `N` is the notebook cell number and `k` is the index of that kind of output in the cell. The code of each cell is in `code/cell_<N>.py`. `ALL_OUTPUTS.md` lists every cell with its code and outputs in order.

## Part 1: A* (notebook 1)

| Kind | Files |
|---|---|
| Figures | `cell_19, 21, 31, 36, 38, 40` (`_fig_0.png`) |
| Tables | `cell_33_table_0`, `cell_35_table_1`, `cell_35_table_3`, `cell_43_table_0`, `cell_46_table_0`, `cell_51_table_0` (`.csv`) |
| Supplementary (recomputed with the notebook code) | `astar_trace_r1.csv`, `expansion_orders_all.txt`, `weight_sweep_cost_ratio.csv`, `weight_sweep_expanded.csv` |

## Part 2: games (notebook 2)

| Kind | Files |
|---|---|
| Figures | `cell_28, 37, 49, 53` (`_fig_0.png`) |
| Tables | `cell_25` work counts, `cell_33` never-loses check, `cell_36` depth study, `cell_46` tournaments, `cell_52` simulation budget, `cell_55` MCTS variants |

## Graded code

| Points | Function | In the notebook | In `src/` |
|---|---|---|---|
| 10 | `astar_search` | Part 1 | `astar.py` |
| 20 | `min_value` | Part 2 | `games.py` |
| 10 | MCTS `expand` call | Part 2 | `games.py` |
| 10 | MCTS `backprop` call | Part 2 | `games.py` |

## Flow

```mermaid
flowchart LR
    NB[Executed notebooks] --> EX[outputs/]
    EX --> RP[report/ and reports/]
    EX --> DK[slides/]
    NB --> SRC[src/] --> TS[tests/] --> CI[GitHub Actions]
```
