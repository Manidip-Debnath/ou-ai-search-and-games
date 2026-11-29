# Scope

## Objective

Implement and study classical and sampled search for route finding and for two-player games, and document the work so every claim can be checked.

## Deliverables

| Deliverable | Status | Location |
|---|---|---|
| `astar_search` (graded, 10 pts) | done | `projects/1_A-star/notebook`, `src/ou_search_games/astar.py` |
| `min_value` loop body (graded, 20 pts) | done | `projects/2_Games_Minimax_MCTS/notebook`, `src/ou_search_games/games.py` |
| MCTS `expand` call (graded, 10 pts) | done | same |
| MCTS `backprop` call (graded, 10 pts) | done | same |
| Executed notebooks | done | `projects/*/notebook/` |
| All outputs extracted | done | `projects/*/outputs/` |
| IEEE-style reports (16 and 17 pages) | done | `reports/`, `projects/*/report/` |
| Slide deck | done | `slides/` |
| Tested code and CI workflow | done | `src/`, `tests/`, `.github/workflows/` |
| README, project map, scope, brainstorm | done | root and `docs/` |

## In scope

- Route finding on the provided 20-city map: `r1`–`r4`, A\* vs uniform-cost vs greedy vs weighted A\*, a weight sweep, expansion order, an admissibility and consistency check, an experiment with inflated heuristics.
- Tic-tac-toe: minimax, alpha-beta, depth-limited alpha-beta with caching, MCTS; work counts, move values, exhaustive never-loses check, depth study, tournaments, simulation-budget study, MCTS variant study.
- Reports, slides, tests and documentation for all of the above.

## Out of scope

- Larger maps, real road data, learned or pattern-database heuristics.
- Games larger than 3×3, other games.
- Tuning MCTS (the exploration constant stays at the provided 1.4).
- Changing the provided scaffolding or the graded functions.
- Any claim not backed by a saved output or a test.

## Assumptions

- The course templates are correct and unchanged except for the graded blanks.
- The notebooks' saved outputs are the source of truth for the numbers in the reports.
- The university is Oakland University (OU).

## Constraints

- The official `IEEEtran.cls` was not available when the reports were built, so they use an IEEE-style layout on the standard `article` class.
- Random-playout results (tournaments, depth, budget, variants) depend on Python version and random sequence.

## Success criteria

1. Every graded line is present and correct (checked by notebook self-tests and pytest).
2. Every output of every code cell is available as a file (21 + 24 outputs matched).
3. Each report is at least 15 pages and reproduces every table and figure of its notebook.
4. A reader can go from the README to any number in the reports in two clicks.
5. `pytest` passes from a clean checkout.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| Re-running changes random results | Reports quote saved outputs; README documents the effect |
| Logo misuse | Used only for affiliation, with a student-coursework disclaimer |
| Public repo exposes coursework | Documented in the brainstorm; switch to private if required |
| Reports drift from notebooks | Tables generated from the extracted CSV files |
