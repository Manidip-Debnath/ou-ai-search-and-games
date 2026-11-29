# Brainstorm

How this repository got its shape. Written before building it.

## The raw material

Two executed notebooks (A\* route finding; minimax, alpha-beta and MCTS for tic-tac-toe), two long reports, and a pile of extracted outputs. On their own they are a file dump. The goal was to turn them into something a reader can understand in five minutes and verify in fifteen.

## Candidate ideas

| # | Idea | Strength | Weakness | Decision |
|---|---|---|---|---|
| 1 | Upload the two notebooks as they are | Fast | No evidence trail, no story | Rejected |
| 2 | Notebooks + one report | Simple | Outputs not reproducible or inspectable | Rejected |
| 3 | **Mini research project**: notebooks, extracted outputs, reports, slides, tested code, one README that ties them together | Everything traceable; easy to review | More work | **Chosen** |
| 4 | Interactive web demo of A\* and tic-tac-toe | Eye-catching | Outside the assignment's scope; extra code to defend | Parked as future work |
| 5 | Benchmark suite across many maps and board sizes | Stronger conclusions | Needs data and time the assignment does not ask for | Parked as future work |

## The story (why these three algorithms belong together)

The three methods form a ladder of *how much the algorithm is told*:

1. **A\*** is told a heuristic. Result: optimal routes for 22–58% fewer expansions than uniform-cost search.
2. **Alpha-beta** is told which branches cannot change the answer. Result: the same value as minimax for 4.2% of the work.
3. **MCTS** is told nothing and samples. Result: strong, not perfect, and sensitive to its scoring rule.

That gives the README a one-line hook ("how much work does extra knowledge save?") and the slide deck an arc.

## Design decisions

- **Two project folders, one top-level layer.** Each notebook keeps its own `notebook/`, `outputs/`, `report/` so every path in the reports keeps working. Shared material (banner, docs, deck, source, tests) sits at the top.
- **Extract, do not retype.** Every number in the README, reports and deck is taken from a saved notebook output. Values the notebook only plots (weight sweep, expansion orders, the r1 trace) were recomputed with the notebook's own code and labelled as supplementary.
- **Test the graded code.** `src/` is the notebook code assembled verbatim from the executed cells, so the tests exercise exactly what was graded.
- **Be honest about limits.** The MCTS losses against a perfect player are explained as a property of the provided scaffolding and measured, not hidden. Random-playout tables are marked as reproducible only approximately.
- **IEEE look without pretending.** The official `IEEEtran.cls` was unavailable, so the reports imitate the format and say so.

## Naming

| Candidate | Verdict |
|---|---|
| `ou-ai-search-and-games` | **Chosen**: short, says who and what |
| `ou-astar-minimax-mcts-lab` | Good, but long and algorithm-specific |
| `oakland-adversarial-search-lab` | Misses A\*, which is not adversarial |

## Risks considered

- **Logos:** OU marks are trademarks. They are used only to identify the school affiliation, with a disclaimer that this is student coursework.
- **Public visibility:** coursework solutions are visible to everyone in a public repository. Switch the repo to private if the course requires it.
- **Randomness:** MCTS results differ between runs. Tests use fixed seeds and loose thresholds.

## Parked ideas (future work)

- Move ordering for alpha-beta.
- A line-counting evaluation function for the depth-limited player.
- Tune the exploration constant C.
- Larger boards and real map data.
- A small web demo.
