# All outputs - Games_and_Monte_Carlo_Tree_Search_Debnath.ipynb

Every code cell with its printed output, tables and figures, in notebook order.


# Assignment 3 - Part 2: Minimax and Monte Carlo Tree Search (Total 40 points)

| | |
|---|---|
| **Author** | **Manidip Debnath** |
| **University** | Oakland University |
| **Email** | manidipdeb@oakland.edu |
| **Assignment** | Assignment 3: A\*, Minimax Game Play and Monte Carlo Tree Search |
| **Notebook** | Part 2 of 2 - Minimax, alpha-beta and MCTS (tic-tac-toe) |
| **Date** | October 5, 2026 (due Monday, October 12, 2026, 11:00 PM) |

---

## Results at a glance

| Measure | Result |
|---|---|
| Value of the empty board | 0 (draw), identical for minimax and alpha-beta |
| Minimax work | 549,945 `result` calls |
| Alpha-beta work | 23,177 `result` calls (same value, far fewer states) |
| Depth-limited alpha-beta | 3,838 `result` calls; no losses from depth 5 upward |
| Minimax never loses | checked exhaustively: 188 games as X, 733 as O |
| MCTS (as provided) vs random | 46 wins / 1 draw / 3 losses out of 50 |
| MCTS (as provided) vs perfect player | 0 wins / 6 draws / 10 losses |
| MCTS variant (draw = 0.5, most visited) vs perfect | 0 wins / 16 draws / 0 losses |

The MCTS losses against a perfect player come from the provided scaffolding (a draw is scored like a loss, and the final move is the highest-UCB child); Part 9.4 shows this and tests the variant. Work counts can differ slightly between Python versions because of set ordering.

---

## Roadmap

| Part | Content | Type |
|---|---|---|
| 1 | Imports | scaffolding |
| 2 | `Game`, `Board`, `TicTacToe` | scaffolding |
| 3 | **`minimax_search`** and `alphabeta_search` | **graded (20 pts)** |
| 4 | Players and first games | scaffolding |
| 5 | Heuristic cutoff search | scaffolding |
| 6 | Advanced: work counts, action values, correctness proofs for minimax | extra |
| 7 | Advanced: how depth cutoff affects playing strength | extra |
| 8 | **`monte_carlo_tree_search`** | **graded (20 pts)** |
| 9 | Advanced: tournaments, what MCTS "sees", effect of simulation budget | extra |
| 10 | Self-tests | pass/fail check |
| 11 | Summary, checklist, concepts to explain | |

**How to run:** `Runtime -> Run all` (Colab) or `Kernel -> Restart & Run All` (Jupyter), top to bottom.
Only `numpy`, `pandas` and `matplotlib` are needed. **Expected total run time: a few minutes**, mostly the full minimax search and the MCTS tournaments.


## Part 1 - Imports


### Code cell 2
```python
from collections import namedtuple, Counter, defaultdict
import random
import math
import time
import functools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
%matplotlib inline

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
```


## Part 2 - Define Game

We start with defining the abstract class `Game`, for turn-taking *n*-player games.

We rely on, but do not define yet, the concept of a `state` of the game; we'll see later how individual games define states. For now, all we require is that a state has a `state.to_move` attribute, which gives the name of the player whose turn it is. ("Name" will be something like `'X'` or `'O'` for tic-tac-toe.)

We also define `play_game`, which takes a game and a dictionary of `{player_name: strategy_function}` pairs, and plays out the game, on each turn checking `state.to_move` to see whose turn it is, and then getting the strategy function for that player and applying it to the game and the state to get a move.


### Code cell 4
```python
class Game:
    """A game is similar to a problem, but it has a terminal test instead of a goal test, and a utility for each terminal state.
    To create a game, subclass this class and implement `actions`, `result`, `is_terminal`, and `utility`.
    You will also need to set the .initial attribute to the initial state; this can be done in the constructor.
    """
    def actions(self, state):
        """Return a collection of the allowable moves from this state."""
        raise NotImplementedError

    def result(self, state, move):
        """Return the state that results from making a move from a state."""
        raise NotImplementedError

    def is_terminal(self, state):
        """Return True if this is a final state for the game."""
        return not self.actions(state)

    def utility(self, state, player):
        """Return the value of this final state to player."""
        raise NotImplementedError

    def to_move(self, state):
        """Return the player whose move it is in this state."""
        return state.to_move

def play_game(game, strategies: dict, verbose=False):
    """Play a turn-taking game.
    `strategies` is a {player_name: function} dict, where function(state, game) is used to get the player's move.
    """
    state = game.initial
    while not game.is_terminal(state):
        player = state.to_move
        move = strategies[player](game, state)
        state = game.result(state, move)
        if verbose:
            print('Player', player, 'move:', move)
            print(state)
    return state
```


### A simple game: tic-tac-toe

Moves are `(x, y)` pairs denoting squares, where `(0, 0)` is the top left, and `(2, 2)` is the bottom right (on a board of size `height=width=3`).

States are represented as a `Board`, a subclass of `defaultdict` holding `{(x, y): contents}` pairs, for example `{(0, 0): 'X', (1, 1): 'O'}` after two moves. A board also has the attributes:
- `.to_move` - the player whose move it is;
- `.width` and `.height` - the size of the board;
- possibly other attributes, as specified by keywords (here `.utility`, the cached result of the game: `+1` if X has won, `-1` if O has won, `0` otherwise).

The `__missing__` method returns `empty` for unassigned squares inside the board and `off` outside it. `__hash__` makes boards usable as dictionary keys, which several of our experiments rely on (caching).


### Code cell 6
```python
class Board(defaultdict):
    """A board has the player to move, a cached utility value, and a dict of {(x, y): player} entries, where player is 'X' or 'O'."""

    empty = '.'
    off = '#'

    def __init__(self, width=3, height=3, to_move=None, **kwds):
        self.__dict__.update(width=width, height=height, to_move=to_move, **kwds)

    def new(self, changes: dict, **kwds) -> 'Board':
        "Given a dict of {(x, y): contents} changes, return a new Board with the changes."
        board = Board(width=self.width, height=self.height, **kwds)
        board.update(self)
        board.update(changes)
        return board

    def __missing__(self, loc):
        x, y = loc
        if 0 <= x < self.width and 0 <= y < self.height:
            return self.empty
        else:
            return self.off

    def __hash__(self):
        return hash(tuple(sorted(self.items()))) + hash(self.to_move)

    def __repr__(self):
        def row(y):
            return ' '.join(self[x, y] for x in range(self.width))
        return '\n'.join(map(row, range(self.height))) +  '\n'
```


### Code cell 7
```python
class TicTacToe(Game):
    """Play TicTacToe on an `height` by `width` board, needing `k` in a row to win.
    'X' plays first against 'O'."""

    def __init__(self, height=3, width=3, k=3):
        self.k = k # k in a row
        self.squares = {(x, y) for x in range(width) for y in range(height)}
        self.initial = Board(height=height, width=width, to_move='X', utility=0)

    def actions(self, board):
        """Legal moves are any square not yet taken."""
        return self.squares - set(board)

    def result(self, board, square):
        """Place a marker for current player on square."""
        player = board.to_move
        board = board.new({square: player}, to_move=('O' if player == 'X' else 'X'))
        win = k_in_row(board, player, square, self.k)
        board.utility = (0 if not win else +1 if player == 'X' else -1)
        return board

    def utility(self, board, player):
        """Return the value to player; 1 for win, -1 for loss, 0 otherwise."""
        return board.utility if player == 'X' else -board.utility

    def is_terminal(self, board):
        """A board is a terminal state if it is won or there are no empty squares."""
        return board.utility != 0 or len(self.squares) == len(board)

    def display(self, board):
        print(board)

def k_in_row(board, player, square, k):
    """True if player has k pieces in a line through square."""
    def in_row(x, y, dx, dy):
        return 0 if board[x, y] != player else 1 + in_row(x + dx, y + dy, dx, dy)
    return any(in_row(*square, dx, dy) + in_row(*square, -dx, -dy) - 1 >= k
               for (dx, dy) in ((0, 1), (1, 0), (1, 1), (1, -1)))
```


### Quick sanity check of the game rules

X plays down column 0 and wins on its third move. We check `result`, `is_terminal`, `utility` (zero-sum: X's win is O's loss) and `actions`.


### Code cell 9
```python
game = TicTacToe()
s = game.initial
for m in [(0, 0), (1, 1), (0, 1), (2, 2), (0, 2)]:
    s = game.result(s, m)
print(s)
print("terminal?              :", game.is_terminal(s))
print("utility for X / for O  :", game.utility(s, 'X'), "/", game.utility(s, 'O'))
print("empty squares remaining:", sorted(game.actions(s)))
assert game.is_terminal(s) and game.utility(s, 'X') == 1 and game.utility(s, 'O') == -1
```

**Output (stdout):**
```
X . .
X O .
X . O

terminal?              : True
utility for X / for O  : 1 / -1
empty squares remaining: [(1, 0), (1, 2), (2, 0), (2, 1)]

```


## Part 3 - Minimax-based game search

The search functions take two inputs: `game` (the game we are playing) and `state` (the current state). They return a `(value, move)` pair, where `value` is the utility that the algorithm computes **for the player whose turn it is to move**, and `move` is the move itself.

* `minimax_search` exhaustively searches the whole game tree and finds an optimal move, assuming both players play optimally.
* `alphabeta_search` does the same computation but prunes branches that cannot influence the result.

### The idea of minimax

* On **our** turn we pick the child with the **largest** value (`max_value`).
* On the **opponent's** turn they pick the child with the **smallest** value for us (`min_value`), because tic-tac-toe is zero-sum: what is good for them is bad for us.
* Utilities are always measured from the point of view of the player who started the search (`player = state.to_move`), so leaves return `game.utility(state, player)`.

`min_value` is therefore the exact mirror image of `max_value`: start from `+infinity`, call `max_value` on each child, and keep the **smaller** value.


<div style="background:#e6f4ea;border-left:6px solid #1e8e3e;padding:10px 14px;">
<b>ASSIGNMENT BLANK (20 points) - the loop body of <code>min_value</code></b><br>
Solution (3 lines): <code>v2, _ = max_value(game.result(state, a))</code>, then <code>if v2 &lt; v:</code>, then <code>v, move = v2, a</code>.
</div>


### Code cell 12
```python
infinity = math.inf

def minimax_search(game, state):
    """Search game tree to determine best move; return (value, move) pair."""

    player = state.to_move

    def max_value(state):
        if game.is_terminal(state):
            return game.utility(state, player), None
        v, move = -infinity, None
        for a in game.actions(state):
            v2, _ = min_value(game.result(state, a))
            if v2 > v:
                v, move = v2, a
        return v, move

    def min_value(state):
        if game.is_terminal(state):
            return game.utility(state, player), None
        v, move = +infinity, None
        for a in game.actions(state):
            ####################Write your code here ################################# (20 points)
            # Hint: only three lines are sufficiently; take a close look at the max_value function above; It is very similar
            # Hint: You can also refer to alphabeta_search below, which is a more complex version of minimax_search
            v2, _ = max_value(game.result(state, a))
            if v2 < v:
                v, move = v2, a
            ###########################End code#############################################
        return v, move

    return max_value(state)

def alphabeta_search(game, state):
    """Search game to determine best action; use alpha-beta pruning.
    As in the AI textbook 4th edition [Figure 5.7], this version searches all the way to the leaves."""

    player = state.to_move

    def max_value(state, alpha, beta):
        if game.is_terminal(state):
            return game.utility(state, player), None
        v, move = -infinity, None
        for a in game.actions(state):
            v2, _ = min_value(game.result(state, a), alpha, beta)
            if v2 > v:
                v, move = v2, a
                alpha = max(alpha, v)
            if v >= beta:
                return v, move
        return v, move

    def min_value(state, alpha, beta):
        if game.is_terminal(state):
            return game.utility(state, player), None
        v, move = +infinity, None
        for a in game.actions(state):
            v2, _ = max_value(game.result(state, a), alpha, beta)
            if v2 < v:
                v, move = v2, a
                beta = min(beta, v)
            if v <= alpha:
                return v, move
        return v, move

    return max_value(state, -infinity, +infinity)
```


**Why these three lines are correct.** `max_value` and `min_value` are mutually recursive and alternate levels of the tree. In `min_value` the opponent moves, so each child is evaluated by `max_value` (our reply), and the opponent keeps the child with the **lowest** value for us (`if v2 < v`). The initial `v = +infinity` guarantees the first child always replaces it. If the `<` were `>` the opponent would be helping us, which is the classic bug.


## Part 4 - Players and first games

A player is a `callable` taking `(game, state)` and returning a `move`. The function `player` turns a search algorithm into a player; `random_player` picks uniformly from the legal moves.


### Code cell 15
```python
def random_player(game, state):
    return random.choice(list(game.actions(state)))

def player(search_algorithm):
    """A game player who uses the specified search algorithm"""
    return lambda game, state: search_algorithm(game, state)[1]
```


### Playing a game

First an optimal alpha-beta player (X) against a random player (O). The alpha-beta player never loses; if the random player is lucky it will be a draw.


### Code cell 17
```python
play_game(TicTacToe(), dict(X=player(alphabeta_search), O=random_player), verbose=True).utility
```

**Output (stdout):**
```
Player X move: (0, 1)
. . .
X . .
. . .

Player O move: (2, 2)
. . .
X . .
. . O

Player X move: (0, 2)
. . .
X . .
X . O

Player O move: (1, 0)
. O .
X . .
X . O

Player X move: (2, 1)
. O .
X . X
X . O

Player O move: (2, 0)
. O O
X . X
X . O

Player X move: (1, 1)
. O O
X X X
X . O


```

**Result:**
```
1
```


When two optimal players compete, the game is **always a draw**. This is also our first test of your `min_value`: if the minimax player (O) made a mistake, the alpha-beta player would win and this would print `1`.


### Code cell 19
```python
play_game(TicTacToe(), dict(X=player(alphabeta_search), O=player(minimax_search)), verbose=True).utility
```

**Output (stdout):**
```
Player X move: (0, 1)
. . .
X . .
. . .

Player O move: (2, 1)
. . .
X . O
. . .

Player X move: (1, 2)
. . .
X . O
. X .

Player O move: (0, 0)
O . .
X . O
. X .

Player X move: (1, 1)
O . .
X X O
. X .

Player O move: (1, 0)
O O .
X X O
. X .

Player X move: (2, 0)
O O X
X X O
. X .

Player O move: (0, 2)
O O X
X X O
O X .

Player X move: (2, 2)
O O X
X X O
O X X


```

**Result:**
```
0
```


## Part 5 - Heuristic cutoffs

Full-depth search is fine for tic-tac-toe but impossible for large games. `h_alphabeta_search` stops at depth `d` and returns a heuristic value `h(state, player)` instead of searching to the leaves. Here `h` is the constant `0` ("no opinion"), so it only helps when the game is decided within the horizon.


### Code cell 21
```python
def cutoff_depth(d):
    """A cutoff function that searches to depth d."""
    return lambda game, state, depth: depth > d

def cache1(function):
    "Like lru_cache(None), but only considers the first argument of function."
    cache = {}
    def wrapped(x, *args):
        if x not in cache:
            cache[x] = function(x, *args)
        return cache[x]
    return wrapped

def h_alphabeta_search(game, state, cutoff=cutoff_depth(6), h=lambda s, p: 0):
    """Search game to determine best action; use alpha-beta pruning.
    As in [Figure 5.7], this version searches all the way to the leaves."""

    player = state.to_move

    @cache1
    def max_value(state, alpha, beta, depth):
        if game.is_terminal(state):
            return game.utility(state, player), None
        if cutoff(game, state, depth):
            return h(state, player), None
        v, move = -infinity, None
        for a in game.actions(state):
            v2, _ = min_value(game.result(state, a), alpha, beta, depth+1)
            if v2 > v:
                v, move = v2, a
                alpha = max(alpha, v)
            if v >= beta:
                return v, move
        return v, move

    @cache1
    def min_value(state, alpha, beta, depth):
        if game.is_terminal(state):
            return game.utility(state, player), None
        if cutoff(game, state, depth):
            return h(state, player), None
        v, move = +infinity, None
        for a in game.actions(state):
            v2, _ = max_value(game.result(state, a), alpha, beta, depth + 1)
            if v2 < v:
                v, move = v2, a
                beta = min(beta, v)
            if v <= alpha:
                return v, move
        return v, move

    return max_value(state, -infinity, +infinity, 0)
```


### Code cell 22
```python
play_game(TicTacToe(), {'X':player(h_alphabeta_search), 'O':player(h_alphabeta_search)}, verbose=True).utility
```

**Output (stdout):**
```
Player X move: (0, 1)
. . .
X . .
. . .

Player O move: (2, 1)
. . .
X . O
. . .

Player X move: (1, 2)
. . .
X . O
. X .

Player O move: (0, 0)
O . .
X . O
. X .

Player X move: (1, 1)
O . .
X X O
. X .

Player O move: (1, 0)
O O .
X X O
. X .

Player X move: (2, 0)
O O X
X X O
. X .

Player O move: (0, 2)
O O X
X X O
O X .

Player X move: (2, 2)
O O X
X X O
O X X


```

**Result:**
```
0
```


### Code cell 23
```python
class CountCalls:
    """Delegate all attribute gets to the object, and count them in ._counts"""
    def __init__(self, obj):
        self._object = obj
        self._counts = Counter()

    def __getattr__(self, attr):
        "Delegate to the original object, after incrementing a counter."
        self._counts[attr] += 1
        return getattr(self._object, attr)

def report(game, searchers):
    for searcher in searchers:
        game = CountCalls(game)
        searcher(game, game.initial)
        print('Result states: {:7,d}; Terminal tests: {:7,d}; for {}'.format(
            game._counts['result'], game._counts['is_terminal'], searcher.__name__))

report(TicTacToe(), (alphabeta_search, h_alphabeta_search))
```

**Output (stdout):**
```
Result states:  23,177; Terminal tests:  23,178; for alphabeta_search
Result states:   3,838; Terminal tests:   2,423; for h_alphabeta_search

```


## Part 6 - Advanced: analysing minimax

### 6.1 How much work does each algorithm do?

`CountCalls` counts how often the search calls `game.result` (generated states) and `game.is_terminal`. We add plain `minimax_search` to the comparison. This one takes a few seconds because it visits the **whole** game tree (about 550,000 states for tic-tac-toe).


### Code cell 25
```python
def count_work(searcher):
    game = CountCalls(TicTacToe())
    t0 = time.time()
    value, move = searcher(game, game.initial)
    dt = time.time() - t0
    return dict(algorithm=searcher.__name__, value_for_X=value,
                result_calls=game._counts['result'], terminal_tests=game._counts['is_terminal'],
                seconds=round(dt, 2))

work = pd.DataFrame([count_work(s) for s in (minimax_search, alphabeta_search, h_alphabeta_search)])
work["fraction_of_minimax"] = (work.result_calls / work.result_calls.iloc[0]).round(4)
work
```

**Result:**
```
            algorithm  value_for_X  result_calls  terminal_tests  seconds  fraction_of_minimax
0      minimax_search            0        549945          549946     8.44               1.0000
1    alphabeta_search            0         23177           23178     0.43               0.0421
2  h_alphabeta_search            0          3838            2423     0.08               0.0070
```


**Reading the table**

* `value_for_X = 0` for the minimax and alpha-beta rows: tic-tac-toe is a **draw** with perfect play from both sides.
* Alpha-beta returns *exactly the same value* with a small fraction of the work, because it skips branches that cannot change the answer.
* The depth-limited search does even less work, and still finds the right value here because the game is short.


### 6.2 What does minimax think of every move?

`action_values` evaluates every legal move of the player to move, assuming perfect play afterwards. The value is from the mover's point of view: **+1 forced win, 0 draw, -1 forced loss**.

Because the game is zero-sum, the value of move `a` for the mover is minus the value that the search returns for the *opponent* in the resulting position.


### Code cell 28
```python
def action_values(game, state, search=alphabeta_search):
    """Value (for the player to move) of each legal action, assuming perfect play afterwards."""
    vals = {}
    for a in game.actions(state):
        nxt = game.result(state, a)
        if game.is_terminal(nxt):
            vals[a] = game.utility(nxt, state.to_move)
        else:
            vals[a] = -search(game, nxt)[0]
    return vals

def board_from_moves(game, moves):
    s = game.initial
    for m in moves:
        s = game.result(s, m)
    return s

def draw_board(ax, state, values=None, kind="value", title="", fmt="{:.0f}"):
    """Draw a 3x3 board. `values` = {square: number} is painted on the empty squares.
    kind='value' colours by sign (green win / grey draw / red loss); kind='count' uses a blue intensity scale."""
    ax.set_xlim(0, 3); ax.set_ylim(3, 0); ax.set_aspect("equal"); ax.axis("off")
    vmax = max(values.values()) if (values and kind == "count") else 1
    vmax = max(vmax, 1)
    for x in range(3):
        for y in range(3):
            mark = state[x, y]
            fc = "white"
            if mark == '.' and values and (x, y) in values:
                v = values[(x, y)]
                if kind == "value":
                    fc = {1: "#a8e6b5", 0: "#e0e0e0", -1: "#f4b6b0"}[int(round(v))]
                else:
                    fc = plt.cm.Blues(0.12 + 0.78 * v / vmax)
            ax.add_patch(Rectangle((x, y), 1, 1, fc=fc, ec="black", lw=1.5))
            if mark != '.':
                ax.text(x + .5, y + .5, mark, ha="center", va="center", fontsize=34, fontweight="bold",
                        color="#1a73e8" if mark == 'X' else "#d93025")
            elif values and (x, y) in values:
                ax.text(x + .5, y + .5, fmt.format(values[(x, y)]), ha="center", va="center", fontsize=15)
    ax.set_title(title, fontsize=11)

positions = {
    "Empty board (X to move)": [],
    "O must block column 0 (O to move)": [(0, 0), (1, 0), (0, 1)],
    "X can win now (X to move)": [(0, 0), (1, 1), (0, 1), (2, 2)],
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, (title, moves) in zip(axes, positions.items()):
    st = board_from_moves(TicTacToe(), moves)
    draw_board(ax, st, action_values(TicTacToe(), st), kind="value", title=title)
plt.suptitle("Minimax value of every legal move  (green = forced win, grey = draw, red = forced loss)", fontsize=13)
plt.tight_layout()
plt.show()
```

**Figure:**

![](figures/cell_28_fig_0.png)


**What to notice.** On the empty board every first move is worth `0`: no opening wins or loses by force. In the middle position O must stop X's column, but **every** move is red (`-1`): even after blocking at `(0, 2)`, X replies `(1, 1)` and makes two threats at once (a *fork*: `(2, 2)` on the diagonal and `(2, 1)` on the middle row), so O is already lost. In the last position three moves are green (value `1`): `(0, 2)` wins at once, and `(1, 0)` and `(2, 0)` also win by force; `(1, 2)` only draws and `(2, 1)` loses.


### 6.3 Correctness check: minimax and alpha-beta must agree

Alpha-beta is *defined* to return the same value as minimax. That gives us an independent test for your `min_value`: on many random positions, the values from the two searches must be identical. (The returned *move* may differ when several moves tie, so we compare values only.)


### Code cell 31
```python
def random_position(game, n_moves):
    s = game.initial
    for _ in range(n_moves):
        if game.is_terminal(s):
            break
        s = game.result(s, random.choice(list(game.actions(s))))
    return s

random.seed(0)
game = TicTacToe()
checked, mismatches = 0, []
for n_moves in range(2, 8):                      # positions with 2..7 moves already played
    for _ in range(15):
        st = random_position(game, n_moves)
        if game.is_terminal(st):
            continue
        v_mm = minimax_search(game, st)[0]
        v_ab = alphabeta_search(game, st)[0]
        checked += 1
        if v_mm != v_ab:
            mismatches.append((st, v_mm, v_ab))
print(f"checked {checked} random positions, mismatches: {len(mismatches)}")
assert not mismatches, "minimax and alpha-beta disagree - check min_value"
```

**Output (stdout):**
```
checked 80 random positions, mismatches: 0

```


### 6.4 Proof by exhaustion: a perfect player can never lose

Playing against a random opponent only samples a few games. Here we check **every** possible opponent. We let the perfect player choose its move by search, and let the opponent try *every* legal reply at every turn. The worst result seen over the whole tree must be `0` (a draw) for the perfect player.

(We cache the chosen move per position, otherwise the same positions would be searched thousands of times.)


### Code cell 33
```python
def cached_player(search_algorithm):
    """Like `player`, but remembers the move chosen in each position."""
    cache = {}
    def p(game, state):
        if state not in cache:
            cache[state] = search_algorithm(game, state)[1]
        return cache[state]
    return p

def worst_case(game, me, strategy):
    """Let `me` follow `strategy` while the opponent tries ALL moves.
    Returns (number of complete games examined, worst utility for `me`)."""
    stats = {"leaves": 0, "worst": 1}
    def rec(state):
        if game.is_terminal(state):
            stats["leaves"] += 1
            stats["worst"] = min(stats["worst"], game.utility(state, me))
        elif state.to_move == me:
            rec(game.result(state, strategy(game, state)))
        else:
            for a in game.actions(state):
                rec(game.result(state, a))
    rec(game.initial)
    return stats["leaves"], stats["worst"]

game = TicTacToe()
rows = []
for name, search in [("alphabeta", alphabeta_search), ("minimax", minimax_search)]:
    strat = cached_player(search)
    for me in ("X", "O"):
        t0 = time.time()
        n, worst = worst_case(game, me, strat)
        rows.append(dict(search=name, plays_as=me, games_examined=n, worst_result=worst,
                         never_loses=(worst >= 0), seconds=round(time.time() - t0, 1)))
pd.DataFrame(rows)
```

**Result:**
```
      search plays_as  games_examined  worst_result  never_loses  seconds
0  alphabeta        X             188             0         True      0.5
1  alphabeta        O             733             0         True      1.0
2    minimax        X             188             0         True      8.1
3    minimax        O             733             0         True      7.6
```


`never_loses = True` for every row means that against *any* opponent, in *any* line of play, the minimax and alpha-beta players are guaranteed at least a draw. If your `min_value` had the bug (`>` instead of `<`) this would show `False`.


## Part 7 - Advanced: how much depth does a good player need?

`h_alphabeta_search` with `h = 0` only recognises wins and losses that fall inside its horizon. We let it play 100 games against the random player (50 as X, 50 as O) for horizons `d = 0 .. 8`, and plot the result. A shallow search cannot see threats coming and often plays an arbitrary move (the curve is not perfectly smooth because 100 games per depth is a small sample). As the horizon reaches the depth of the game, it never loses.


### Code cell 36
```python
def play_match(p_x, p_o):
    """Play one game; return the final utility from X's point of view (+1 X wins, -1 O wins, 0 draw)."""
    return play_game(TicTacToe(), {'X': p_x, 'O': p_o}).utility

def head_to_head(p1, p2, n_games=20, seed=0):
    """p1 plays n_games as X and n_games as O against p2. Results are from p1's point of view."""
    random.seed(seed)
    rec = {"as X": Counter(), "as O": Counter()}
    for _ in range(n_games):
        u = play_match(p1, p2)
        rec["as X"]["win" if u == 1 else "loss" if u == -1 else "draw"] += 1
        u = play_match(p2, p1)
        rec["as O"]["win" if u == -1 else "loss" if u == 1 else "draw"] += 1
    return rec

def summarize(rec):
    tot = rec["as X"] + rec["as O"]
    n = sum(tot.values())
    return dict(games=n, win=tot["win"], draw=tot["draw"], loss=tot["loss"],
                win_rate=round(tot["win"] / n, 3), non_loss_rate=round((tot["win"] + tot["draw"]) / n, 3))

rows = []
for d in range(0, 9):
    p = lambda g, s, d=d: h_alphabeta_search(g, s, cutoff=cutoff_depth(d))[1]
    rows.append(dict(depth=d, **summarize(head_to_head(p, random_player, n_games=50, seed=d))))
depth_df = pd.DataFrame(rows)
depth_df
```

**Result:**
```
   depth  games  win  draw  loss  win_rate  non_loss_rate
0      0    100   46     3    51      0.46           0.49
1      1    100   62    31     7      0.62           0.93
2      2    100   76    12    12      0.76           0.88
3      3    100   76     8    16      0.76           0.84
4      4    100   62    19    19      0.62           0.81
5      5    100   82    18     0      0.82           1.00
6      6    100   89    11     0      0.89           1.00
7      7    100   85    15     0      0.85           1.00
8      8    100   93     7     0      0.93           1.00
```


### Code cell 37
```python
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(depth_df.depth, depth_df.win_rate, marker="o", label="win rate")
ax.plot(depth_df.depth, depth_df.non_loss_rate, marker="s", label="win + draw rate")
ax.set_xlabel("search depth cutoff d")
ax.set_ylabel("fraction of 100 games vs random")
ax.set_title("Alpha-beta strength vs search depth (h = 0)")
ax.set_ylim(0, 1.05)
ax.legend()
plt.show()
```

**Figure:**

![](figures/cell_37_fig_0.png)


# Part 8 - Monte Carlo Tree Search

Minimax needs the whole tree (or a good heuristic). **MCTS** instead builds a *partial* tree guided by random playouts, and repeats four phases `N` times:

| Phase | What happens | Code |
|---|---|---|
| 1. **Select** | From the root walk down to a leaf, always taking the child with the best **UCB** score | `select` (given) |
| 2. **Expand** | Add the leaf's children to the tree and pick one of them | `expand` (given) |
| 3. **Simulate** | Play random moves from that child to the end of the game and read the result | `simulate` (given) |
| 4. **Backpropagate** | Add the result to every node on the path back to the root | `backprop` (given) |

**UCB** (upper confidence bound) balances exploitation and exploration:

$$\text{UCB}(n) = \frac{U(n)}{N(n)} + C\sqrt{\frac{\ln N(\text{parent})}{N(n)}}$$

`U/N` is the average result of the node (exploitation); the second term is large for rarely visited nodes (exploration). Unvisited nodes get `inf`, so each child is tried at least once.

**Your task:** the `for` loop in `monte_carlo_tree_search` already has `select`, `simulate` and the final move choice. You write the two lines that connect **expand** and **backprop**.


<div style="background:#e6f4ea;border-left:6px solid #1e8e3e;padding:10px 14px;">
<b>ASSIGNMENT BLANKS (10 + 10 points) - inside <code>monte_carlo_tree_search</code></b><br>
Blank 1: <code>child = expand(leaf)</code><br>
Blank 2: <code>backprop(child, result)</code>
</div>


### Code cell 40
```python
class MCT_Node:
    """Node in the Monte Carlo search tree, keeps track of the children states."""

    def __init__(self, parent=None, state=None, U=0, N=0):
        self.__dict__.update(parent=parent, state=state, U=U, N=N)
        self.children = {}
        self.actions = None


def ucb(n, C=1.4):
    """Upper confidence bound
    """
    return np.inf if n.N == 0 else n.U / n.N + C * np.sqrt(np.log(n.parent.N) / n.N)

def monte_carlo_tree_search(state, game, N=1000):
    def select(n):
        """select a leaf node in the tree"""
        if n.children:
            return select(max(n.children.keys(), key=ucb))
        else:
            return n

    def expand(n):
        """expand the leaf node by adding all its children states"""
        if not n.children and not game.is_terminal(n.state):
            n.children = {MCT_Node(state=game.result(n.state, action), parent=n): action
                          for action in game.actions(n.state)}
        return select(n)

    def simulate(game, state):
        """simulate the utility of current state by random picking a step"""
        player = game.to_move(state)
        while not game.is_terminal(state):
            action = random.choice(list(game.actions(state)))
            state = game.result(state, action)
        v = game.utility(state, player)
        return -v

    def backprop(n, utility):
        """passing the utility back to all parent nodes"""
        if utility > 0:
            n.U += utility
        # if utility == 0:
        #     n.U += 0.5
        n.N += 1
        if n.parent:
            backprop(n.parent, -utility)

    root = MCT_Node(state=state)

    for _ in range(N):
        leaf = select(root)
        #############################Write your code here#################################### (10 points)
        # Hint: One single line; call the expand function define above and return child for the simulate function below
        child = expand(leaf)
        ###############################End code#########################################################
        result = simulate(game, child.state)
        #############################Write your code here#################################### (10 points)
        # Hint: One single line; call the backprop function define above; you only need to specify the two arguments for the backprop function
        backprop(child, result)
        ###############################End code#########################################################

    max_state = max(root.children, key=ucb)

    return root.children.get(max_state)

def mcts_player(game, state):
    return monte_carlo_tree_search(state, game)
```


### Why these two lines are right

* **`child = expand(leaf)`** - `expand` adds the children of `leaf` (unless it is a terminal state) and returns one child to simulate from. The simulation uses `child.state`, so the variable must be called `child`.
* **`backprop(child, result)`** - `simulate` returns the game result from the point of view of the player who *just moved into* `child`. `backprop` adds it to `child` and walks up the parents, flipping the sign at every level (`-utility`), because what is a win for one player is a loss for the other. It must start at `child` (the simulated node), not at `leaf` or `root`, so that the count `N` and the wins `U` stay consistent.

**Sign convention to remember.** A node's `U/N` is the win rate of the player who moved *into* that node. A parent picks the child with the highest `U/N`, i.e. the move that is best for the player choosing. Both are consistent with `simulate` returning `-v`.


### Playing games with MCTS

MCTS (X) against the random player, then against the depth-6 alpha-beta player (O). Each MCTS move uses 1000 simulations.


### Code cell 43
```python
play_game(TicTacToe(), {'X': mcts_player, 'O': random_player}, verbose=True).utility
```

**Output (stdout):**
```
Player X move: (1, 2)
. . .
. . .
. X .

Player O move: (2, 0)
. . O
. . .
. X .

Player X move: (2, 2)
. . O
. . .
. X X

Player O move: (2, 1)
. . O
. . O
. X X

Player X move: (0, 0)
X . O
. . O
. X X

Player O move: (1, 1)
X . O
. O O
. X X

Player X move: (0, 2)
X . O
. O O
X X X


```

**Result:**
```
1
```


### Code cell 44
```python
play_game(TicTacToe(), {'X': mcts_player, 'O': player(h_alphabeta_search)}, verbose=True).utility
```

**Output (stdout):**
```
Player X move: (2, 0)
. . X
. . .
. . .

Player O move: (1, 1)
. . X
. O .
. . .

Player X move: (1, 2)
. . X
. O .
. X .

Player O move: (0, 1)
. . X
O O .
. X .

Player X move: (2, 1)
. . X
O O X
. X .

Player O move: (2, 2)
. . X
O O X
. X O

Player X move: (0, 0)
X . X
O O X
. X O

Player O move: (1, 0)
X O X
O O X
. X O

Player X move: (0, 2)
X O X
O O X
X X O


```

**Result:**
```
0
```


## Part 9 - Advanced: analysing MCTS

### 9.1 Tournaments

One game proves nothing, since MCTS is random. `head_to_head` (defined in Part 7) plays the first player `n_games` times as X and `n_games` times as O against the second. We compare MCTS with three opponents:

* the **random** player (MCTS should win most games and almost never lose),
* the **perfect** alpha-beta player (MCTS cannot win; the best possible result is a draw every game),
* **another MCTS** (a mirror match: mostly draws).

A fixed random seed makes the numbers reproducible.


### Code cell 46
```python
perfect = cached_player(alphabeta_search)      # cached, so the opening search is done only once

matches = {
    "MCTS vs random":    (mcts_player, random_player, 25),
    "MCTS vs alphabeta": (mcts_player, perfect,       10),
    "MCTS vs MCTS":      (mcts_player, mcts_player,   10),
}

rows = []
for name, (p1, p2, n) in matches.items():
    t0 = time.time()
    rec = head_to_head(p1, p2, n_games=n, seed=1)
    row = dict(match=name, **summarize(rec))
    row["as X (W/D/L)"] = f'{rec["as X"]["win"]}/{rec["as X"]["draw"]}/{rec["as X"]["loss"]}'
    row["as O (W/D/L)"] = f'{rec["as O"]["win"]}/{rec["as O"]["draw"]}/{rec["as O"]["loss"]}'
    row["seconds"] = round(time.time() - t0, 1)
    rows.append(row)
tournament = pd.DataFrame(rows)
tournament
```

**Result:**
```
               match  games  win  draw  loss  win_rate  non_loss_rate as X (W/D/L) as O (W/D/L)  seconds
0     MCTS vs random     50   46     1     3      0.92           0.94       24/1/0       22/0/3     20.4
1  MCTS vs alphabeta     20    0     6    14      0.00           0.30        0/6/4       0/0/10      9.1
2       MCTS vs MCTS     20   11     0     9      0.55           0.55       10/0/0        1/0/9     15.5
```


**Reading the table.**

* Against random, MCTS wins the great majority of games.
* Against the perfect player it can never win (`win = 0` is guaranteed, since tic-tac-toe is a draw), so the best possible result is a draw every game.
* **Important:** with the provided settings MCTS also **loses** a large share of its games against the perfect player (14 of 20 in the run saved above), and occasionally to random. This does *not* mean your two lines are wrong; it is a property of the provided scaffolding, which Part 9.4 explains and measures. (In the mirror match the first player, X, usually wins, likely because both sides gamble for wins and X moves first.)


### 9.2 What does MCTS "see"?

`mcts_tree` below is the same algorithm as `monte_carlo_tree_search`, but it returns the whole **root node** so that we can inspect the tree after the search. It is for analysis only; the graded function above is not changed.

We plot, for each legal move, how many of the 1000 simulations MCTS spent on it (`N` of the child). MCTS concentrates its effort on promising moves, so a good move gets many more visits.


### Code cell 49
```python
def mcts_tree(state, game, N=1000, draw_value=0.0):
    """Same search as monte_carlo_tree_search, but returns the root so the tree can be inspected.
    `draw_value` is the credit a draw gets in backprop (0 = as provided; 0.5 = the commented-out option)."""
    def select(n):
        return select(max(n.children.keys(), key=ucb)) if n.children else n
    def expand(n):
        if not n.children and not game.is_terminal(n.state):
            n.children = {MCT_Node(state=game.result(n.state, a), parent=n): a for a in game.actions(n.state)}
        return select(n)
    def simulate(game, state):
        me = game.to_move(state)
        while not game.is_terminal(state):
            state = game.result(state, random.choice(list(game.actions(state))))
        return -game.utility(state, me)
    def backprop(n, u):
        if u > 0:
            n.U += u
        elif u == 0:
            n.U += draw_value
        n.N += 1
        if n.parent:
            backprop(n.parent, -u)
    root = MCT_Node(state=state)
    for _ in range(N):
        child = expand(select(root))
        backprop(child, simulate(game, child.state))
    return root

def root_visits(root):
    return {a: node.N for node, a in root.children.items()}

random.seed(3)
game = TicTacToe()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, (title, moves) in zip(axes, positions.items()):
    st = board_from_moves(game, moves)
    root = mcts_tree(st, game, N=1000)
    draw_board(ax, st, root_visits(root), kind="count", title=title)
plt.suptitle("MCTS: number of simulations (out of 1000) spent on each legal move", fontsize=13)
plt.tight_layout()
plt.show()
```

**Figure:**

![](figures/cell_49_fig_0.png)


**What to notice.** In the middle position every move loses (see 6.2), so MCTS has no clearly best move and spreads its simulations over all of them (110 to 218 visits each). In the last position the immediate win `(0, 2)` collects 610 of the 1000 simulations, far more than any other move. On the empty board the visits are spread out (63 to 170 per move), because no opening is clearly best.


### 9.3 More simulations, stronger play

The number of simulations `N` is MCTS's thinking budget. We vary `N` and measure results against the random player (20 games as X and 20 as O for each setting). With very few simulations the tree is almost empty and MCTS plays close to random; with more, it beats random more often. With only 40 games per setting the curve is noisy, and it flattens out at larger `N` because of the final-move rule discussed in 9.4.


### Code cell 52
```python
def mcts_player_n(n_sims):
    return lambda game, state: monte_carlo_tree_search(state, game, N=n_sims)

rows = []
for n_sims in [2, 10, 30, 100, 300, 1000]:
    t0 = time.time()
    rec = head_to_head(mcts_player_n(n_sims), random_player, n_games=20, seed=n_sims)
    rows.append(dict(simulations=n_sims, **summarize(rec), seconds=round(time.time() - t0, 1)))
sims_df = pd.DataFrame(rows)
sims_df
```

**Result:**
```
   simulations  games  win  draw  loss  win_rate  non_loss_rate  seconds
0            2     40   21     5    14     0.525          0.650      0.1
1           10     40   25     3    12     0.625          0.700      0.4
2           30     40   29     3     8     0.725          0.800      0.6
3          100     40   31     2     7     0.775          0.825      1.8
4          300     40   36     1     3     0.900          0.925      5.3
5         1000     40   33     2     5     0.825          0.875     15.7
```


### Code cell 53
```python
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.plot(sims_df.simulations, sims_df.win_rate, marker="o", label="win rate")
ax.plot(sims_df.simulations, sims_df.non_loss_rate, marker="s", label="win + draw rate")
ax.set_xscale("log")
ax.set_xlabel("simulations per move N (log scale)")
ax.set_ylabel("fraction of 40 games vs random")
ax.set_title("MCTS strength vs simulation budget")
ax.set_ylim(0, 1.05)
ax.legend()
plt.show()
```

**Figure:**

![](figures/cell_53_fig_0.png)


### 9.4 Why does the provided MCTS sometimes lose? Two design choices

The table in 9.1 shows losses that a strong player should not have. Two details of the provided code cause this. Neither involves your two lines, and **the graded function is not changed**; we only measure alternatives.

1. **Draws are scored like losses.** In `backprop`, only `utility > 0` adds to `U`. The line that would give a draw half a point (`n.U += 0.5`) is commented out. So MCTS does not distinguish "draw" from "loss", and gambles for wins even when a draw is the best achievable result.
2. **The move played uses UCB.** The final move is the child with the highest UCB score, which still includes the exploration bonus `C*sqrt(ln N_parent / N)`. A rarely visited, noisy child can win this comparison. The usual alternative is the **most visited** child ("robust child").

We test all four combinations against the perfect player and the random player with `N = 1000` simulations.


### Code cell 55
```python
def mcts_player_variant(n_sims, draw_value=0.0, final="ucb"):
    """MCTS with a configurable draw credit and final-move rule (analysis only)."""
    def p(game, state):
        root = mcts_tree(state, game, N=n_sims, draw_value=draw_value)
        if final == "ucb":
            return root.children[max(root.children, key=ucb)]
        return root.children[max(root.children, key=lambda c: c.N)]
    return p

variants = [
    ("provided: draw=0, play highest UCB", dict(draw_value=0.0, final="ucb")),
    ("draw=0, play most visited",          dict(draw_value=0.0, final="visits")),
    ("draw=0.5, play highest UCB",         dict(draw_value=0.5, final="ucb")),
    ("draw=0.5, play most visited",        dict(draw_value=0.5, final="visits")),
]

rows = []
for label, kw in variants:
    t0 = time.time()
    vs_perfect = summarize(head_to_head(mcts_player_variant(1000, **kw), perfect, n_games=8, seed=5))
    vs_random  = summarize(head_to_head(mcts_player_variant(1000, **kw), random_player, n_games=20, seed=6))
    rows.append({"variant": label,
                 "vs perfect: W/D/L": f'{vs_perfect["win"]}/{vs_perfect["draw"]}/{vs_perfect["loss"]}',
                 "vs perfect: non-loss": vs_perfect["non_loss_rate"],
                 "vs random: W/D/L": f'{vs_random["win"]}/{vs_random["draw"]}/{vs_random["loss"]}',
                 "vs random: non-loss": vs_random["non_loss_rate"],
                 "seconds": round(time.time() - t0, 1)})
variants_df = pd.DataFrame(rows)
variants_df
```

**Result:**
```
                              variant vs perfect: W/D/L  vs perfect: non-loss vs random: W/D/L  vs random: non-loss  seconds
0  provided: draw=0, play highest UCB            0/6/10                 0.375           35/0/5                0.875     22.7
1           draw=0, play most visited            0/14/2                 0.875           39/0/1                0.975     22.1
2          draw=0.5, play highest UCB            0/10/6                 0.625           35/4/1                0.975     22.8
3         draw=0.5, play most visited            0/16/0                 1.000           36/4/0                1.000     28.3
```


**Conclusion.** Giving a draw half a point **and** playing the most visited child makes MCTS essentially unbeatable on tic-tac-toe: it draws the perfect player and never loses to random. The provided version still works (it beats random most of the time and your two lines are correct), but it is the weakest of the four. This is a nice illustration that in MCTS the *backpropagated value* and the *final move rule* matter as much as the four phases themselves.


## Part 10 - Self-tests 

These checks fail loudly if something is wrong:

1. `minimax_search` gives value `0` for tic-tac-toe (a draw), the same as `alphabeta_search`.
2. `minimax_search` and `alphabeta_search` agree on random positions (Part 6.3 already asserted this).
3. The minimax player never loses against any opponent, as first and as second player (exhaustive).
4. `monte_carlo_tree_search` returns a legal move.
5. The provided MCTS never beats the perfect player (nobody can) and beats the random player most of the time.
6. The improved MCTS variant from Part 9.4 holds the perfect player to draws.


### Code cell 58
```python
game = TicTacToe()

# 1. value of the initial position
v_mm = minimax_search(game, game.initial)[0]
v_ab = alphabeta_search(game, game.initial)[0]
assert v_mm == 0 and v_ab == 0, (v_mm, v_ab)
print("OK 1: value of the empty board is 0 (draw) for minimax and alpha-beta")

# 2. random positions agree (re-check quickly on fresh positions)
random.seed(42)
for _ in range(40):
    st = random_position(game, random.randint(2, 7))
    if not game.is_terminal(st):
        assert minimax_search(game, st)[0] == alphabeta_search(game, st)[0]
print("OK 2: minimax == alpha-beta on 40 fresh random positions")

# 3. minimax never loses (exhaustive over every opponent line)
strat = cached_player(minimax_search)
for me in ("X", "O"):
    n, worst = worst_case(game, me, strat)
    assert worst >= 0, f"minimax as {me} can lose!"
print("OK 3: minimax never loses, as X or as O, against any opponent")

# 4. MCTS returns a legal move
for moves in positions.values():
    st = board_from_moves(game, moves)
    mv = monte_carlo_tree_search(st, game, N=200)
    assert mv in game.actions(st), (mv, st)
print("OK 4: monte_carlo_tree_search returns legal moves")

# 5. MCTS as provided: can never beat a perfect player, and beats random most of the time
rec_perfect = head_to_head(mcts_player, perfect, n_games=8, seed=11)
tot = rec_perfect["as X"] + rec_perfect["as O"]
assert tot["win"] == 0, "nobody can beat a perfect tic-tac-toe player - something is wrong"
print("   provided MCTS vs perfect: W/D/L =", tot["win"], tot["draw"], tot["loss"], "(losses are expected, see 9.4)")

rec_random = head_to_head(mcts_player, random_player, n_games=20, seed=12)
tot = rec_random["as X"] + rec_random["as O"]
n = sum(tot.values())
print("   provided MCTS vs random : W/D/L =", tot["win"], tot["draw"], tot["loss"])
assert tot["win"] / n >= 0.6, f"MCTS only won {tot['win']}/{n} against random"
print("OK 5: provided MCTS beats the random player most of the time")

# 6. The improved variant from 9.4 (draw=0.5, most visited) should be very hard to beat
best = mcts_player_variant(1000, draw_value=0.5, final="visits")
rec_best = head_to_head(best, perfect, n_games=8, seed=13)
tot = rec_best["as X"] + rec_best["as O"]
print("   improved MCTS vs perfect: W/D/L =", tot["win"], tot["draw"], tot["loss"])
assert tot["loss"] <= 1, f"improved MCTS lost {tot['loss']} games against a perfect player"
print("OK 6: improved MCTS (draw=0.5, most visited) holds the perfect player to draws")

print("\nAll checks passed.")
```

**Output (stdout):**
```
OK 1: value of the empty board is 0 (draw) for minimax and alpha-beta
OK 2: minimax == alpha-beta on 40 fresh random positions
OK 3: minimax never loses, as X or as O, against any opponent
OK 4: monte_carlo_tree_search returns legal moves
   provided MCTS vs perfect: W/D/L = 0 7 9 (losses are expected, see 9.4)
   provided MCTS vs random : W/D/L = 34 2 4
OK 5: provided MCTS beats the random player most of the time
   improved MCTS vs perfect: W/D/L = 0 16 0
OK 6: improved MCTS (draw=0.5, most visited) holds the perfect player to draws

All checks passed.

```


## Part 11 - Summary

| Algorithm | Needs | Result | Cost |
|---|---|---|---|
| Minimax | full game tree | exactly optimal | ~550,000 states for tic-tac-toe |
| Alpha-beta | full tree, prunes | exactly optimal, same value as minimax | a small fraction of minimax |
| Depth-limited alpha-beta | a cutoff and a heuristic | optimal if the horizon reaches the end | much cheaper, weaker if shallow |
| MCTS (as provided) | only random playouts, no heuristic | approximately optimal; beats random, but can lose to a perfect player | `N` playouts per move |
| MCTS (draw = 0.5, most visited) | same | draws a perfect player, never loses to random | `N` playouts per move |

## Submission checklist

- [ ] `min_value` contains `v2, _ = max_value(game.result(state, a))` / `if v2 < v:` / `v, move = v2, a`
- [ ] `monte_carlo_tree_search` contains `child = expand(leaf)` and `backprop(child, result)`
- [ ] Notebook was run top-to-bottom with **no errors** and all outputs are visible
- [ ] Part 4: alpha-beta vs minimax prints `0` (draw)
- [ ] Part 10 prints **"All checks passed"**
- [ ] File saved/downloaded **after** running (File -> Download -> `.ipynb`) so outputs are included
- [ ] Submit before **Monday, October 12, 2026, 11:00 PM**

## Concepts to be ready to explain

1. **Minimax:** alternates max (our move) and min (opponent's move); leaves return the utility for the player who started the search.
2. **Why `min_value` uses `<`:** the opponent chooses the move that is worst for us.
3. **Alpha-beta:** same value as minimax; `alpha` is the best value MAX can already guarantee and `beta` the best MIN can guarantee; a branch is cut when `v >= beta` (in MAX) or `v <= alpha` (in MIN).
4. **Four MCTS phases:** select, expand, simulate, backpropagate.
5. **UCB:** `U/N + C * sqrt(ln(N_parent) / N)`: exploitation plus exploration.
6. **Why `backprop` negates the utility at each level:** zero-sum game; a win for one player is a loss for the other.
7. **MCTS vs minimax:** MCTS needs no heuristic and works on huge games, but is only approximately optimal; minimax is exact but needs the full tree.
---

**Prepared by Manidip Debnath, Oakland University (manidipdeb@oakland.edu) - Assignment 3, Part 2.**

