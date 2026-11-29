import random
import pytest
from ou_search_games import games as G


def best_move_cache(game):
    cache = {}
    def pick(g, state):
        if state not in cache:
            cache[state] = G.alphabeta_search(g, state)[1]
        return cache[state]
    return pick


def worst_case(game, perfect_is):
    """Worst utility for the perfect player over EVERY opponent reply (exhaustive)."""
    pick = best_move_cache(game)
    worst = 1
    def go(state):
        nonlocal worst
        if game.is_terminal(state):
            worst = min(worst, game.utility(state, perfect_is))
            return
        if state.to_move == perfect_is:
            go(game.result(state, pick(game, state)))
        else:
            for a in game.actions(state):
                go(game.result(state, a))
    go(game.initial)
    return worst


def test_rules_column_win():
    g = G.TicTacToe(); s = g.initial
    for m in [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2)]:
        s = g.result(s, m)
    assert g.is_terminal(s) and g.utility(s, "X") == 1 and g.utility(s, "O") == -1


def test_empty_board_is_a_draw():
    g = G.TicTacToe()
    assert G.minimax_search(g, g.initial)[0] == 0
    assert G.alphabeta_search(g, g.initial)[0] == 0


def test_minimax_matches_alphabeta_on_random_positions():
    rnd = random.Random(7); g = G.TicTacToe(); checked = 0
    while checked < 25:
        s = g.initial
        for _ in range(rnd.randint(2, 7)):
            if g.is_terminal(s): break
            s = g.result(s, rnd.choice(sorted(g.actions(s))))
        if g.is_terminal(s): continue
        assert G.minimax_search(g, s)[0] == G.alphabeta_search(g, s)[0]
        checked += 1


@pytest.mark.parametrize("side", ["X", "O"])
def test_perfect_player_never_loses(side):
    assert worst_case(G.TicTacToe(), side) >= 0


def test_depth_limited_alphabeta_value_and_legal_move():
    g = G.TicTacToe(); v, m = G.h_alphabeta_search(g, g.initial)
    assert v == 0 and m in g.actions(g.initial)


def test_mcts_returns_legal_moves():
    random.seed(3); g = G.TicTacToe(); s = g.initial
    for _ in range(3):
        m = G.monte_carlo_tree_search(s, g, N=200)
        assert m in g.actions(s)
        s = g.result(s, m)


def test_mcts_beats_random_most_of_the_time():
    random.seed(11); g = G.TicTacToe(); wins = 0; games = 12
    for _ in range(games):
        s = g.initial
        while not g.is_terminal(s):
            mv = G.monte_carlo_tree_search(s, g, N=300) if s.to_move == "X" else G.random_player(g, s)
            s = g.result(s, mv)
        wins += g.utility(s, "X") == 1
    assert wins >= 8
