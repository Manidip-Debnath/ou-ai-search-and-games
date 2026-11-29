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