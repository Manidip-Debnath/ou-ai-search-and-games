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