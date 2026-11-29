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