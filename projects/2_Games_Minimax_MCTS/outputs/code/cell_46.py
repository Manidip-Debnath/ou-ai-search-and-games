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