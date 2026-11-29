def mcts_player_n(n_sims):
    return lambda game, state: monte_carlo_tree_search(state, game, N=n_sims)

rows = []
for n_sims in [2, 10, 30, 100, 300, 1000]:
    t0 = time.time()
    rec = head_to_head(mcts_player_n(n_sims), random_player, n_games=20, seed=n_sims)
    rows.append(dict(simulations=n_sims, **summarize(rec), seconds=round(time.time() - t0, 1)))
sims_df = pd.DataFrame(rows)
sims_df