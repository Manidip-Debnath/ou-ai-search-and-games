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