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