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