game = TicTacToe()
s = game.initial
for m in [(0, 0), (1, 1), (0, 1), (2, 2), (0, 2)]:
    s = game.result(s, m)
print(s)
print("terminal?              :", game.is_terminal(s))
print("utility for X / for O  :", game.utility(s, 'X'), "/", game.utility(s, 'O'))
print("empty squares remaining:", sorted(game.actions(s)))
assert game.is_terminal(s) and game.utility(s, 'X') == 1 and game.utility(s, 'O') == -1