def action_values(game, state, search=alphabeta_search):
    """Value (for the player to move) of each legal action, assuming perfect play afterwards."""
    vals = {}
    for a in game.actions(state):
        nxt = game.result(state, a)
        if game.is_terminal(nxt):
            vals[a] = game.utility(nxt, state.to_move)
        else:
            vals[a] = -search(game, nxt)[0]
    return vals

def board_from_moves(game, moves):
    s = game.initial
    for m in moves:
        s = game.result(s, m)
    return s

def draw_board(ax, state, values=None, kind="value", title="", fmt="{:.0f}"):
    """Draw a 3x3 board. `values` = {square: number} is painted on the empty squares.
    kind='value' colours by sign (green win / grey draw / red loss); kind='count' uses a blue intensity scale."""
    ax.set_xlim(0, 3); ax.set_ylim(3, 0); ax.set_aspect("equal"); ax.axis("off")
    vmax = max(values.values()) if (values and kind == "count") else 1
    vmax = max(vmax, 1)
    for x in range(3):
        for y in range(3):
            mark = state[x, y]
            fc = "white"
            if mark == '.' and values and (x, y) in values:
                v = values[(x, y)]
                if kind == "value":
                    fc = {1: "#a8e6b5", 0: "#e0e0e0", -1: "#f4b6b0"}[int(round(v))]
                else:
                    fc = plt.cm.Blues(0.12 + 0.78 * v / vmax)
            ax.add_patch(Rectangle((x, y), 1, 1, fc=fc, ec="black", lw=1.5))
            if mark != '.':
                ax.text(x + .5, y + .5, mark, ha="center", va="center", fontsize=34, fontweight="bold",
                        color="#1a73e8" if mark == 'X' else "#d93025")
            elif values and (x, y) in values:
                ax.text(x + .5, y + .5, fmt.format(values[(x, y)]), ha="center", va="center", fontsize=15)
    ax.set_title(title, fontsize=11)

positions = {
    "Empty board (X to move)": [],
    "O must block column 0 (O to move)": [(0, 0), (1, 0), (0, 1)],
    "X can win now (X to move)": [(0, 0), (1, 1), (0, 1), (2, 2)],
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, (title, moves) in zip(axes, positions.items()):
    st = board_from_moves(TicTacToe(), moves)
    draw_board(ax, st, action_values(TicTacToe(), st), kind="value", title=title)
plt.suptitle("Minimax value of every legal move  (green = forced win, grey = draw, red = forced loss)", fontsize=13)
plt.tight_layout()
plt.show()