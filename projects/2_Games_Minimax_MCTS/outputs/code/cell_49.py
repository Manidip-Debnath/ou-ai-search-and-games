def mcts_tree(state, game, N=1000, draw_value=0.0):
    """Same search as monte_carlo_tree_search, but returns the root so the tree can be inspected.
    `draw_value` is the credit a draw gets in backprop (0 = as provided; 0.5 = the commented-out option)."""
    def select(n):
        return select(max(n.children.keys(), key=ucb)) if n.children else n
    def expand(n):
        if not n.children and not game.is_terminal(n.state):
            n.children = {MCT_Node(state=game.result(n.state, a), parent=n): a for a in game.actions(n.state)}
        return select(n)
    def simulate(game, state):
        me = game.to_move(state)
        while not game.is_terminal(state):
            state = game.result(state, random.choice(list(game.actions(state))))
        return -game.utility(state, me)
    def backprop(n, u):
        if u > 0:
            n.U += u
        elif u == 0:
            n.U += draw_value
        n.N += 1
        if n.parent:
            backprop(n.parent, -u)
    root = MCT_Node(state=state)
    for _ in range(N):
        child = expand(select(root))
        backprop(child, simulate(game, child.state))
    return root

def root_visits(root):
    return {a: node.N for node, a in root.children.items()}

random.seed(3)
game = TicTacToe()
fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
for ax, (title, moves) in zip(axes, positions.items()):
    st = board_from_moves(game, moves)
    root = mcts_tree(st, game, N=1000)
    draw_board(ax, st, root_visits(root), kind="count", title=title)
plt.suptitle("MCTS: number of simulations (out of 1000) spent on each legal move", fontsize=13)
plt.tight_layout()
plt.show()