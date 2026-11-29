def expanded_states(problem, f):
    """Return the list of states in the order they were expanded."""
    node = Node(problem.initial)
    frontier = PriorityQueue([node], key=f)
    reached = {problem.initial: node}
    order = []
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return order, node
        order.append(node.state)
        for child in expand(problem, node):
            s = child.state
            if s not in reached or child.path_cost < reached[s].path_cost:
                reached[s] = child
                frontier.add(child)
    return order, failure

def plot_expansion(problem, f, title, ax):
    order, goal_node = expanded_states(problem, f)
    path = path_states(goal_node)
    plot_map(path, title=f"{title}\nexpanded {len(order)} nodes", ax=ax, show_costs=False)
    for i, s in enumerate(order, 1):
        x, y = vertices[s]
        ax.text(x + 14, y - 16, str(i), fontsize=9, color="#7b1fa2", fontweight="bold", zorder=6)

prob = r3   # try r1, r2, r4 too
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
plot_expansion(prob, lambda n: g(n),                "UCS (no heuristic)", axes[0])
plot_expansion(prob, lambda n: g(n) + prob.h(n),    "A* (straight-line heuristic)", axes[1])
plt.suptitle(f"Expansion order on {prob.initial} -> {prob.goal}  (purple numbers = order expanded)", fontsize=14)
plt.tight_layout()
plt.show()