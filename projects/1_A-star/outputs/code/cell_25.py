def solution_report(node, problem=None):
    """Return (path, per-edge costs, total cost) for a solution node."""
    states = path_states(node)
    costs = [edges[(states[i - 1], states[i])] for i in range(1, len(states))]
    return states, costs, sum(costs)