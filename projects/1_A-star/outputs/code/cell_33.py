def best_first_search_stats(problem, f):
    """Same as best_first_search, but also returns search statistics."""
    node = Node(problem.initial)
    frontier = PriorityQueue([node], key=f)
    reached = {problem.initial: node}
    expanded, generated, max_frontier = 0, 1, 1
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return node, dict(expanded=expanded, generated=generated, max_frontier=max_frontier)
        expanded += 1
        for child in expand(problem, node):
            generated += 1
            s = child.state
            if s not in reached or child.path_cost < reached[s].path_cost:
                reached[s] = child
                frontier.add(child)
        max_frontier = max(max_frontier, len(frontier))
    return failure, dict(expanded=expanded, generated=generated, max_frontier=max_frontier)

ALGORITHMS = {
    "UCS":         lambda p: (lambda n: g(n)),
    "Greedy":      lambda p: (lambda n: p.h(n)),
    "A*":          lambda p: (lambda n: g(n) + p.h(n)),
    "WA* w=1.4":   lambda p: (lambda n: g(n) + 1.4 * p.h(n)),
    "WA* w=2":     lambda p: (lambda n: g(n) + 2.0 * p.h(n)),
    "WA* w=5":     lambda p: (lambda n: g(n) + 5.0 * p.h(n)),
}

rows = []
for pname, prob in problems.items():
    optimal = solution_report(astar_search(prob))[2]
    for aname, make_f in ALGORITHMS.items():
        node, st = best_first_search_stats(prob, make_f(prob))
        states, costs, total = solution_report(node)
        rows.append(dict(problem=pname, algorithm=aname, cost=total,
                         optimal=(total == optimal), subopt_ratio=round(total / optimal, 3),
                         hops=len(states) - 1, **st))

results = pd.DataFrame(rows)
results