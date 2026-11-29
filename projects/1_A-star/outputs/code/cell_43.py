# How good is the heuristic? Compare h(start) with the true optimal cost for the four problems.
rows = []
for pname, prob in problems.items():
    true_cost = dijkstra_all(prob.goal)[prob.initial]
    h0 = prob.h(Node(prob.initial))
    rows.append(dict(problem=pname, start=prob.initial, goal=prob.goal,
                     h_start=round(h0, 1), true_cost=true_cost, h_over_true=round(h0 / true_cost, 3)))
pd.DataFrame(rows)