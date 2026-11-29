def make_scaled_h(prob, k):
    return lambda n: k * prob.h(n)

rows = []
for pname, prob in problems.items():
    opt = dijkstra_all(prob.goal)[prob.initial]
    for k in [0, 0.5, 1, 2, 3, 5]:
        total = solution_report(astar_search(prob, h=make_scaled_h(prob, k)))[2]
        rows.append(dict(problem=pname, scale_k=k, admissible=(k <= 1), cost=total, optimal=(total == opt)))
pd.DataFrame(rows).pivot(index="scale_k", columns="problem", values="optimal")