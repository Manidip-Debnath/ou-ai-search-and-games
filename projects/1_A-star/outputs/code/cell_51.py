summary = []
for pname, prob in problems.items():
    node, st = best_first_search_stats(prob, lambda n, p=prob: g(n) + p.h(n))
    states, costs, total = solution_report(node)
    summary.append(dict(problem=pname, start=prob.initial, goal=prob.goal,
                        optimal_cost=total, route=" -> ".join(states), expanded=st["expanded"]))
pd.DataFrame(summary)