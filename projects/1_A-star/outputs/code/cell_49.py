# 1. optimality
for pname, prob in problems.items():
    a_cost = solution_report(astar_search(prob))[2]
    d_cost = dijkstra_all(prob.goal)[prob.initial]
    assert a_cost == d_cost, f"{pname}: A* cost {a_cost} != optimal {d_cost}"
print("OK 1: A* is optimal on r1..r4")

# 2. reference output for r1
states, costs, total = solution_report(astar_search(r1))
assert states == ['A', 'S', 'R', 'P', 'B'] and total == 418, (states, total)
print("OK 2: r1 =", states, "cost", total)

# 3. reference output for r3 (weighted A*, weight=2)
states, costs, total = solution_report(weighted_astar_search(r3, weight=2))
assert total == 805, total
print("OK 3: r3 weighted A* (w=2) cost", total, states)

# 4. A* is never worse than UCS in expanded nodes
for pname, prob in problems.items():
    _, s_a = best_first_search_stats(prob, lambda n, p=prob: g(n) + p.h(n))
    _, s_u = best_first_search_stats(prob, lambda n: g(n))
    assert s_a["expanded"] <= s_u["expanded"], (pname, s_a, s_u)
print("OK 4: A* expands <= UCS on r1..r4")

print("\nAll checks passed. astar_search is correct.")