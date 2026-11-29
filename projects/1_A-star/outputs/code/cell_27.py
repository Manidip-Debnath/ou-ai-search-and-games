solution = path_states(weighted_astar_search(r3, weight=2))
cost = [edges[(solution[i-1], solution[i])] for i in range(1, len(solution))]
print(solution)
print(cost)
print(sum(cost))