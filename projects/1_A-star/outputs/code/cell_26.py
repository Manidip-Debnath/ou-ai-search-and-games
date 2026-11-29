solution = path_states(astar_search(r1))
cost = [edges[(solution[i-1], solution[i])] for i in range(1, len(solution))]
print(solution)
print(cost)
print(sum(cost))