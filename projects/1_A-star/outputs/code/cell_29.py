for name, prob in problems.items():
    states, costs, total = solution_report(astar_search(prob))
    print(f"{name}: {prob.initial} -> {prob.goal}")
    print("   path :", " -> ".join(states))
    print("   edges:", costs)
    print("   total:", total, "\n")