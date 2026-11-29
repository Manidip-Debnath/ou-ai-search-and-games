fig, axes = plt.subplots(2, 2, figsize=(18, 13))
for ax, (name, prob) in zip(axes.ravel(), problems.items()):
    states, costs, total = solution_report(astar_search(prob))
    plot_map(states, title=f"{name}: {prob.initial} -> {prob.goal}   (A*, cost = {total})", ax=ax, show_costs=False)
plt.tight_layout()
plt.show()