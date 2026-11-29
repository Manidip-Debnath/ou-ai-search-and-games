weights = [0, 0.5, 1, 1.2, 1.4, 1.6, 2, 3, 4, 6, 8]
sweep = []
for pname, prob in problems.items():
    opt = solution_report(astar_search(prob))[2]
    for w in weights:
        node, st = best_first_search_stats(prob, lambda n, w=w, p=prob: g(n) + w * p.h(n))
        total = solution_report(node)[2]
        sweep.append(dict(problem=pname, weight=w, cost_ratio=total / opt, expanded=st["expanded"]))
sweep = pd.DataFrame(sweep)

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
for pname in problems:
    d = sweep[sweep.problem == pname]
    axes[0].plot(d.weight, d.expanded, marker="o", label=pname)
    axes[1].plot(d.weight, d.cost_ratio, marker="o", label=pname)
axes[0].set_title("Search effort vs weight"); axes[0].set_xlabel("weight w"); axes[0].set_ylabel("expanded nodes"); axes[0].legend()
axes[1].set_title("Solution quality vs weight"); axes[1].set_xlabel("weight w"); axes[1].set_ylabel("cost / optimal cost")
axes[1].axhline(1.0, color="gray", ls="--", lw=1); axes[1].legend()
plt.tight_layout()
plt.show()