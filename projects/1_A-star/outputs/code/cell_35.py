pivot_cost = results.pivot(index="algorithm", columns="problem", values="cost").loc[list(ALGORITHMS)]
pivot_exp  = results.pivot(index="algorithm", columns="problem", values="expanded").loc[list(ALGORITHMS)]

print("Solution cost (lower is better; A* and UCS are optimal):")
display(pivot_cost)
print("\nNodes expanded (lower is cheaper):")
display(pivot_exp)