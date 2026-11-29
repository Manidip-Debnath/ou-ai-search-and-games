def plot_map(path=None, title="Route map", ax=None, show_costs=True):
    """Draw the map with matplotlib. If `path` (list of states) is given it is highlighted in red."""
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(11, 8))
    # roads
    roads = {tuple(sorted(k)): d for k, d in edges.items()}   # one entry per road (Map adds reverse links)
    for (a, b), d in roads.items():
        (x1, y1), (x2, y2) = vertices[a], vertices[b]
        ax.plot([x1, x2], [y1, y2], color="#b0b7c3", lw=1.8, zorder=1)
        if show_costs:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2, str(d), fontsize=8, color="#555",
                    ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=2)
    # highlighted route
    if path and len(path) > 1:
        xs = [vertices[s][0] for s in path]
        ys = [vertices[s][1] for s in path]
        ax.plot(xs, ys, color="#d93025", lw=4, zorder=3, solid_capstyle="round")
    # cities
    for v, (x, y) in vertices.items():
        on_path = bool(path) and v in path
        color = "#d93025" if on_path else "#1a73e8"
        if path and v == path[0]:
            color = "#1e8e3e"          # start = green
        if path and v == path[-1]:
            color = "#f9ab00"          # goal  = amber
        ax.scatter([x], [y], s=480, color=color, edgecolor="white", linewidth=2, zorder=4)
        ax.text(x, y, v, color="white", ha="center", va="center", fontsize=11, fontweight="bold", zorder=5)
    ax.set_title(title, fontsize=14)
    ax.set_aspect("equal")
    ax.invert_yaxis()   # (0, 0) is top-left, like the notebook's coordinate convention
    ax.axis("off")
    if own_fig:
        plt.show()

plot_map(title="Road map (numbers = road length)")