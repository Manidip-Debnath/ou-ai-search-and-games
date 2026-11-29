def dijkstra_all(source):
    """True shortest distance from `source` to every city (roads are undirected)."""
    dist = {v: math.inf for v in vertices}
    dist[source] = 0
    pq = [(0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v in romania.neighbors[u]:
            nd = d + romania.distances[(u, v)]
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist

adm_violations, cons_violations = [], []
for goal in vertices:
    true_d = dijkstra_all(goal)
    for v in vertices:
        h_v = straight_line_distance(vertices[v], vertices[goal])
        if h_v > true_d[v] + 1e-9:                      # admissibility: h <= h*
            adm_violations.append((v, goal, round(h_v, 2), true_d[v]))
    for (a, b) in list(romania.distances):
        h_a = straight_line_distance(vertices[a], vertices[goal])
        h_b = straight_line_distance(vertices[b], vertices[goal])
        if h_a > romania.distances[(a, b)] + h_b + 1e-9:  # consistency: h(a) <= c(a,b) + h(b)
            cons_violations.append((a, b, goal))

print("Admissibility violations:", len(adm_violations), adm_violations[:5])
print("Consistency violations  :", len(cons_violations), cons_violations[:5])