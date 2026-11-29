import math
from ou_search_games import astar as A

EXPECTED = {"r1": 418, "r2": 910, "r3": 805, "r4": 445}
PROBLEMS = {"r1": A.r1, "r2": A.r2, "r3": A.r3, "r4": A.r4}


def test_astar_costs_match_notebook():
    for name, p in PROBLEMS.items():
        assert A.astar_search(p).path_cost == EXPECTED[name]


def test_astar_route_r1():
    assert A.path_states(A.astar_search(A.r1)) == ["A", "S", "R", "P", "B"]


def test_astar_equals_dijkstra_optimum():
    for name, p in PROBLEMS.items():
        assert A.astar_search(p).path_cost == A.dijkstra_all(p.goal)[p.initial]


def test_weighted_astar_respects_bound():
    for name, p in PROBLEMS.items():
        for w in (1.2, 1.4, 2, 5):
            cost = A.weighted_astar_search(p, weight=w).path_cost
            assert EXPECTED[name] <= cost <= w * EXPECTED[name] + 1e-9


def test_weighted_astar_r3_w2_is_805():
    assert A.weighted_astar_search(A.r3, weight=2).path_cost == 805


def test_heuristic_admissible_and_consistent():
    for goal in A.vertices:
        true_d = A.dijkstra_all(goal)
        for v in A.vertices:
            assert A.straight_line_distance(A.vertices[v], A.vertices[goal]) <= true_d[v] + 1e-9
        for (a, b), c in A.romania.distances.items():
            ha = A.straight_line_distance(A.vertices[a], A.vertices[goal])
            hb = A.straight_line_distance(A.vertices[b], A.vertices[goal])
            assert ha <= c + hb + 1e-9


def test_map_is_undirected():
    assert len(A.romania.distances) == 46 and all((b, a) in A.romania.distances for (a, b) in A.romania.distances)
