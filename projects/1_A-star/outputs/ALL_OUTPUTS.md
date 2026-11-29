# All outputs - A-star_Debnath.ipynb

Every code cell with its printed output, tables and figures, in notebook order.


# Assignment 3 - Part 1: A\* Search (Route Finding)

| | |
|---|---|
| **Author** | **Manidip Debnath** |
| **University** | Oakland University |
| **Email** | manidipdeb@oakland.edu |
| **Assignment** | Assignment 3: A\*, Minimax Game Play and Monte Carlo Tree Search |
| **Notebook** | Part 1 of 2 - A\* search |
| **Date** | October 5, 2026 (due Monday, October 12, 2026, 11:00 PM) |

---

## Task and graded item

Implement `astar_search` (**10 points**, one line, green banner in Part 2) and use A\* / weighted A\* to solve the four route problems `r1`..`r4` on the 20-city road map.

## Results at a glance

| Problem | Route | A\* optimal cost | A\* expanded | UCS expanded |
|---|---|---|---|---|
| r1 | A -> B | 418 | 5 | 12 |
| r2 | N -> L | 910 | 14 | 18 |
| r3 | E -> T | 805 | 13 | 19 |
| r4 | O -> M | 445 | 8 | 11 |

The heuristic (straight-line distance) is admissible and consistent on this map (verified in Part 7), so A\* returns the optimal cost on every problem. All figures are reproduced by the cells below.

## Requirement checklist

- [x] `astar_search` = `best_first_search` with `f(n) = g(n) + h(n)`
- [x] Provided cells (`Problem`, `Node`, `PriorityQueue`, `best_first_search`, `RouteProblem`, `Map`, map data, igraph plot, `r1`..`r4`, the two original solution cells) kept as supplied
- [x] `r1`..`r4` solved and drawn
- [x] Extra analysis: instrumented search, algorithm comparison, weight sweep, admissibility proof, inadmissible-heuristic experiment, self-tests

## Roadmap of this notebook

| Part | What happens | Why |
|---|---|---|
| 1 | Imports and core classes (`Problem`, `Node`, `PriorityQueue`) | Provided scaffolding |
| 2 | `best_first_search`, **`astar_search`**, `weighted_astar_search` | **Graded part** |
| 3 | `RouteProblem` and `Map` | The problem domain |
| 4 | Build and draw the map (igraph, as provided, plus a labelled matplotlib map) | See what we are solving |
| 5 | Solve `r1`..`r4` | Required deliverable |
| 6 | Instrumented search and algorithm comparison | Shows *why* A\* is good |
| 7 | Admissibility and consistency check | Shows *why* A\* is optimal |
| 8 | Self-tests | Pass/fail check before submitting |

**How to run:** `Runtime -> Run all` (Colab) or `Kernel -> Restart & Run All` (Jupyter). Run top to bottom. The provided map cell runs `!pip install python-igraph`, so internet access is needed the first time.



## Part 1 - Imports and core classes


### Code cell 2
```python
import random, math, sys, heapq
from collections import defaultdict, deque, Counter
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)
```


### `Problem`

Abstract class for a formal search problem. A domain subclasses it and overrides `actions` and `result`.
Defaults: heuristic `h = 0` and every action costs `1`.


### Code cell 4
```python
class Problem(object):
    """The abstract class for a formal problem. A new domain subclasses this,
    overriding `actions` and `results`, and perhaps other methods.

    When you create an instance of a subclass, specify `initial`, and `goal` states
    (or give an `is_goal` method) and perhaps other keyword args for the subclass.

    The default heuristic is 0 and the default action cost is 1 for all states.
    """

    def __init__(self, initial=None, goal=None, **kwds):
        self.__dict__.update(initial=initial, goal=goal, **kwds)

    def actions(self, state):
        raise NotImplementedError

    def result(self, state, action):
        raise NotImplementedError

    def is_goal(self, state):
        return state == self.goal

    def action_cost(self, s, a, s1):
        return 1

    def h(self, node):
        return 0

    def __str__(self):
        return '{}({!r}, {!r})'.format(
            type(self).__name__, self.initial, self.goal)
```


### `Node` and helper functions

A `Node` is one entry in the search tree: a `state`, a `parent` link, the `action` that led here, and `path_cost` = **g(n)**, the cost from the start.
`expand` generates children. `path_actions` / `path_states` walk parent links to rebuild the solution.


### Code cell 6
```python
class Node:
    "A Node in a search tree."
    def __init__(self, state, parent=None, action=None, path_cost=0):
        self.__dict__.update(state=state, parent=parent, action=action, path_cost=path_cost)

    def __lt__(self, other):
        return self.path_cost < other.path_cost

    def __repr__(self):
        return '<{}>'.format(self.state)

    def __len__(self):
        return 0 if self.parent is None else (1 + len(self.parent))

def expand(problem, node):
    "Expand a node, generating the children nodes."
    s = node.state
    for action in problem.actions(s):
        s1 = problem.result(s, action)
        cost = node.path_cost + problem.action_cost(s, action, s1)
        yield Node(s1, node, action, cost)

def path_actions(node):
    "The sequence of actions to get to this node."
    if node.parent is None:
        return []
    return path_actions(node.parent) + [node.action]

failure = Node('failure', path_cost=math.inf) # Indicates an algorithm couldn't find a solution.
cutoff  = Node('cutoff',  path_cost=math.inf) # Indicates iterative deepening search was cut off.

def path_states(node, failure=failure, cutoff=cutoff):
    "The sequence of states to get to this node."
    if node in (cutoff, failure, None):
        return []
    return path_states(node.parent) + [node.state]
```


### `PriorityQueue`

A heap-backed queue that always pops the item with the **smallest** `key(item)`.
Search algorithms differ mainly in which key they use.


### Code cell 8
```python
class PriorityQueue:
    """A queue in which the item with minimum f(item) is always popped first."""
    def __init__(self, items=(), key=lambda x: x):
        self.key = key
        self.items = [] # a heap of (score, item) or (key, value) pairs
        for item in items:
            self.add(item)

    def add(self, item):
        """Add item to the queue."""
        pair = (self.key(item), item)
        heapq.heappush(self.items, pair)

    def pop(self):
        """Pop and return the item with min f(item) value."""
        return heapq.heappop(self.items)[1]

    def top(self):
        return self.items[0][1]

    def __len__(self):
        return len(self.items)
```


## Part 2 - Best-first search, A\*, weighted A\*

**Best-first search** keeps a frontier ordered by an evaluation function `f(n)` and always expands the lowest-`f` node.
Choosing `f` gives different algorithms:

| Algorithm | f(n) | Behaviour |
|---|---|---|
| Uniform-cost (Dijkstra) | `g(n)` | Optimal, but explores blindly in all directions |
| Greedy best-first | `h(n)` | Fast, **not** optimal |
| **A\*** | `g(n) + h(n)` | Optimal if `h` is admissible (and efficient if consistent) |
| Weighted A\* | `g(n) + w * h(n)`, `w > 1` | Faster, bounded sub-optimality (cost <= w x optimal) |

Where `g(n)` is the cost paid so far and `h(n)` is the estimated cost to the goal.


<div style="background:#e6f4ea;border-left:6px solid #1e8e3e;padding:10px 14px;">
<b>ASSIGNMENT BLANK (10 points) - <code>astar_search</code></b><br>
Solution: one line, identical in shape to the last line of <code>weighted_astar_search</code> but without the weight.
</div>


### Code cell 11
```python
def best_first_search(problem, f):
    "Search nodes with minimum f(node) value first."
    node = Node(problem.initial)
    frontier = PriorityQueue([node], key=f)
    reached = {problem.initial: node}
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return node
        for child in expand(problem, node):
            s = child.state
            if s not in reached or child.path_cost < reached[s].path_cost:
                reached[s] = child
                frontier.add(child)
    return failure

def g(node):
    return node.path_cost

def astar_search(problem, h=None):
    """Search nodes with minimum f(n) = g(n) + h(n)."""
    h = h or problem.h
    ############################Write your code here########################################################
    # Hint: only a single line is needed; very similar to the last line of weighted_astar_search (10 points)
    return best_first_search(problem, f=lambda n: g(n) + h(n))
    ############################End code####################################################################

def weighted_astar_search(problem, h=None, weight=1.4):
    """Search nodes with minimum f(n) = g(n) + weight * h(n)."""
    h = h or problem.h
    return best_first_search(problem, f=lambda n: g(n) + weight * h(n))
```


**Why this one line is enough:** `best_first_search` already does the hard work (frontier, `reached` table, re-opening a state when a cheaper path to it is found).
A\* only supplies the priority `f(n) = g(n) + h(n)`. The `lambda` captures `h`, so you can also pass your own heuristic: `astar_search(problem, h=my_h)`.


## Part 3 - Problem domain: route finding

In a `RouteProblem`, a **state** is a city name (e.g. `'A'`), and an **action** is the neighbour city to drive to.
Link costs come from the `Map`. The default heuristic is the **straight-line (Euclidean) distance** to the goal, which can never exceed the real road distance, so it is admissible.


### Code cell 14
```python
class RouteProblem(Problem):
    """A problem to find a route between locations on a `Map`.
    Create a problem with RouteProblem(start, goal, map=Map(...)}).
    States are the vertexes in the Map graph; actions are destination states."""

    def actions(self, state):
        """The places neighboring `state`."""
        return self.map.neighbors[state]

    def result(self, state, action):
        """Go to the `action` place, if the map says that is possible."""
        return action if action in self.map.neighbors[state] else state

    def action_cost(self, s, action, s1):
        """The distance (cost) to go from s to s1."""
        return self.map.distances[s, s1]

    def h(self, node):
        "Straight-line distance between state and the goal."
        locs = self.map.locations
        return straight_line_distance(locs[node.state], locs[self.goal])

def straight_line_distance(A, B):
    "Straight-line distance between two points."
    return sum(abs(a - b)**2 for (a, b) in zip(A, B)) ** 0.5
```


### Code cell 15
```python
class Map:
    """A map of places in a 2D world: a graph with vertexes and links between them. 
    In `Map(links, locations)`, `links` can be either [(v1, v2)...] pairs, 
    or a {(v1, v2): distance...} dict. Optional `locations` can be {v1: (x, y)} 
    If `directed=False` then for every (v1, v2) link, we add a (v2, v1) link."""

    def __init__(self, links, locations=None, directed=False):
        if not hasattr(links, 'items'): # Distances are 1 by default
            links = {link: 1 for link in links}
        if not directed:
            for (v1, v2) in list(links):
                links[v2, v1] = links[v1, v2]
        self.distances = links
        self.neighbors = multimap(links)
        self.locations = locations or defaultdict(lambda: (0, 0))

def multimap(pairs) -> dict:
    "Given (key, val) pairs, make a dict of {key: [val,...]}."
    result = defaultdict(list)
    for key, val in pairs:
        result[key].append(val)
    return result
```


> **Note on `Map` (kept exactly as provided).** `Map.__init__` adds the reverse link `(v2, v1)` **into the dictionary that is passed in**, so after `romania = Map(edges, vertices)` the global `edges` contains both directions. That is why the provided cost cells can write `edges[(a, b)]` for either direction of a road. Because of this side effect, the map-drawing code below removes duplicate directions before drawing.


## Part 4 - Build and draw the map

20 cities with (x, y) coordinates and 23 weighted roads.


### Code cell 18
```python
# Some specific RouteProblems

vertices = {'A': ( 76, 497), 'B': (400, 327), 'C': (246, 285), 'D': (160, 296), 'E': (558, 294), 
     'F': (285, 460), 'G': (368, 257), 'H': (548, 355), 'I': (488, 535), 'L': (162, 379),
     'M': (160, 343), 'N': (407, 561), 'O': (117, 580), 'P': (311, 372), 'R': (227, 412),
     'S': (187, 463), 'T': ( 83, 414), 'U': (471, 363), 'V': (535, 473), 'Z': (92, 539)}

edges = {('O', 'Z'):  71, ('O', 'S'): 151, ('A', 'Z'): 75, ('A', 'S'): 140, ('A', 'T'): 118, 
     ('L', 'T'): 111, ('L', 'M'):  70, ('D', 'M'): 75, ('C', 'D'): 120, ('C', 'R'): 146, 
     ('C', 'P'): 138, ('R', 'S'):  80, ('F', 'S'): 99, ('B', 'F'): 211, ('B', 'P'): 101, 
     ('B', 'G'):  90, ('B', 'U'):  85, ('H', 'U'): 98, ('E', 'H'):  86, ('U', 'V'): 142, 
     ('I', 'V'):  92, ('I', 'N'):  87, ('P', 'R'): 97}

vertex_names = sorted(vertices)
edge_names = sorted(edges)

!pip install python-igraph

import igraph
graph = igraph.Graph()
graph.add_vertices(len(vertices), attributes={'name': vertex_names, 'location': [vertices[v] for v in vertex_names]})
graph.add_edges(edge_names, attributes={'distance': [edges[e] for e in edge_names]})
```

**Output (stdout):**
```
Collecting python-igraph
  Downloading python_igraph-1.0.0-py3-none-any.whl.metadata (3.1 kB)
Requirement already satisfied: igraph==1.0.0 in C:\Users\manid\AppData\Local\Programs\Python\Python313\Lib\site-packages (from python-igraph) (1.0.0)
Requirement already satisfied: texttable>=1.6.2 in C:\Users\manid\AppData\Local\Programs\Python\Python313\Lib\site-packages (from igraph==1.0.0->python-igraph) (1.7.0)
Downloading python_igraph-1.0.0-py3-none-any.whl (9.2 kB)
Installing collected packages: python-igraph
Successfully installed python-igraph-1.0.0

```


### Code cell 19
```python
import matplotlib.pyplot as plt
visual_style = {}
visual_style["layout"] = igraph.Layout(graph.vs['location'])
visual_style["vertex_size"] = 20
visual_style["vertex_label"] = graph.vs["name"]
visual_style["bbox"] = (300, 300)
visual_style["margin"] = 20
fig, ax = plt.subplots(figsize=(16, 9))
igraph.plot(graph, target=ax, **visual_style)
plt.show()
```

**Figure:**

![](figures/cell_19_fig_0.png)


### Code cell 20
```python
print(len(vertices), "cities,", len(set(frozenset(e) for e in edges)), "roads")
```

**Output (stdout):**
```
20 cities, 23 roads

```


### Code cell 21
```python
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
```

**Figure:**

![](figures/cell_21_fig_0.png)


## Part 5 - Solve `r1`, `r2`, `r3`, `r4` (required deliverable)

The task statement says: *"Use A\* or weighted A\* to find the best solutions to r1, r2, r3, r4."*
The original notebook only had cells for `r1` and `r3`; we solve **all four**.


### Code cell 23
```python
romania = Map(edges, vertices)
r1 = RouteProblem('A', 'B', map=romania)
r2 = RouteProblem('N', 'L', map=romania)
r3 = RouteProblem('E', 'T', map=romania)
r4 = RouteProblem('O', 'M', map=romania)
```


### Code cell 24
```python
problems = {"r1": r1, "r2": r2, "r3": r3, "r4": r4}
```


### Code cell 25
```python
def solution_report(node, problem=None):
    """Return (path, per-edge costs, total cost) for a solution node."""
    states = path_states(node)
    costs = [edges[(states[i - 1], states[i])] for i in range(1, len(states))]
    return states, costs, sum(costs)
```


### Code cell 26
```python
solution = path_states(astar_search(r1))
cost = [edges[(solution[i-1], solution[i])] for i in range(1, len(solution))]
print(solution)
print(cost)
print(sum(cost))
```

**Output (stdout):**
```
['A', 'S', 'R', 'P', 'B']
[140, 80, 97, 101]
418

```


### Code cell 27
```python
solution = path_states(weighted_astar_search(r3, weight=2))
cost = [edges[(solution[i-1], solution[i])] for i in range(1, len(solution))]
print(solution)
print(cost)
print(sum(cost))
```

**Output (stdout):**
```
['E', 'H', 'U', 'B', 'P', 'R', 'S', 'A', 'T']
[86, 98, 85, 101, 97, 80, 140, 118]
805

```


### All four problems with A\* (optimal)


### Code cell 29
```python
for name, prob in problems.items():
    states, costs, total = solution_report(astar_search(prob))
    print(f"{name}: {prob.initial} -> {prob.goal}")
    print("   path :", " -> ".join(states))
    print("   edges:", costs)
    print("   total:", total, "\n")
```

**Output (stdout):**
```
r1: A -> B
   path : A -> S -> R -> P -> B
   edges: [140, 80, 97, 101]
   total: 418 

r2: N -> L
   path : N -> I -> V -> U -> B -> P -> C -> D -> M -> L
   edges: [87, 92, 142, 85, 101, 138, 120, 75, 70]
   total: 910 

r3: E -> T
   path : E -> H -> U -> B -> P -> R -> S -> A -> T
   edges: [86, 98, 85, 101, 97, 80, 140, 118]
   total: 805 

r4: O -> M
   path : O -> Z -> A -> T -> L -> M
   edges: [71, 75, 118, 111, 70]
   total: 445 


```


### Draw the A\* routes


### Code cell 31
```python
fig, axes = plt.subplots(2, 2, figsize=(18, 13))
for ax, (name, prob) in zip(axes.ravel(), problems.items()):
    states, costs, total = solution_report(astar_search(prob))
    plot_map(states, title=f"{name}: {prob.initial} -> {prob.goal}   (A*, cost = {total})", ax=ax, show_costs=False)
plt.tight_layout()
plt.show()
```

**Figure:**

![](figures/cell_31_fig_0.png)


## Part 6 - Advanced: how much work does each algorithm do?

To compare algorithms fairly we need counters. `best_first_search_stats` is the same algorithm as `best_first_search`, but it also returns:

* **expanded** - nodes popped from the frontier and expanded (the main cost measure),
* **generated** - child nodes created,
* **max frontier** - peak frontier size (a proxy for memory).

We then run six algorithms on all four problems:

| Name | f(n) |
|---|---|
| UCS | g |
| Greedy | h |
| **A\*** | g + h |
| WA\* w=1.4 | g + 1.4 h |
| WA\* w=2 | g + 2 h |
| WA\* w=5 | g + 5 h |


### Code cell 33
```python
def best_first_search_stats(problem, f):
    """Same as best_first_search, but also returns search statistics."""
    node = Node(problem.initial)
    frontier = PriorityQueue([node], key=f)
    reached = {problem.initial: node}
    expanded, generated, max_frontier = 0, 1, 1
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return node, dict(expanded=expanded, generated=generated, max_frontier=max_frontier)
        expanded += 1
        for child in expand(problem, node):
            generated += 1
            s = child.state
            if s not in reached or child.path_cost < reached[s].path_cost:
                reached[s] = child
                frontier.add(child)
        max_frontier = max(max_frontier, len(frontier))
    return failure, dict(expanded=expanded, generated=generated, max_frontier=max_frontier)

ALGORITHMS = {
    "UCS":         lambda p: (lambda n: g(n)),
    "Greedy":      lambda p: (lambda n: p.h(n)),
    "A*":          lambda p: (lambda n: g(n) + p.h(n)),
    "WA* w=1.4":   lambda p: (lambda n: g(n) + 1.4 * p.h(n)),
    "WA* w=2":     lambda p: (lambda n: g(n) + 2.0 * p.h(n)),
    "WA* w=5":     lambda p: (lambda n: g(n) + 5.0 * p.h(n)),
}

rows = []
for pname, prob in problems.items():
    optimal = solution_report(astar_search(prob))[2]
    for aname, make_f in ALGORITHMS.items():
        node, st = best_first_search_stats(prob, make_f(prob))
        states, costs, total = solution_report(node)
        rows.append(dict(problem=pname, algorithm=aname, cost=total,
                         optimal=(total == optimal), subopt_ratio=round(total / optimal, 3),
                         hops=len(states) - 1, **st))

results = pd.DataFrame(rows)
results
```

**Result:**
```
   problem  algorithm  cost  optimal  subopt_ratio  hops  expanded  generated  max_frontier
0       r1        UCS   418     True         1.000     4        12         31             4
1       r1     Greedy   450    False         1.077     3         3         10             5
2       r1         A*   418     True         1.000     4         5         16             6
3       r1  WA* w=1.4   450    False         1.077     3         3         10             5
4       r1    WA* w=2   450    False         1.077     3         3         10             5
5       r1    WA* w=5   450    False         1.077     3         3         10             5
6       r2        UCS   910     True         1.000     9        18         43             4
7       r2     Greedy  1207    False         1.326    11        11         29             6
8       r2         A*   910     True         1.000     9        14         35             5
9       r2  WA* w=1.4   910     True         1.000     9        13         33             6
10      r2    WA* w=2   910     True         1.000     9        12         32             6
11      r2    WA* w=5   910     True         1.000     9        11         30             6
12      r3        UCS   805     True         1.000     8        19         45             4
13      r3     Greedy   837    False         1.040     7         7         20             7
14      r3         A*   805     True         1.000     8        13         34             6
15      r3  WA* w=1.4   805     True         1.000     8        10         29             6
16      r3    WA* w=2   805     True         1.000     8         8         24             7
17      r3    WA* w=5   837    False         1.040     7         7         20             7
18      r4        UCS   445     True         1.000     5        11         31             5
19      r4     Greedy   572    False         1.285     5         5         15             5
20      r4         A*   445     True         1.000     5         8         21             5
21      r4  WA* w=1.4   445     True         1.000     5         7         19             5
22      r4    WA* w=2   445     True         1.000     5         7         19             5
23      r4    WA* w=5   572    False         1.285     5         5         15             5
```


### Reading the table

* `optimal` / `subopt_ratio`: UCS and A\* must always be optimal (ratio 1.0). Greedy and large-weight WA\* may not be.
* `expanded`: A\* expands no more nodes than UCS (here strictly fewer on all four problems), because the heuristic points the search toward the goal.
* Weighted A\* guarantees `cost <= w x optimal`; in practice the loss is usually much smaller.


### Code cell 35
```python
pivot_cost = results.pivot(index="algorithm", columns="problem", values="cost").loc[list(ALGORITHMS)]
pivot_exp  = results.pivot(index="algorithm", columns="problem", values="expanded").loc[list(ALGORITHMS)]

print("Solution cost (lower is better; A* and UCS are optimal):")
display(pivot_cost)
print("\nNodes expanded (lower is cheaper):")
display(pivot_exp)
```

**Output (stdout):**
```
Solution cost (lower is better; A* and UCS are optimal):

```

**Result:**
```
problem     r1    r2   r3   r4
algorithm                     
UCS        418   910  805  445
Greedy     450  1207  837  572
A*         418   910  805  445
WA* w=1.4  450   910  805  445
WA* w=2    450   910  805  445
WA* w=5    450   910  837  572
```

**Output (stdout):**
```

Nodes expanded (lower is cheaper):

```

**Result:**
```
problem    r1  r2  r3  r4
algorithm                
UCS        12  18  19  11
Greedy      3  11   7   5
A*          5  14  13   8
WA* w=1.4   3  13  10   7
WA* w=2     3  12   8   7
WA* w=5     3  11   7   5
```


### Code cell 36
```python
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
pivot_exp.plot(kind="bar", ax=axes[0], rot=20)
axes[0].set_title("Nodes expanded per algorithm")
axes[0].set_ylabel("expanded nodes")
pivot_cost.plot(kind="bar", ax=axes[1], rot=20)
axes[1].set_title("Solution cost per algorithm")
axes[1].set_ylabel("path cost")
plt.tight_layout()
plt.show()
```

**Figure:**

![](figures/cell_36_fig_0.png)


### Cost vs. effort trade-off: sweeping the weight

Weighted A\* trades optimality for speed. Below we sweep `w` from 0 (which is UCS) through 1 (plain A\*) up to 8 on every problem and plot both effects.
As `w` grows large the search approaches Greedy best-first.


### Code cell 38
```python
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
```

**Figure:**

![](figures/cell_38_fig_0.png)


### Which nodes does each algorithm touch?

Highlighting only the **path** hides the real difference. Here we re-run the search and record every city that was *expanded*, to see how A\* focuses on the goal while UCS spreads out in every direction.


### Code cell 40
```python
def expanded_states(problem, f):
    """Return the list of states in the order they were expanded."""
    node = Node(problem.initial)
    frontier = PriorityQueue([node], key=f)
    reached = {problem.initial: node}
    order = []
    while frontier:
        node = frontier.pop()
        if problem.is_goal(node.state):
            return order, node
        order.append(node.state)
        for child in expand(problem, node):
            s = child.state
            if s not in reached or child.path_cost < reached[s].path_cost:
                reached[s] = child
                frontier.add(child)
    return order, failure

def plot_expansion(problem, f, title, ax):
    order, goal_node = expanded_states(problem, f)
    path = path_states(goal_node)
    plot_map(path, title=f"{title}\nexpanded {len(order)} nodes", ax=ax, show_costs=False)
    for i, s in enumerate(order, 1):
        x, y = vertices[s]
        ax.text(x + 14, y - 16, str(i), fontsize=9, color="#7b1fa2", fontweight="bold", zorder=6)

prob = r3   # try r1, r2, r4 too
fig, axes = plt.subplots(1, 2, figsize=(18, 8))
plot_expansion(prob, lambda n: g(n),                "UCS (no heuristic)", axes[0])
plot_expansion(prob, lambda n: g(n) + prob.h(n),    "A* (straight-line heuristic)", axes[1])
plt.suptitle(f"Expansion order on {prob.initial} -> {prob.goal}  (purple numbers = order expanded)", fontsize=14)
plt.tight_layout()
plt.show()
```

**Figure:**

![](figures/cell_40_fig_0.png)


## Part 7 - Advanced: why is A\* optimal here? Check the heuristic

A\* with graph search returns an optimal solution when the heuristic is

* **Admissible:** `h(n) <= h*(n)` for every `n`, where `h*(n)` is the true cheapest cost from `n` to the goal. The heuristic never *over*-estimates.
* **Consistent (monotone):** `h(n) <= c(n, n') + h(n')` for every edge `n -> n'`. This is the triangle inequality and implies admissibility. With a consistent `h`, the first time A\* pops a state, it already has the optimal `g` for it.

Our heuristic is the straight-line distance. The code below **verifies** both properties on this map instead of just claiming them:
`h*` is obtained exactly by running Dijkstra from every goal.


### Code cell 42
```python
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
```

**Output (stdout):**
```
Admissibility violations: 0 []
Consistency violations  : 0 []

```


### Code cell 43
```python
# How good is the heuristic? Compare h(start) with the true optimal cost for the four problems.
rows = []
for pname, prob in problems.items():
    true_cost = dijkstra_all(prob.goal)[prob.initial]
    h0 = prob.h(Node(prob.initial))
    rows.append(dict(problem=pname, start=prob.initial, goal=prob.goal,
                     h_start=round(h0, 1), true_cost=true_cost, h_over_true=round(h0 / true_cost, 3)))
pd.DataFrame(rows)
```

**Result:**
```
  problem start goal  h_start  true_cost  h_over_true
0      r1     A    B    365.9        418        0.875
1      r2     N    L    305.2        910        0.335
2      r3     E    T    489.9        805        0.609
3      r4     O    M    240.9        445        0.541
```


**Interpretation.** If both violation counts are `0`, the straight-line heuristic is admissible and consistent on this map, so A\* is guaranteed to return optimal paths and never needs to re-open a state.
`h_over_true` close to 1 means a *tight* heuristic: the closer to 1, the fewer nodes A\* needs to expand.


### What happens with a bad (inadmissible) heuristic?

Scale the straight-line heuristic by a factor `k`. For `k <= 1` it is still an under-estimate. For `k > 1` it can over-estimate, and plain A\* with `h = k * h` behaves exactly like weighted A\* with `w = k`, so optimality is no longer guaranteed. We can *see* that optimality is really a property of `h`, by passing a custom heuristic to `astar_search` through its `h=` argument:


### Code cell 46
```python
def make_scaled_h(prob, k):
    return lambda n: k * prob.h(n)

rows = []
for pname, prob in problems.items():
    opt = dijkstra_all(prob.goal)[prob.initial]
    for k in [0, 0.5, 1, 2, 3, 5]:
        total = solution_report(astar_search(prob, h=make_scaled_h(prob, k)))[2]
        rows.append(dict(problem=pname, scale_k=k, admissible=(k <= 1), cost=total, optimal=(total == opt)))
pd.DataFrame(rows).pivot(index="scale_k", columns="problem", values="optimal")
```

**Result:**
```
problem     r1    r2     r3     r4
scale_k                           
0.0       True  True   True   True
0.5       True  True   True   True
1.0       True  True   True   True
2.0      False  True   True   True
3.0      False  True   True  False
5.0      False  True  False  False
```


`scale_k <= 1` keeps the heuristic admissible (an under-estimate), so the result is always optimal (`True`).
For `scale_k > 1` the heuristic can over-estimate and A\* may return a non-optimal route (`False` on some problems).


## Part 8 - Self-tests 

These checks fail loudly if something is wrong:

1. `astar_search` returns the same cost as exact Dijkstra on every problem (optimality).
2. The `r1` result matches the reference output of the provided notebook: path `A S R P B`, cost **418**.
3. The `r3` weighted A\* (`weight=2`) result matches the reference: cost **805**.
4. A\* expands no more nodes than UCS on these four problems (true on this map; it is not a theorem for arbitrary tie-breaking).


### Code cell 49
```python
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
```

**Output (stdout):**
```
OK 1: A* is optimal on r1..r4
OK 2: r1 = ['A', 'S', 'R', 'P', 'B'] cost 418
OK 3: r3 weighted A* (w=2) cost 805 ['E', 'H', 'U', 'B', 'P', 'R', 'S', 'A', 'T']
OK 4: A* expands <= UCS on r1..r4

All checks passed. astar_search is correct.

```


## Final summary table

The numbers you can quote in your report.


### Code cell 51
```python
summary = []
for pname, prob in problems.items():
    node, st = best_first_search_stats(prob, lambda n, p=prob: g(n) + p.h(n))
    states, costs, total = solution_report(node)
    summary.append(dict(problem=pname, start=prob.initial, goal=prob.goal,
                        optimal_cost=total, route=" -> ".join(states), expanded=st["expanded"]))
pd.DataFrame(summary)
```

**Result:**
```
  problem start goal  optimal_cost                                           route  expanded
0      r1     A    B           418                           A -> S -> R -> P -> B         5
1      r2     N    L           910  N -> I -> V -> U -> B -> P -> C -> D -> M -> L        14
2      r3     E    T           805       E -> H -> U -> B -> P -> R -> S -> A -> T        13
3      r4     O    M           445                      O -> Z -> A -> T -> L -> M         8
```


## Submission checklist

- [ ] `astar_search` contains `return best_first_search(problem, f=lambda n: g(n) + h(n))`
- [ ] Notebook was run top-to-bottom with **no errors** and all outputs are visible
- [ ] Part 5 shows results for `r1`, `r2`, `r3`, `r4`
- [ ] Part 8 prints **"All checks passed"**
- [ ] File saved/downloaded **after** running (File -> Download -> `.ipynb`) so outputs are included
- [ ] Submit before **Monday, October 12, 2026, 11:00 PM**

## Concepts to be ready to explain

1. **Why `f = g + h`?** `g` is the cost already paid, `h` estimates the rest. `f` is the estimated total cost of the best solution through this node.
2. **Why admissible means optimal.** If `h` never over-estimates, a node on an optimal path always has `f` <= optimal cost, so no suboptimal goal can be popped before it.
3. **Role of `reached`.** It stores the best known path to each state, and a state is re-added only if a cheaper path is found.
4. **Weighted A\*.** Inflating `h` by `w` makes the search greedier and faster, with cost at most `w x optimal`.
5. **When does A\* degrade?** With `h = 0` it is exactly UCS/Dijkstra. With a perfect `h` it expands only nodes on the optimal path.

---

**Prepared by Manidip Debnath, Oakland University (manidipdeb@oakland.edu) - Assignment 3, Part 1.**

