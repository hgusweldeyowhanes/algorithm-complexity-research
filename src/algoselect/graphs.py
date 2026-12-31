"""Synthetic graph families (undirected & directed) and edge-list loader."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class GraphInstance:
    graph_id: str
    family: str
    seed: int
    n: int
    adj: list[list[tuple[int, float]]]
    edges: list[tuple[int, int, float]]
    unweighted: bool = False
    directed: bool = False
    weight_bound: int | None = None
    notes: str = ""
    meta: dict[str, float | str] = field(default_factory=dict)

    @property
    def m_directed(self) -> int:
        return len(self.edges)

    @property
    def m_undirected(self) -> int:
        return len(self.edges) if self.directed else len(self.edges) // 2

    @property
    def edge_count(self) -> int:
        return len(self.edges) if self.directed else len(self.edges) // 2


def _compute_weight_bound(weights: list[float]) -> int | None:
    if not weights:
        return 0
    if all(float(w).is_integer() for w in weights):
        return int(max(weights))
    return None


def _finalize(
    n: int,
    undirected: dict[tuple[int, int], float],
    *,
    graph_id: str,
    family: str,
    seed: int,
    unweighted: bool,
) -> GraphInstance:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    edges: list[tuple[int, int, float]] = []
    weights: list[float] = []
    for (u, v), weight in undirected.items():
        adj[u].append((v, weight))
        adj[v].append((u, weight))
        edges.append((u, v, weight))
        edges.append((v, u, weight))
        weights.append(weight)
    return GraphInstance(
        graph_id=graph_id,
        family=family,
        seed=seed,
        n=n,
        adj=adj,
        edges=edges,
        unweighted=unweighted,
        directed=False,
        weight_bound=_compute_weight_bound(weights),
    )


def _finalize_directed(
    n: int,
    directed_edges: dict[tuple[int, int], float],
    *,
    graph_id: str,
    family: str,
    seed: int,
    unweighted: bool = False,
    notes: str = "",
) -> GraphInstance:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    edges: list[tuple[int, int, float]] = []
    weights: list[float] = []
    for (u, v), weight in directed_edges.items():
        adj[u].append((v, weight))
        edges.append((u, v, weight))
        weights.append(weight)
    return GraphInstance(
        graph_id=graph_id,
        family=family,
        seed=seed,
        n=n,
        adj=adj,
        edges=edges,
        unweighted=unweighted,
        directed=True,
        weight_bound=_compute_weight_bound(weights),
        notes=notes,
    )


def _add(edges: dict[tuple[int, int], float], u: int, v: int, weight: float) -> None:
    if u == v:
        return
    a, b = (u, v) if u < v else (v, u)
    edges[(a, b)] = weight


def erdos_renyi(n: int, average_degree: float, *, seed: int, weight_hi: int = 10, unweighted: bool = False) -> GraphInstance:
    rng = random.Random(seed)
    p = 0.0 if n <= 1 else min(1.0, average_degree / (n - 1))
    edges: dict[tuple[int, int], float] = {}
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() <= p:
                w = 1 if unweighted else rng.randint(1, weight_hi)
                _add(edges, u, v, w)
    return _finalize(
        n, edges, graph_id=f"er-{n}-{average_degree}-{seed}-{int(unweighted)}",
        family="erdos_renyi", seed=seed, unweighted=unweighted,
    )


def barabasi_albert(n: int, average_degree: float, *, seed: int, weight_hi: int = 10) -> GraphInstance:
    rng = random.Random(seed)
    m = max(1, int(average_degree // 2))
    m = min(m, max(1, n - 1))
    edges: dict[tuple[int, int], float] = {}
    for u in range(m + 1):
        for v in range(u + 1, m + 1):
            _add(edges, u, v, rng.randint(1, weight_hi))
    degree_ends: list[int] = []
    for u, v in list(edges):
        degree_ends.append(u)
        degree_ends.append(v)
    for new in range(m + 1, n):
        chosen: set[int] = set()
        while len(chosen) < min(m, new):
            chosen.add(degree_ends[rng.randrange(len(degree_ends))] if degree_ends else rng.randrange(new))
        for v in chosen:
            _add(edges, new, v, rng.randint(1, weight_hi))
            degree_ends.append(new)
            degree_ends.append(v)
    return _finalize(n, edges, graph_id=f"ba-{n}-{m}-{seed}", family="barabasi_albert", seed=seed, unweighted=False)


def watts_strogatz(n: int, average_degree: float, *, seed: int, rewire: float = 0.1, weight_hi: int = 10) -> GraphInstance:
    rng = random.Random(seed)
    k = int(average_degree)
    if k % 2:
        k -= 1
    k = max(2, min(k, n - 1 if (n - 1) % 2 == 0 else n - 2))
    edges: dict[tuple[int, int], float] = {}
    for u in range(n):
        for step in range(1, k // 2 + 1):
            v = (u + step) % n
            weight = rng.randint(1, weight_hi)
            if rng.random() < rewire:
                placed = False
                for _try in range(16):
                    dest = rng.randrange(n)
                    key = (u, dest) if u < dest else (dest, u)
                    if dest != u and key not in edges:
                        _add(edges, u, dest, weight)
                        placed = True
                        break
                if not placed:
                    _add(edges, u, v, weight)
            else:
                _add(edges, u, v, weight)
    return _finalize(n, edges, graph_id=f"ws-{n}-{k}-{seed}", family="watts_strogatz", seed=seed, unweighted=False)


def random_geometric(n: int, average_degree: float, *, seed: int, weight_hi: int = 10) -> GraphInstance:
    rng = random.Random(seed)
    points = [(rng.random(), rng.random()) for _ in range(n)]
    radius = math.sqrt(max(average_degree, 1.0) / (math.pi * max(n, 1)))
    radius = min(0.75, max(radius, 0.05))
    edges: dict[tuple[int, int], float] = {}
    for u in range(n):
        for v in range(u + 1, n):
            dx = points[u][0] - points[v][0]
            dy = points[u][1] - points[v][1]
            if dx * dx + dy * dy <= radius * radius:
                _add(edges, u, v, rng.randint(1, weight_hi))
    return _finalize(n, edges, graph_id=f"geo-{n}-{average_degree}-{seed}", family="geometric", seed=seed, unweighted=False)


def grid_graph(n: int, *, seed: int, weight_hi: int = 10) -> GraphInstance:
    rng = random.Random(seed)
    side = max(1, math.ceil(math.sqrt(n)))
    edges: dict[tuple[int, int], float] = {}
    for i in range(n):
        row, col = divmod(i, side)
        right = i + 1
        if col + 1 < side and right < n and right // side == row:
            _add(edges, i, right, rng.randint(1, weight_hi))
        down = i + side
        if down < n:
            _add(edges, i, down, rng.randint(1, weight_hi))
    return _finalize(n, edges, graph_id=f"grid-{n}-{seed}", family="grid", seed=seed, unweighted=False)


def directed_dag(
    n: int,
    average_degree: float,
    *,
    seed: int,
    weight_lo: int = -5,
    weight_hi: int = 15,
) -> GraphInstance:
    """Directed acyclic graph (u < v) allowing negative edges with zero cycles."""
    rng = random.Random(seed)
    p = 0.0 if n <= 1 else min(1.0, average_degree / max(1, n - 1) * 2.0)
    edges: dict[tuple[int, int], float] = {}
    for u in range(n):
        for v in range(u + 1, n):
            if rng.random() <= p:
                edges[(u, v)] = rng.randint(weight_lo, weight_hi)
    # Ensure at least one negative edge when weight_lo < 0 and n >= 2
    if weight_lo < 0 and n >= 2 and not any(w < 0 for w in edges.values()):
        edges[(0, 1)] = weight_lo
    return _finalize_directed(
        n,
        edges,
        graph_id=f"dag-{n}-{average_degree}-{seed}",
        family="directed_dag",
        seed=seed,
        notes="directed acyclic graph with negative edges",
    )


def directed_potential(
    n: int,
    average_degree: float,
    *,
    seed: int,
    potential_span: int = 10,
    weight_hi: int = 15,
) -> GraphInstance:
    """Directed cyclic graph with negative edges guaranteed cycle-free via vertex potentials."""
    rng = random.Random(seed)
    phi = [rng.randint(0, potential_span) for _ in range(n)]
    p = 0.0 if n <= 1 else min(1.0, average_degree / max(1, n - 1))
    edges: dict[tuple[int, int], float] = {}
    for u in range(n):
        for v in range(n):
            if u != v and rng.random() <= p:
                base_pos = rng.randint(1, weight_hi)
                # w(u, v) = base_pos + phi[v] - phi[u] => any cycle sums to sum(base_pos) > 0
                edges[(u, v)] = base_pos + phi[v] - phi[u]
    return _finalize_directed(
        n,
        edges,
        graph_id=f"dirpot-{n}-{average_degree}-{seed}",
        family="directed_potential",
        seed=seed,
        notes="potential-reweighted directed graph (negative edges, no negative cycles)",
    )


def _parse_weight(token: str) -> int | float:
    val = float(token)
    if val.is_integer():
        return int(val)
    return val


def load_edge_list(path: str, *, graph_id: str = "edge-list", directed: bool = False) -> GraphInstance:
    """Edge list: `u v [w]` per line. Nodes are renumbered to 0..n-1."""
    raw: list[tuple[int, int, int | float]] = []
    ids: set[int] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            u, v = int(parts[0]), int(parts[1])
            w: int | float = _parse_weight(parts[2]) if len(parts) > 2 else 1
            raw.append((u, v, w))
            ids.add(u)
            ids.add(v)
    if not ids:
        return _finalize(0, {}, graph_id=graph_id, family="edge_list", seed=0, unweighted=True)
    mapping = {old: i for i, old in enumerate(sorted(ids))}
    if directed:
        dir_edges: dict[tuple[int, int], float] = {}
        for u, v, w in raw:
            if u != v:
                dir_edges[(mapping[u], mapping[v])] = w
        graph = _finalize_directed(
            len(mapping),
            dir_edges,
            graph_id=graph_id,
            family="edge_list",
            seed=0,
            unweighted=all(w == 1 for w in dir_edges.values()),
            notes=path,
        )
    else:
        edges: dict[tuple[int, int], float] = {}
        for u, v, w in raw:
            _add(edges, mapping[u], mapping[v], w)
        graph = _finalize(
            len(mapping), edges, graph_id=graph_id, family="edge_list", seed=0,
            unweighted=all(w == 1 for w in edges.values()),
        )
        graph.notes = path
    graph.meta["source"] = path
    return graph


def query_source(graph: GraphInstance) -> int:
    """Stable source vertex that is not always node 0."""
    if graph.n <= 1:
        return 0
    if graph.directed and graph.family == "directed_dag":
        return 0
    return (graph.seed * 17 + graph.n) % graph.n


def with_isolates(graph: GraphInstance, extra: int = 6) -> GraphInstance:
    """Append isolated vertices so the source can sit outside the giant component."""
    n = graph.n + extra
    adj = [list(nbrs) for nbrs in graph.adj] + [[] for _ in range(extra)]
    return GraphInstance(
        graph_id=f"{graph.graph_id}-iso",
        family=graph.family,
        seed=graph.seed,
        n=n,
        adj=adj,
        edges=list(graph.edges),
        unweighted=graph.unweighted,
        directed=graph.directed,
        weight_bound=graph.weight_bound,
        notes="isolated vertices appended",
    )


def with_zero_one_weights(graph: GraphInstance, *, seed: int, zero_prob: float = 0.35) -> GraphInstance:
    """Rewrite undirected weights to {0, 1} so 0-1 BFS is feasible."""
    rng = random.Random(seed)
    undirected: dict[tuple[int, int], float] = {}
    for u, v, _weight in graph.edges[::2]:
        key = (u, v) if u < v else (v, u)
        undirected[key] = 0 if rng.random() < zero_prob else 1
    rewritten = _finalize(
        graph.n,
        undirected,
        graph_id=f"{graph.graph_id}-01",
        family=graph.family,
        seed=seed,
        unweighted=False,
    )
    rewritten.notes = "weights rewritten to {0, 1}"
    return rewritten


def portfolio(*, seed: int = 1, scale: str = "standard") -> list[GraphInstance]:
    """Graph portfolio sized so algorithms diverge: sparse, dense, low-C, 0-1, directed negative, unweighted."""
    graphs: list[GraphInstance] = []
    # Sparse / mid weight — heap often wins.
    for n in (80, 200, 400, 640):
        for degree in (4, 8):
            graphs.append(erdos_renyi(n, degree, seed=seed, weight_hi=50))
            graphs.append(barabasi_albert(n, degree, seed=seed, weight_hi=50))
            graphs.append(watts_strogatz(n, degree, seed=seed, weight_hi=50))
            graphs.append(random_geometric(n, degree, seed=seed, weight_hi=50))
        graphs.append(grid_graph(81 if n == 80 else n, seed=seed, weight_hi=50))
    # Larger sparse band so size-shift and timeouts can be observed locally.
    for n in (800,):
        graphs.append(erdos_renyi(n, 4, seed=seed + 21, weight_hi=40))
        graphs.append(barabasi_albert(n, 4, seed=seed + 21, weight_hi=40))
        graphs.append(grid_graph(n, seed=seed + 21, weight_hi=40))
    # Dial-friendly: tiny integer bound, sparse, larger n (circular buckets O(E+VC)).
    for n in (120, 250, 500):
        graphs.append(erdos_renyi(n, 3, seed=seed + 7, weight_hi=1))
        graphs.append(erdos_renyi(n, 4, seed=seed + 8, weight_hi=2))
        graphs.append(barabasi_albert(n, 3, seed=seed + 7, weight_hi=1))
        graphs.append(grid_graph(n, seed=seed + 7, weight_hi=1))
    # 0-1 weights — deque BFS should beat heap Dijkstra.
    for n in (80, 200, 400):
        graphs.append(with_zero_one_weights(erdos_renyi(n, 4, seed=seed + 31, weight_hi=1), seed=seed + 31))
        graphs.append(with_zero_one_weights(barabasi_albert(n, 4, seed=seed + 32, weight_hi=1), seed=seed + 32))
        graphs.append(with_zero_one_weights(grid_graph(n if n != 80 else 81, seed=seed + 33, weight_hi=1), seed=seed + 33))
    # Directed negative-weight graphs (only Bellman-Ford / SPFA are feasible).
    for n in (80, 180, 320):
        graphs.append(directed_dag(n, 4, seed=seed + 41, weight_lo=-5, weight_hi=15))
        graphs.append(directed_potential(n, 4, seed=seed + 42, potential_span=8, weight_hi=15))
    # Unweighted — BFS should beat heap Dijkstra.
    for n in (80, 160, 320, 480):
        graphs.append(erdos_renyi(n, 4, seed=seed + 3, unweighted=True))
        graphs.append(erdos_renyi(n, 6, seed=seed + 4, unweighted=True))
        ba = barabasi_albert(n, 4, seed=seed + 5, weight_hi=1)
        ba.unweighted = True
        ba.graph_id = f"{ba.graph_id}-uw"
        graphs.append(ba)
    # Dense — array Dijkstra asymptotic regime (skip huge BF by keeping n<=220).
    for n in (120, 180, 220):
        degree = max(20.0, 0.55 * (n - 1))
        graphs.append(erdos_renyi(n, degree, seed=seed, weight_hi=10))
        graphs.append(erdos_renyi(n, degree, seed=seed + 11, weight_hi=10))
    # Large integer bound: Dial stays feasible, but V*C makes heap the better choice.
    for n in (120, 250):
        graphs.append(erdos_renyi(n, 4, seed=seed + 13, weight_hi=400))
        graphs.append(barabasi_albert(n, 4, seed=seed + 13, weight_hi=400))
    # Disconnected: isolated vertices change component counts without changing the task.
    graphs.append(with_isolates(erdos_renyi(80, 4, seed=seed + 19, weight_hi=20)))
    graphs.append(with_isolates(erdos_renyi(200, 4, seed=seed + 19, weight_hi=20)))

    if scale == "large":
        for n in (1200, 2000):
            graphs.append(erdos_renyi(n, 4, seed=seed + 51, weight_hi=50))
            graphs.append(grid_graph(n, seed=seed + 52, weight_hi=50))
            graphs.append(erdos_renyi(n, 4, seed=seed + 53, unweighted=True))
            graphs.append(directed_dag(n, 4, seed=seed + 54, weight_lo=-5, weight_hi=15))
    return graphs
