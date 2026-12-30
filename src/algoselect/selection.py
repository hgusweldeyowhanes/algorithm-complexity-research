"""Feasible-set selectors: fixed, rule, predict-then-select, classifier, oracle."""
from __future__ import annotations

import math
import time

from algoselect.algorithms import ALGORITHMS
from algoselect.benchmark import feasible
from algoselect.features import extract_cheap, vector
from algoselect.graphs import GraphInstance


def rule_based(graph: GraphInstance, feats: dict[str, float]) -> str:
    """Hand rule from measured regimes: BFS / low-C Dial / else heap.

    Array Dijkstra is omitted: on this CPython harness it does not beat the
    binary-heap implementation at the sizes we can finish locally.
    """
    names = feasible(graph)
    if "bfs" in names and graph.unweighted:
        return "bfs"
    if feats["weight_min"] < 0:
        return "bellman_ford"
    if (
        "zero_one_bfs" in names
        and feats["weight_integer"]
        and feats["weight_max"] <= 1
        and feats["weight_min"] >= 0
    ):
        return "zero_one_bfs"
    # Dial with circular buckets wins when C is tiny and the graph is sparse.
    if (
        feats["weight_bound"] <= 2
        and feats["average_degree"] <= 8
        and feats["density"] < 0.08
        and "dial" in names
    ):
        return "dial"
    if "dijkstra_heap" in names:
        return "dijkstra_heap"
    return names[0]


def fixed_baseline(graph: GraphInstance) -> str:
    names = feasible(graph)
    if "dijkstra_heap" in names:
        return "dijkstra_heap"
    return names[0]


def oracle(runtime: dict[str, float]) -> str:
    return min(runtime, key=runtime.get)


def design_row(feats: dict[str, float], names: tuple[str, ...], algorithm: str) -> list[float]:
    """Graph features, algorithm one-hot, and per-algorithm log-size terms.

    The regressors fit log runtime. Per-algorithm log V and log E terms let each
    algorithm keep its own growth slope, so heap and array Dijkstra can diverge
    as graphs get larger.
    """
    base = vector(feats, names)
    onehot = [1.0 if algorithm == name else 0.0 for name in ALGORITHMS]
    log_v = math.log10(max(feats["vertices"], 1.0))
    log_e = math.log10(max(feats["edges"], 0.0) + 1.0)
    return base + onehot + [flag * log_v for flag in onehot] + [flag * log_e for flag in onehot]


def predict_then_select(model, graph: GraphInstance, feats: dict[str, float], names: tuple[str, ...]) -> str:
    candidates = feasible(graph)
    rows = [design_row(feats, names, algo) for algo in candidates]
    preds = model.predict(rows)
    return candidates[min(range(len(candidates)), key=lambda i: preds[i])]


def cheap_gated_select(graph: GraphInstance) -> tuple[str, dict[str, float], float]:
    """Cheap pre-check. Heap Dijkstra stays the default unless a cheap regime wins.

    Unweighted graphs take BFS from the graph flag and skip feature extraction.
    Other graphs use counts and weights only. Clustering and BFS depth stay off
    this path so selection overhead can stay below the algorithm gap.
    Feasibility comes from the cheap weight stats, not a second edge scan.
    """
    t0 = time.perf_counter()
    if graph.unweighted:
        chosen = "bfs"
        feats: dict[str, float] = {}
    else:
        feats = extract_cheap(graph)
        if feats["weight_min"] < 0:
            chosen = "bellman_ford"
        elif feats["weight_integer"] and feats["weight_max"] <= 1 and feats["weight_min"] >= 0:
            chosen = "zero_one_bfs"
        elif (
            feats["weight_integer"]
            and feats["weight_bound"] <= 2
            and feats["average_degree"] <= 8
            and feats["density"] < 0.08
        ):
            chosen = "dial"
        else:
            chosen = "dijkstra_heap"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return chosen, feats, elapsed_ms


def gated_predict_then_select(
    model,
    graph: GraphInstance,
    feats: dict[str, float],
    names: tuple[str, ...],
    feature_ms: float,
) -> str:
    """Cheap pre-check gate. Heap Dijkstra stays the default.

    Full-model arguments stay in the signature for the research callers.
    The gate itself uses the cheap path so feature cost cannot erase the
    algorithm gap on small graphs.
    """
    del model, feats, names, feature_ms
    chosen, _cheap_feats, _cheap_ms = cheap_gated_select(graph)
    return chosen


def cost_aware_select(
    model,
    graph: GraphInstance,
    cheap_names: tuple[str, ...],
    overhead_ms: float,
) -> str:
    """Keep heap Dijkstra unless the cheap model predicts a saving above the selection cost.

    Unweighted graphs still take BFS, because that choice uses the graph flag and
    pays no feature pass. Weighted graphs extract cheap features, ask the model
    for the fixed baseline and the cheap-gate candidate, and switch only when the
    predicted saving is larger than `overhead_ms`.
    """
    baseline = fixed_baseline(graph)
    candidate, feats, _gate_ms = cheap_gated_select(graph)
    if candidate == baseline or not feats:
        return candidate
    # The cheap gate already paid for features. Ask the model only when the gate
    # wants to leave the fixed baseline.
    if baseline not in feasible(graph) or candidate not in feasible(graph):
        return baseline
    rows = [design_row(feats, cheap_names, baseline), design_row(feats, cheap_names, candidate)]
    pred_base, pred_cand = model.predict(rows)
    if pred_base - pred_cand > overhead_ms:
        return candidate
    return baseline


def memory_constrained(time_model, mem_model, graph, feats, names, reference: str = "dijkstra_heap") -> str:
    """Fastest predicted algorithm whose predicted memory does not exceed the reference algorithm."""
    candidates = feasible(graph)
    t_rows = [design_row(feats, names, algo) for algo in candidates]
    times = time_model.predict(t_rows)
    mems = mem_model.predict(t_rows)
    if reference in candidates:
        cap = mems[candidates.index(reference)]
    else:
        cap = max(mems)
    allowed = [i for i, mem in enumerate(mems) if mem <= cap * 1.05 + 1e-9]
    pool = allowed or list(range(len(candidates)))
    return candidates[min(pool, key=lambda i: times[i])]
