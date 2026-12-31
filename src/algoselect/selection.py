"""Feasible-set selectors: fixed, rule, predict-then-select, gated, cost-aware, memory-capped, oracle."""
from __future__ import annotations

import math
import time

from algoselect.algorithms import ALGORITHMS
from algoselect.benchmark import DIAL_MAX_WEIGHT, feasible
from algoselect.features import extract_cheap, vector
from algoselect.graphs import GraphInstance

_SIZE_LOG_COLS = {"vertices", "edges", "largest_component", "bfs_depth"}


def rule_based(graph: GraphInstance, feats: dict[str, float]) -> str:
    """Hand rule from measured regimes: BFS / 0-1 BFS / SPFA (negative) / low-C Dial / else heap."""
    names = feasible(graph)
    if "bfs" in names and graph.unweighted:
        return "bfs"
    if feats["weight_min"] < 0:
        return "spfa" if "spfa" in names else "bellman_ford"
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
    if "spfa" in names:
        return "spfa"
    return names[0]


def oracle(runtime: dict[str, float]) -> str:
    return min(runtime, key=runtime.get)


def design_row(feats: dict[str, float], names: tuple[str, ...], algorithm: str) -> list[float]:
    """Graph features, algorithm one-hot, and per-algorithm log-size terms.

    Log-scales size/count columns inside the model design matrix so LinearLog
    fits power-law runtime growth without exponential blowup on larger graphs.
    """
    raw_vec = vector(feats, names)
    base = [
        math.log10(max(0.0, val) + 1.0) if name in _SIZE_LOG_COLS else val
        for name, val in zip(names, raw_vec)
    ]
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
    """Cheap pre-check. Heap Dijkstra stays the default unless a cheap regime wins."""
    t0 = time.perf_counter()
    if graph.unweighted:
        chosen = "bfs"
        feats: dict[str, float] = {}
    else:
        feats = extract_cheap(graph)
        if feats["weight_min"] < 0:
            chosen = "spfa"
        elif feats["weight_integer"] and feats["weight_max"] <= 1 and feats["weight_min"] >= 0:
            chosen = "zero_one_bfs"
        elif (
            feats["weight_integer"]
            and feats["weight_bound"] <= 2
            and feats["weight_bound"] <= DIAL_MAX_WEIGHT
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
    """Cheap gate first; consult the full model only when the gate flags a non-heap regime."""
    del feature_ms
    candidate, cheap_feats, _cheap_ms = cheap_gated_select(graph)
    if graph.unweighted or not cheap_feats:
        return candidate
    if candidate == "dijkstra_heap":
        return "dijkstra_heap"
    if candidate == "spfa":
        # Negative weights: choose between spfa and bellman_ford via model.
        rows = [design_row(feats, names, "bellman_ford"), design_row(feats, names, "spfa")]
        p_bf, p_spfa = model.predict(rows)
        return "spfa" if p_spfa <= p_bf else "bellman_ford"
    rows = [design_row(feats, names, "dijkstra_heap"), design_row(feats, names, candidate)]
    p_heap, p_cand = model.predict(rows)
    return candidate if p_cand < p_heap else "dijkstra_heap"


def cost_aware_select(
    model,
    graph: GraphInstance,
    cheap_names: tuple[str, ...],
    overhead_ms: float,
) -> str:
    """Keep heap Dijkstra unless the cheap model predicts a saving above the selection cost."""
    candidate, feats, _gate_ms = cheap_gated_select(graph)
    if graph.unweighted or not feats:
        return candidate
    if feats["weight_min"] < 0:
        baseline = "bellman_ford"
        if candidate == baseline:
            return baseline
        rows = [design_row(feats, cheap_names, baseline), design_row(feats, cheap_names, candidate)]
        pred_base, pred_cand = model.predict(rows)
        return candidate if (pred_base - pred_cand > overhead_ms) else baseline

    baseline = "dijkstra_heap"
    if candidate == baseline:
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
