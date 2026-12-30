from math import inf

import pytest

from algoselect.algorithms import (
    ALGORITHMS,
    bellman_ford,
    bfs_shortest_paths,
    dial,
    dijkstra_array,
    dijkstra_heap,
    zero_one_bfs,
)
from algoselect.benchmark import benchmark_graph, feasible, results_match, rss_kb, run_algorithm
from algoselect.features import CHEAP, FULL, extract, extract_cheap, vector
from algoselect.graphs import GraphInstance, erdos_renyi, grid_graph, portfolio, query_source, with_zero_one_weights
from algoselect.learn import classification_report, sign_test
from algoselect.selection import cheap_gated_select, cost_aware_select, design_row, rule_based
from algoselect.study import SIZE_SPLIT


def _path_graph():
    # 0-1-2 with weights 2, 3. Undirected.
    adj = [[(1, 2)], [(0, 2), (2, 3)], [(1, 3)]]
    edges = [(0, 1, 2), (1, 0, 2), (1, 2, 3), (2, 1, 3)]
    return adj, edges


def test_weighted_algorithms_agree_on_a_path():
    adj, edges = _path_graph()
    heap = dijkstra_heap(adj, 0)
    array = dijkstra_array(adj, 0)
    ford = bellman_ford(3, edges, 0)
    buckets = dial(adj, 0, 3)
    assert heap == [0, 2, 5]
    assert results_match(array, heap)
    assert results_match(ford, heap)
    assert results_match(buckets, heap)


def test_bfs_counts_hops_not_weights():
    adj, _edges = _path_graph()
    assert bfs_shortest_paths(adj, 0) == [0, 1, 2]


def test_zero_one_bfs_matches_heap_on_zero_edges():
    # 0 --0-- 1 --1-- 2, plus a longer unit path 0 --1-- 2.
    adj = [[(1, 0), (2, 1)], [(0, 0), (2, 1)], [(0, 1), (1, 1)]]
    heap = dijkstra_heap(adj, 0)
    assert zero_one_bfs(adj, 0) == heap
    assert heap == [0, 0, 1]
    with pytest.raises(ValueError):
        zero_one_bfs([[(1, 2)], [(0, 2)]], 0)


def test_negative_cycle_and_dijkstra_guard():
    edges = [(0, 1, 1), (1, 2, -2), (2, 0, -2)]
    with pytest.raises(ValueError):
        bellman_ford(3, edges, 0)
    adj = [[(1, -1)], [(0, -1)]]
    with pytest.raises(ValueError):
        dijkstra_heap(adj, 0)


def test_generated_graph_is_correct_and_features_are_structural():
    graph = erdos_renyi(25, 4, seed=3)
    assert "dijkstra_heap" in feasible(graph)
    assert "bfs" not in feasible(graph)
    reference = run_algorithm("dijkstra_heap", graph)
    for name in ("dijkstra_array", "bellman_ford", "dial"):
        assert results_match(run_algorithm(name, graph), reference)
    feats = extract(graph)
    assert set(FULL) <= set(feats)
    assert "runtime_ms" not in feats
    assert feats["vertices"] == 25
    assert "degree_std" in feats
    assert "weight_p25" in feats
    assert "repeated_weight_fraction" in feats
    assert rss_kb() >= 0.0
    cheap = extract_cheap(graph)
    assert set(CHEAP) <= set(cheap)
    assert "clustering" not in cheap
    assert "bfs_depth" not in cheap
    assert cheap["vertices"] == 25


def test_unweighted_admits_bfs_and_grid_connects():
    graph = erdos_renyi(12, 3, seed=1, unweighted=True)
    assert "bfs" in feasible(graph)
    assert results_match(run_algorithm("bfs", graph), run_algorithm("dijkstra_heap", graph))
    grid = grid_graph(9, seed=1)
    assert grid.m_undirected >= 8
    assert all(math_dist < inf for math_dist in run_algorithm("dijkstra_heap", grid))


def test_portfolio_covers_selection_regimes():
    graphs = portfolio(seed=2)
    assert max(g.n for g in graphs) >= 400
    dense = [g for g in graphs if extract(g)["density"] >= 0.12]
    unweighted = [g for g in graphs if g.unweighted]
    low_c = [
        g for g in graphs
        if not g.unweighted and 1 < extract(g)["weight_bound"] <= 2
    ]
    zero_one = [g for g in graphs if g.graph_id.endswith("-01")]
    assert dense and unweighted and low_c and zero_one
    assert "zero_one_bfs" in feasible(zero_one[0])
    assert "bfs" not in feasible(zero_one[0])
    assert results_match(run_algorithm("zero_one_bfs", zero_one[0]), run_algorithm("dijkstra_heap", zero_one[0]))
    assert rule_based(zero_one[0], extract(zero_one[0])) == "zero_one_bfs"
    chosen_zo, _feats, _ms = cheap_gated_select(zero_one[0])
    assert chosen_zo == "zero_one_bfs"
    assert rule_based(unweighted[0], extract(unweighted[0])) == "bfs"
    assert rule_based(low_c[0], extract(low_c[0])) == "dial"
    chosen, _feats, cheap_ms = cheap_gated_select(unweighted[0])
    assert chosen == "bfs"
    assert cheap_ms >= 0.0
    chosen, cheap_feats, _ms = cheap_gated_select(low_c[0])
    assert chosen == "dial"
    assert set(CHEAP) <= set(cheap_feats)
    weighted = next(g for g in graphs if not g.unweighted and extract_cheap(g)["weight_bound"] > 2)
    chosen, _feats, _ms = cheap_gated_select(weighted)
    assert chosen == "dijkstra_heap"


def test_size_shift_train_band_spans_several_sizes():
    graphs = portfolio(seed=1) + portfolio(seed=2)
    familiar = [g for g in graphs if g.family not in {"geometric", "edge_list"}]
    train_sizes = {g.n for g in familiar if g.n < SIZE_SPLIT}
    test_sizes = {g.n for g in familiar if g.n >= SIZE_SPLIT}
    assert len(train_sizes) >= 3
    assert test_sizes and min(test_sizes) > max(train_sizes)


def test_design_row_gives_each_algorithm_its_own_size_slope():
    small = extract_cheap(erdos_renyi(50, 4, seed=1))
    large = extract_cheap(erdos_renyi(400, 4, seed=1))
    names = ("density",)
    k = len(ALGORITHMS)
    for algo in ("dijkstra_heap", "dijkstra_array"):
        i = ALGORITHMS.index(algo)
        row_small = design_row(small, names, algo)
        row_large = design_row(large, names, algo)
        assert len(row_small) == len(names) + 3 * k
        log_v = slice(len(names) + k, len(names) + 2 * k)
        assert [j for j, x in enumerate(row_large[log_v]) if x] == [i]
        assert row_large[log_v][i] > row_small[log_v][i]


def test_cheap_gate_skips_dial_for_fractional_weights():
    adj = [[(1, 0.5)], [(0, 0.5), (2, 0.5)], [(1, 0.5)]]
    edges = [(0, 1, 0.5), (1, 0, 0.5), (1, 2, 0.5), (2, 1, 0.5)]
    graph = GraphInstance("frac", "edge_list", 0, 3, adj, edges)
    assert "dial" not in feasible(graph)
    chosen, feats, _ms = cheap_gated_select(graph)
    assert feats["weight_integer"] == 0.0
    assert chosen == "dijkstra_heap"


def test_query_source_is_stable_and_not_always_zero():
    graph = erdos_renyi(40, 3, seed=4)
    assert query_source(graph) == query_source(graph)
    sources = {query_source(erdos_renyi(40, 3, seed=s)) for s in range(1, 12)}
    assert sources != {0}


def test_portfolio_includes_high_bound_and_isolates():
    graphs = portfolio(seed=1)
    high = [g for g in graphs if extract_cheap(g)["weight_bound"] >= 100]
    isolated = [g for g in graphs if g.graph_id.endswith("-iso")]
    assert high and isolated
    assert extract(isolated[0])["isolated_nodes"] >= 6
    chosen, _feats, _ms = cheap_gated_select(high[0])
    assert chosen == "dijkstra_heap"


def test_cost_aware_keeps_heap_when_predicted_saving_is_below_overhead():
    graph = erdos_renyi(30, 4, seed=2, weight_hi=2)
    feats = extract_cheap(graph)
    # A model that always predicts the same runtime cannot show a saving.
    class Flat:
        def predict(self, rows):
            return [1.0] * len(rows)

    assert cost_aware_select(Flat(), graph, CHEAP, overhead_ms=0.01) == "dijkstra_heap"
    unweighted = erdos_renyi(20, 3, seed=1, unweighted=True)
    assert cost_aware_select(Flat(), unweighted, CHEAP, overhead_ms=10.0) == "bfs"
    assert feats["unit_weight_fraction"] >= 0.0


def test_model_vector_log_scales_weight_bounds_only():
    graph = erdos_renyi(20, 3, seed=1, weight_hi=400)
    feats = extract_cheap(graph)
    raw = feats["weight_bound"]
    logged = vector(feats, ("weight_bound", "vertices"))
    assert raw > 10
    assert logged[0] < raw
    assert logged[1] == feats["vertices"]


def test_classification_report_scores_a_perfect_labeling():
    report = classification_report(["bfs", "dial", "bfs"], ["bfs", "dial", "bfs"])
    assert report["accuracy"] == 1.0
    assert report["macro_f1"] == 1.0
    assert report["macro_precision"] == 1.0
    assert report["macro_recall"] == 1.0
    assert report["confusion"]["bfs"]["bfs"] == 2


def test_timeout_marks_slow_runs_and_sign_test_is_symmetric():
    graph = erdos_renyi(16, 3, seed=6)
    rows = benchmark_graph(graph, repeats=1, timeout_ms=0.0)
    assert rows
    assert all(row.status == "timeout" for row in rows)
    assert sign_test(8, 1) == sign_test(1, 8)
    assert sign_test(0, 0) == 1.0
