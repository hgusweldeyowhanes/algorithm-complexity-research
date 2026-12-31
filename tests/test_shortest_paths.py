from math import inf

import pytest

from algoselect.algorithms import (
    ALGORITHMS,
    bellman_ford,
    bfs_shortest_paths,
    dial,
    dijkstra_array,
    dijkstra_heap,
    spfa,
    zero_one_bfs,
)
from algoselect.benchmark import DIAL_MAX_WEIGHT, benchmark_graph, feasible, results_match, rss_kb, run_algorithm
from algoselect.features import CHEAP, FULL, extract, extract_cheap, vector
from algoselect.graphs import (
    GraphInstance,
    directed_dag,
    directed_potential,
    erdos_renyi,
    grid_graph,
    load_edge_list,
    portfolio,
    query_source,
    with_zero_one_weights,
)
from algoselect.learn import (
    GradientBoostedLog,
    LinearLog,
    RegretClassifier,
    classification_report,
    load_bundle,
    save_bundle,
    sign_test,
    spearman_corr,
)
from algoselect.plots import write_regret_svg, write_scaling_svg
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


def test_directed_negative_weights_and_spfa_match_bellman_ford():
    for g in (directed_dag(30, 4, seed=3, weight_lo=-6, weight_hi=12), directed_potential(30, 4, seed=4)):
        assert g.directed is True
        names = feasible(g)
        assert "dijkstra_heap" not in names or min(w for _, _, w in g.edges) >= 0
        assert "bellman_ford" in names and "spfa" in names
        bf = run_algorithm("bellman_ford", g, 0)
        sp = run_algorithm("spfa", g, 0)
        assert results_match(sp, bf)

    # Negative cycle detection in SPFA
    neg_cycle = [[(1, 1)], [(2, -2)], [(0, -2)]]
    with pytest.raises(ValueError):
        spfa(neg_cycle, 0)


def test_dial_guard_and_load_edge_list_directed_and_float(tmp_path):
    huge = GraphInstance(
        "huge", "edge_list", 0, 2,
        [[(1, DIAL_MAX_WEIGHT + 1)], [(0, DIAL_MAX_WEIGHT + 1)]],
        [(0, 1, DIAL_MAX_WEIGHT + 1), (1, 0, DIAL_MAX_WEIGHT + 1)],
        weight_bound=DIAL_MAX_WEIGHT + 1,
    )
    assert "dial" not in feasible(huge)

    el = tmp_path / "dir_float.txt"
    el.write_text("10 20 1.5\n20 30 -0.5\n", encoding="utf-8")
    g = load_edge_list(str(el), directed=True)
    assert g.directed is True
    assert g.n == 3
    assert g.edge_count == 2
    assert results_match(run_algorithm("spfa", g, 0), [0.0, 1.5, 1.0])

    empty = tmp_path / "empty.txt"
    empty.write_text("# comment only\n", encoding="utf-8")
    eg = load_edge_list(str(empty))
    assert eg.n == 0


def test_size_shift_linear_log_no_exponential_blowup():
    train_graphs = [erdos_renyi(n, 4, seed=1, weight_hi=20) for n in (60, 100, 150, 200)]
    X, y = [], []
    for g in train_graphs:
        feats = extract_cheap(g)
        for algo in ("dijkstra_heap", "dijkstra_array"):
            X.append(design_row(feats, CHEAP, algo))
            y.append(0.002 * g.n if algo == "dijkstra_heap" else 0.0001 * g.n * g.n)
    model = LinearLog().fit(X, y)
    big = extract_cheap(erdos_renyi(800, 4, seed=2, weight_hi=20))
    preds = model.predict([design_row(big, CHEAP, "dijkstra_heap"), design_row(big, CHEAP, "dijkstra_array")])
    assert 0.1 < preds[0] < 50.0
    assert preds[1] > preds[0]


def test_gbrt_regret_classifier_spearman_bundle_and_svgs(tmp_path):
    X = [[float(i), float(i * 2)] for i in range(1, 30)]
    y = [0.05 * i for i in range(1, 30)]
    gbrt = GradientBoostedLog(n_trees=10, depth=3, seed=1).fit(X, y)
    preds = gbrt.predict(X)
    assert spearman_corr(y, preds) > 0.9

    labels = ["bfs" if i < 15 else "dijkstra_heap" for i in range(1, 30)]
    weights = [10.0 if i >= 15 else 1.0 for i in range(1, 30)]
    rclf = RegretClassifier(depth=3).fit(X, labels, sample_weights=weights)
    assert rclf.predict([[25.0, 50.0]])[0] == "dijkstra_heap"

    pkl = save_bundle({"model": gbrt}, tmp_path / "m.pkl")
    loaded = load_bundle(pkl)
    assert loaded["model"].predict([[10.0, 20.0]])[0] > 0

    s_svg = write_scaling_svg([{"algorithm": "dijkstra_heap", "sizes": [80, 160], "times": [0.1, 0.2], "loglog_slope": 1.0}], tmp_path / "scaling.svg")
    r_svg = write_regret_svg([{"selector": "oracle", "median_e2e_ms": 0.1, "mean_regret": 1.0}], tmp_path / "regret.svg")
    assert "<svg" in s_svg.read_text(encoding="utf-8")
    assert "<svg" in r_svg.read_text(encoding="utf-8")
