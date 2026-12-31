"""Run the shortest-path algorithm-selection study, inspect a graph, or predict with a saved model."""
from __future__ import annotations

import argparse
from pathlib import Path

from algoselect.benchmark import feasible, results_match, run_algorithm
from algoselect.features import extract, extract_cheap
from algoselect.graphs import GraphInstance, erdos_renyi, load_edge_list, query_source
from algoselect.learn import load_bundle
from algoselect.selection import cheap_gated_select, cost_aware_select, fixed_baseline, predict_then_select, rule_based
from algoselect.study import execute


def _print_inspect(graph: GraphInstance, *, model_path: Path | None = None) -> int:
    source = query_source(graph)
    cheap = extract_cheap(graph)
    full = extract(graph)
    names = feasible(graph)
    chosen, _feats, cheap_ms = cheap_gated_select(graph)
    print(f"graph: {graph.graph_id}  family={graph.family}  directed={graph.directed}  V={graph.n}  E={graph.edge_count}")
    print(f"source: {source}")
    print(
        "cheap: "
        f"density={cheap['density']:.4f}  avg_degree={cheap['average_degree']:.2f}  "
        f"weight=[{cheap['weight_min']:.0f}, {cheap['weight_max']:.0f}]  "
        f"zero_frac={cheap['zero_weight_fraction']:.2f}"
    )
    print(
        "structure: "
        f"components={full['components']:.0f}  largest={full['largest_component']:.0f}  "
        f"clustering={full['clustering']:.3f}  bfs_depth={full['bfs_depth']:.0f}"
    )
    print(f"feasible: {', '.join(names)}")
    print(f"fixed: {fixed_baseline(graph)}")
    print(f"rule: {rule_based(graph, full)}")
    print(f"cheap gate: {chosen}  ({cheap_ms:.3f} ms)")
    if model_path is not None:
        bundle = load_bundle(model_path)
        learned = predict_then_select(bundle["full_time"], graph, full, bundle["full_names"])
        aware = cost_aware_select(bundle["cheap_time"], graph, bundle["cheap_names"], bundle["overhead_ms"])
        print(f"learned (model): {learned}")
        print(f"cost-aware (model): {aware}")
    reference_name = "dijkstra_heap" if "dijkstra_heap" in names else ("spfa" if "spfa" in names else names[0])
    reference = run_algorithm(reference_name, graph, source, weight_bound=graph.weight_bound)
    mismatches = []
    for name in names:
        distances = run_algorithm(name, graph, source, weight_bound=graph.weight_bound)
        ok = results_match(distances, reference)
        reachable = sum(1 for d in distances if d != float("inf"))
        print(f"  {name}: {'ok' if ok else 'MISMATCH'}  reachable={reachable}")
        if not ok:
            mismatches.append(name)
    return 1 if mismatches else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Shortest-path algorithm selection study")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--timeout-ms", type=float, default=750.0)
    parser.add_argument("--scale", choices=("standard", "large"), default="standard")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--save-model", type=Path, help="Save trained selector bundle (.pkl) after study")
    parser.add_argument("--load-model", type=Path, help="Saved selector bundle (.pkl) for --inspect")
    parser.add_argument("--directed", action="store_true", help="Treat --inspect edge list as directed")
    parser.add_argument("--inspect", type=Path, help="Inspect one edge-list file and exit")
    parser.add_argument("--inspect-er", type=int, metavar="N", help="Inspect a generated Erdős–Rényi graph of N vertices")
    args = parser.parse_args(argv)
    if args.inspect is not None:
        graph = load_edge_list(str(args.inspect), graph_id=args.inspect.stem, directed=args.directed)
        return _print_inspect(graph, model_path=args.load_model)
    if args.inspect_er is not None:
        return _print_inspect(erdos_renyi(args.inspect_er, 4, seed=args.seed, weight_hi=10), model_path=args.load_model)
    print("Benchmarking shortest-path algorithms and fitting selectors...")
    path = execute(
        args.out,
        seed=args.seed,
        repeats=args.repeats,
        timeout_ms=args.timeout_ms,
        scale=args.scale,
        save_model=args.save_model,
    )
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
