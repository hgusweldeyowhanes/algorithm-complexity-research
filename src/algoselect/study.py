"""Experiments 1–5 and the written research note."""
from __future__ import annotations

import csv
import os
import platform
import random
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from algoselect.algorithms import ALGORITHMS
from algoselect.benchmark import DEFAULT_TIMEOUT_MS, Observation, benchmark_graph, environment_record, feasible
from algoselect.features import (
    BASIC_COUNTS,
    CHEAP,
    FULL,
    STRUCTURAL,
    WEIGHTS,
    timed_extract,
    timed_extract_cheap,
    vector,
)
from algoselect.graphs import GraphInstance, load_edge_list, portfolio, query_source
from algoselect.learn import (
    ForestLog,
    GradientBoostedLog,
    LinearLog,
    MedianBaseline,
    RegretClassifier,
    Score,
    TreeClassifier,
    classification_report,
    loglog_slope,
    save_bundle,
    score,
    sign_test,
    spearman_corr,
)
from algoselect.plots import write_regret_svg, write_scaling_svg
from algoselect.selection import (
    cheap_gated_select,
    cost_aware_select,
    design_row,
    fixed_baseline,
    gated_predict_then_select,
    memory_constrained,
    oracle,
    predict_then_select,
    rule_based,
)

REPEATS = 5
QUERY_BATCH = 8
TIMEOUT_MS = DEFAULT_TIMEOUT_MS
HELD_OUT_FAMILIES = ("geometric", "barabasi_albert", "watts_strogatz", "grid")



@dataclass
class Case:
    graph: GraphInstance
    feats: dict[str, float]
    feature_ms: float
    cheap_feats: dict[str, float]
    cheap_feature_ms: float
    runtime: dict[str, float]
    memory: dict[str, float]
    correct: dict[str, bool]
    runtime_iqr: dict[str, float] = field(default_factory=dict)
    source: int = 0
    rows: list[Observation] = field(default_factory=list)


def _iqr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    q1, _median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q3 - q1


def build_cases(
    graphs: list[GraphInstance],
    repeats: int = REPEATS,
    timeout_ms: float = TIMEOUT_MS,
) -> list[Case]:
    cases: list[Case] = []
    for graph in graphs:
        source = query_source(graph)
        feats, feature_ms = timed_extract(graph)
        cheap_feats, cheap_feature_ms = timed_extract_cheap(graph)
        rows = benchmark_graph(graph, repeats=repeats, source=source, timeout_ms=timeout_ms)
        grouped: dict[str, list[Observation]] = defaultdict(list)
        for row in rows:
            grouped[row.algorithm].append(row)
        usable = {
            name: items
            for name, items in grouped.items()
            if items and all(r.status == "ok" for r in items)
        }
        runtime = {name: statistics.median(r.runtime_ms for r in items) for name, items in usable.items()}
        memory = {name: statistics.median(r.peak_memory_kb for r in items) for name, items in usable.items()}
        correct = {name: all(r.correct for r in items) for name, items in usable.items()}
        runtime_iqr = {name: _iqr([r.runtime_ms for r in items]) for name, items in usable.items()}
        cases.append(
            Case(
                graph,
                feats,
                feature_ms,
                cheap_feats,
                cheap_feature_ms,
                runtime,
                memory,
                correct,
                runtime_iqr,
                source,
                rows,
            )
        )
    return cases


def _xy(cases: list[Case], names: tuple[str, ...], target: str):
    X, y = [], []
    for case in cases:
        for algo, value in (case.runtime if target == "runtime" else case.memory).items():
            X.append(design_row(case.feats, names, algo))
            y.append(value)
    return X, y


def _fit_trio(train: list[Case], names: tuple[str, ...], target: str):
    X, y = _xy(train, names, target)
    models = [
        MedianBaseline().fit(X, y),
        LinearLog().fit(X, y),
        ForestLog(seed=1).fit(X, y),
        GradientBoostedLog(seed=1).fit(X, y),
    ]
    return models


def _eval_models(models, test: list[Case], names, target: str) -> list[Score]:
    X, y = _xy(test, names, target)
    out = []
    for m in models:
        pred = m.predict(X)
        sc = score(m.name, target, y, pred)
        out.append((sc, spearman_corr(y, pred)))
    return out


def _legal_choice(case: Case, algo: str) -> str:
    if algo in case.runtime:
        return algo
    baseline = fixed_baseline(case.graph)
    if baseline in case.runtime:
        return baseline
    return next(iter(case.runtime))


def _choice_time(case: Case, algo: str) -> float:
    return case.runtime[_legal_choice(case, algo)]


def _summarize_selector(
    name: str,
    pairs: list[tuple[Case, str, float, float]],
    *,
    include_overhead: bool,
) -> dict[str, float]:
    """pairs: case, chosen algo, inference ms, feature ms. Overhead is features plus inference."""
    base_times, chosen, oracle_times, e2e, regrets = [], [], [], [], []
    for case, algo, infer_ms, feature_ms in pairs:
        base = _choice_time(case, fixed_baseline(case.graph))
        got = _choice_time(case, algo)
        best = _choice_time(case, oracle(case.runtime))
        base_times.append(base)
        chosen.append(got)
        oracle_times.append(best)
        extra = (feature_ms + infer_ms) if include_overhead else 0.0
        e2e.append(extra + got)
        regrets.append(got / best if best > 0 else 1.0)
    sorted_regrets = sorted(regrets)
    p95_regret = sorted_regrets[min(len(sorted_regrets) - 1, int(0.95 * (len(sorted_regrets) - 1)))] if sorted_regrets else 0.0
    oracle_hits = sum(1 for r in regrets if r <= 1.0 + 1e-9)
    return {
        "selector": name,
        "graphs": float(len(pairs)),
        "median_runtime_ms": statistics.median(chosen) if chosen else 0.0,
        "mean_runtime_ms": statistics.fmean(chosen) if chosen else 0.0,
        "median_baseline_ms": statistics.median(base_times) if base_times else 0.0,
        "paired_wins": float(sum(got < base - 1e-9 for got, base in zip(chosen, base_times))),
        "paired_losses": float(sum(got > base + 1e-9 for got, base in zip(chosen, base_times))),
        "sign_p": sign_test(
            sum(got < base - 1e-9 for got, base in zip(chosen, base_times)),
            sum(got > base + 1e-9 for got, base in zip(chosen, base_times)),
        ),
        "speedup": (statistics.median(base_times) / statistics.median(chosen)) if chosen and statistics.median(chosen) else 0.0,
        "median_regret": statistics.median(regrets) if regrets else 0.0,
        "mean_regret": (sum(regrets) / len(regrets)) if regrets else 0.0,
        "p95_regret": p95_regret,
        "oracle_hit_rate": oracle_hits / max(1, len(regrets)),
        "median_e2e_ms": statistics.median(e2e) if e2e else 0.0,
        "median_e2e_batch_ms": statistics.median(
            [(item - got) + QUERY_BATCH * got for item, got in zip(e2e, chosen)]
        )
        if chosen
        else 0.0,
        "runtime_iqr_ms": statistics.median(
            [case.runtime_iqr.get(algo, 0.0) for case, algo, _infer, _feat in pairs]
        )
        if pairs
        else 0.0,
        "oracle_median_ms": statistics.median(oracle_times) if oracle_times else 0.0,
    }


def _time_predict(model, rows) -> tuple[list, float]:
    t0 = time.perf_counter()
    pred = model.predict(rows)
    return pred, (time.perf_counter() - t0) * 1000.0


def evaluate_selectors(train: list[Case], test: list[Case], feature_names: tuple[str, ...]) -> list[dict[str, float]]:
    time_models = _fit_trio(train, feature_names, "runtime")
    mem_models = _fit_trio(train, feature_names, "memory")
    linear_time = time_models[1]
    linear_mem = mem_models[1]
    cheap_time = LinearLog().fit(*_xy(train, CHEAP, "runtime"))
    train_overhead = statistics.median(c.cheap_feature_ms for c in train) if train else 0.0
    Xc, yc, wc = [], [], []
    for case in train:
        Xc.append(vector(case.feats, feature_names))
        best_algo = oracle(case.runtime)
        yc.append(best_algo)
        times_sorted = sorted(case.runtime.values())
        gap = (times_sorted[1] - times_sorted[0]) if len(times_sorted) >= 2 else 0.01
        wc.append(max(0.01, gap))
    clf = TreeClassifier(depth=4, seed=2).fit(Xc, yc)
    regret_clf = RegretClassifier(depth=4).fit(Xc, yc, sample_weights=wc)

    buckets = {
        "fixed_dijkstra_heap": [],
        "rule_based": [],
        "predict_then_select": [],
        "gated_predict_then_select": [],
        "cheap_gated": [],
        "cost_aware": [],
        "decision_tree": [],
        "regret_tree": [],
        "memory_constrained": [],
        "oracle": [],
    }
    for case in test:
        buckets["fixed_dijkstra_heap"].append((case, _legal_choice(case, fixed_baseline(case.graph)), 0.0, 0.0))
        buckets["rule_based"].append(
            (case, _legal_choice(case, rule_based(case.graph, case.cheap_feats)), 0.0, case.cheap_feature_ms)
        )
        t0 = time.perf_counter()
        chosen = predict_then_select(linear_time, case.graph, case.feats, feature_names)
        infer = (time.perf_counter() - t0) * 1000.0
        buckets["predict_then_select"].append((case, _legal_choice(case, chosen), infer, case.feature_ms))
        cheap_choice, _cheap_feats, cheap_ms = cheap_gated_select(case.graph)
        buckets["cheap_gated"].append((case, _legal_choice(case, cheap_choice), 0.0, cheap_ms))
        t0 = time.perf_counter()
        aware = cost_aware_select(cheap_time, case.graph, CHEAP, train_overhead)
        total_aware_ms = (time.perf_counter() - t0) * 1000.0
        aware_infer = max(0.0, total_aware_ms - case.cheap_feature_ms)
        buckets["cost_aware"].append((case, _legal_choice(case, aware), aware_infer, case.cheap_feature_ms))
        t0 = time.perf_counter()
        gated = gated_predict_then_select(
            linear_time, case.graph, case.feats, feature_names, case.feature_ms
        )
        gated_total_ms = (time.perf_counter() - t0) * 1000.0
        gated_infer = max(0.0, gated_total_ms - case.cheap_feature_ms)
        buckets["gated_predict_then_select"].append((case, _legal_choice(case, gated), gated_infer, case.cheap_feature_ms))
        t0 = time.perf_counter()
        label = clf.predict([vector(case.feats, feature_names)])[0]
        infer = (time.perf_counter() - t0) * 1000.0
        if label not in feasible(case.graph):
            label = rule_based(case.graph, case.feats)
        buckets["decision_tree"].append((case, _legal_choice(case, label), infer, case.feature_ms))
        t0 = time.perf_counter()
        rlabel = regret_clf.predict([vector(case.feats, feature_names)])[0]
        rinfer = (time.perf_counter() - t0) * 1000.0
        if rlabel not in feasible(case.graph):
            rlabel = rule_based(case.graph, case.feats)
        buckets["regret_tree"].append((case, _legal_choice(case, rlabel), rinfer, case.feature_ms))
        t0 = time.perf_counter()
        constrained = memory_constrained(linear_time, linear_mem, case.graph, case.feats, feature_names)
        infer = (time.perf_counter() - t0) * 1000.0
        buckets["memory_constrained"].append((case, _legal_choice(case, constrained), infer, case.feature_ms))
        buckets["oracle"].append((case, oracle(case.runtime), 0.0, 0.0))
    no_overhead = {"fixed_dijkstra_heap", "oracle"}
    summary = [
        _summarize_selector(name, pairs, include_overhead=name not in no_overhead)
        for name, pairs in buckets.items()
    ]
    truth = [oracle(case.runtime) for case in test]
    predicted = [algo for _case, algo, _infer, _feat in buckets["decision_tree"]]
    report = classification_report(truth, predicted)
    for row in summary:
        if row["selector"] == "decision_tree":
            row["accuracy"] = report["accuracy"]
            row["macro_f1"] = report["macro_f1"]
            row["macro_precision"] = report["macro_precision"]
            row["macro_recall"] = report["macro_recall"]
            row["confusion"] = report["confusion"]
    return summary


def family_holdout(cases: list[Case]) -> list[dict[str, float]]:
    """Train on the other familiar families and score one held-out family."""
    rows = []
    for family in HELD_OUT_FAMILIES:
        train = [
            c
            for c in cases
            if c.graph.family not in {family, "edge_list"} and c.graph.n < SIZE_SPLIT
        ]
        test = [c for c in cases if c.graph.family == family]
        if len(train) < 4 or not test:
            continue
        summary = evaluate_selectors(train, test, FULL)
        fixed = next(r for r in summary if r["selector"] == "fixed_dijkstra_heap")
        aware = next(r for r in summary if r["selector"] == "cost_aware")
        learned = next(r for r in summary if r["selector"] == "predict_then_select")
        rows.append({
            "family": family,
            "graphs": float(len(test)),
            "fixed_e2e_ms": fixed["median_e2e_ms"],
            "cost_aware_e2e_ms": aware["median_e2e_ms"],
            "learned_regret": learned["median_regret"],
            "cost_aware_regret": aware["median_regret"],
        })
    return rows



def growth_table(cases: list[Case]) -> list[dict]:
    focused = [
        c for c in cases
        if (
            c.graph.family == "erdos_renyi"
            and not c.graph.unweighted
            and not c.graph.graph_id.endswith("-iso")
            and not c.graph.graph_id.endswith("-01")
            and abs(c.feats["average_degree"] - 4) < 1.5
        )
    ]
    by_algo: dict[str, list[Case]] = defaultdict(list)
    for case in focused:
        for algo in case.runtime:
            by_algo[algo].append(case)
    rows = []
    theory = {
        "bfs": 1.0,
        "dijkstra_heap": 1.0,
        "dijkstra_array": 2.0,
        "bellman_ford": 2.0,
        "spfa": 2.0,
        "dial": 1.0,
        "zero_one_bfs": 1.0,
    }
    for algo, items in by_algo.items():
        # one point per size: median across seeds
        by_n: dict[int, list[float]] = defaultdict(list)
        for case in items:
            if algo in case.runtime:
                by_n[case.graph.n].append(case.runtime[algo])
        sizes = sorted(by_n)
        times = [statistics.median(by_n[n]) for n in sizes]
        rows.append({
            "algorithm": algo,
            "sizes": sizes,
            "times": times,
            "loglog_slope": loglog_slope([float(n) for n in sizes], times),
            "theory_hint": theory.get(algo, 0.0),
        })
    return rows


def ablation(train: list[Case], test: list[Case]) -> list[dict]:
    sets = {
        "counts_only": BASIC_COUNTS,
        "structural": STRUCTURAL,
        "structural_and_weights": STRUCTURAL + WEIGHTS,
        "full": FULL,
    }
    cheap_ms = statistics.median(c.cheap_feature_ms for c in test) if test else 0.0
    full_ms = statistics.median(c.feature_ms for c in test) if test else 0.0
    rows = []
    for name, names in sets.items():
        model = LinearLog().fit(*_xy(train, names, "runtime"))
        X, y = _xy(test, names, "runtime")
        pred = model.predict(X)
        sc = score(name, "runtime", y, pred)
        summary = evaluate_selectors(train, test, names)
        pts = next(s for s in summary if s["selector"] == "predict_then_select")
        rows.append({
            "features": name,
            "mae_ms": sc.mae,
            "r2": sc.r2,
            "regret": pts["median_regret"],
            "feature_count": len(names) + 3 * len(ALGORITHMS),
            "feature_ms": cheap_ms if name == "counts_only" else full_ms,
        })
    return rows


def family_errors(train: list[Case], test: list[Case]) -> list[dict]:
    model = LinearLog().fit(*_xy(train, FULL, "runtime"))
    grouped: dict[str, list[Case]] = defaultdict(list)
    for case in test:
        grouped[case.graph.family].append(case)
    rows = []
    for family, items in sorted(grouped.items()):
        X, y = _xy(items, FULL, "runtime")
        sc = score(family, "runtime", y, model.predict(X))
        rows.append({"family": family, "graphs": float(len(items)), "mae_ms": sc.mae, "r2": sc.r2})
    return rows


def zero_one_table(cases: list[Case]) -> list[dict]:
    rows = []
    for case in cases:
        if "zero_one_bfs" not in case.runtime or "dijkstra_heap" not in case.runtime:
            continue
        if case.graph.unweighted:
            continue
        rows.append({
            "graph_id": case.graph.graph_id,
            "vertices": float(case.graph.n),
            "zero_one_ms": case.runtime["zero_one_bfs"],
            "heap_ms": case.runtime["dijkstra_heap"],
        })
    return rows


def bfs_unweighted_table(cases: list[Case]) -> list[dict]:
    rows = []
    for case in cases:
        if not case.graph.unweighted:
            continue
        if "bfs" not in case.runtime or "dijkstra_heap" not in case.runtime:
            continue
        rows.append({
            "graph_id": case.graph.graph_id,
            "vertices": float(case.graph.n),
            "bfs_ms": case.runtime["bfs"],
            "heap_ms": case.runtime["dijkstra_heap"],
        })
    return rows


def permutation_importance(train: list[Case], test: list[Case]) -> list[tuple[str, float]]:
    names = FULL
    model = ForestLog(seed=1).fit(*_xy(train, names, "runtime"))
    X, y = _xy(test, names, "runtime")
    base = score("base", "runtime", y, model.predict(X)).mae
    rng = random.Random(0)
    ranked = []
    for j, name in enumerate(names):
        shuffled = [row[:] for row in X]
        col = [row[j] for row in shuffled]
        rng.shuffle(col)
        for row, value in zip(shuffled, col):
            row[j] = value
        mae = score("perm", "runtime", y, model.predict(shuffled)).mae
        ranked.append((name, mae - base))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked[:8]


# Train band must contain several vertex counts, or log-size slopes cannot be fit.
SIZE_SPLIT = 300


def split_cases(cases: list[Case], seed: int = 1):
    rng = random.Random(seed)
    small = [
        c
        for c in cases
        if c.graph.family not in {"geometric", "edge_list"} and c.graph.n < SIZE_SPLIT
    ]
    rng.shuffle(small)
    hold = max(1, len(small) // 4)
    instance_test = small[:hold]
    train = small[hold:]
    size_test = [
        c
        for c in cases
        if c.graph.family not in {"geometric", "edge_list"} and c.graph.n >= SIZE_SPLIT
    ]
    family_test = [c for c in cases if c.graph.family == "geometric"]
    transfer = [c for c in cases if c.graph.family == "edge_list"]
    return train, instance_test, size_test, family_test, transfer


def write_outputs(study: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = out_dir / "observations.csv"
    with raw.open("w", newline="", encoding="utf-8") as fh:
        fields = list(Observation.__dataclass_fields__.keys())
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for case in study["cases"]:
            for row in case.rows:
                writer.writerow({k: getattr(row, k) for k in fields})

    def score_table(scores: list[tuple[Score, float]]) -> str:
        lines = [
            "| Model | Target | MAE | Rel. MAE | RMSE | R² | Spearman |",
            "|-------|--------|-----|----------|------|----|----------|",
        ]
        for s, sp in scores:
            lines.append(
                f"| {s.name} | {s.target} | {s.mae:.3f} | {s.rel_mae:.3f} | {s.rmse:.3f} | {s.r2:.3f} | {sp:.3f} |"
            )
        return "\n".join(lines)

    def sel_table(rows: list[dict]) -> str:
        lines = [
            "| Selector | Graphs | Median ms | Mean ms | IQR ms | Wins | Losses | Sign p | Speedup vs heap | Med. regret | Mean regret | p95 regret | Oracle hit | End-to-end ms | Batch e2e ms |",
            "|----------|--------|-----------|---------|--------|------|--------|--------|-----------------|-------------|-------------|------------|------------|---------------|--------------|",
        ]
        for row in rows:
            lines.append(
                f"| {row['selector']} | {int(row['graphs'])} | {row['median_runtime_ms']:.3f} | "
                f"{row.get('mean_runtime_ms', 0.0):.3f} | {row['runtime_iqr_ms']:.3f} | "
                f"{int(row.get('paired_wins', 0))} | {int(row.get('paired_losses', 0))} | "
                f"{row.get('sign_p', 1.0):.3f} | {row['speedup']:.2f} | {row['median_regret']:.2f} | "
                f"{row.get('mean_regret', 0.0):.2f} | {row.get('p95_regret', 0.0):.2f} | "
                f"{row.get('oracle_hit_rate', 0.0):.2f} | "
                f"{row['median_e2e_ms']:.3f} | {row['median_e2e_batch_ms']:.3f} |"
            )
        return "\n".join(lines)

    growth_lines = ["| Algorithm | Sizes | Median ms | log-log slope | Polynomial hint |", "|-----------|-------|-----------|---------------|-----------------|"]
    for row in study["growth"]:
        growth_lines.append(
            f"| {row['algorithm']} | {row['sizes']} | {[round(t, 3) for t in row['times']]} | "
            f"{row['loglog_slope']:.2f} | {row['theory_hint']:.1f} |"
        )
    imp_lines = ["| Feature | MAE increase when shuffled |", "|---------|----------------------------|"]
    for name, delta in study["importance"]:
        imp_lines.append(f"| {name} | {delta:.4f} |")
    abl_lines = [
        "| Feature set | Runtime MAE (ms) | R² | Selection regret | Feature ms |",
        "|-------------|------------------|----|------------------|------------|",
    ]
    for row in study["ablation"]:
        abl_lines.append(
            f"| {row['features']} | {row['mae_ms']:.3f} | {row['r2']:.3f} | {row['regret']:.2f} | "
            f"{row.get('feature_ms', 0.0):.3f} |"
        )
    err_lines = ["| Family | Graphs | Runtime MAE (ms) | R² |", "|--------|--------|------------------|----|"]
    for row in study.get("family_errors", []):
        err_lines.append(f"| {row['family']} | {int(row['graphs'])} | {row['mae_ms']:.3f} | {row['r2']:.3f} |")
    bfs_rows = study.get("bfs_unweighted", [])
    bfs_note = "No unweighted graphs were timed."
    if bfs_rows:
        bfs_med = statistics.median(r["bfs_ms"] for r in bfs_rows)
        heap_med = statistics.median(r["heap_ms"] for r in bfs_rows)
        bfs_note = (
            f"{len(bfs_rows)} unweighted graphs. Median BFS {bfs_med:.3f} ms, "
            f"median heap Dijkstra {heap_med:.3f} ms."
        )
    zero_rows = study.get("zero_one", [])
    zero_note = "No 0-1 weighted graphs were timed."
    if zero_rows:
        zo_med = statistics.median(r["zero_one_ms"] for r in zero_rows)
        heap_zo = statistics.median(r["heap_ms"] for r in zero_rows)
        zero_note = (
            f"{len(zero_rows)} graphs with weights in {{0, 1}}. "
            f"Median 0-1 BFS {zo_med:.3f} ms, median heap Dijkstra {heap_zo:.3f} ms."
        )
    tree = next(r for r in study["instance_selection"] if r["selector"] == "decision_tree")
    conf = tree.get("confusion") or {}
    conf_lines = ["| True \\ Pred | " + " | ".join(sorted({k for row in conf.values() for k in row})) + " |"]
    if conf:
        labels = sorted({k for row in conf.values() for k in row} | set(conf))
        conf_lines = ["| True \\ Pred | " + " | ".join(labels) + " |", "|" + "|".join(["---"] * (len(labels) + 1)) + "|"]
        for truth in labels:
            conf_lines.append(
                "| " + truth + " | " + " | ".join(str(conf.get(truth, {}).get(pred, 0)) for pred in labels) + " |"
            )
    env = study.get("environment", {})

    inst = study["instance_scores"]
    best_runtime, _best_sp = min(((s, sp) for s, sp in inst if s.target == "runtime"), key=lambda item: item[0].mae)
    mean_runtime = next(s for s, _sp in inst if s.name == "median_baseline" and s.target == "runtime")
    h1 = best_runtime.r2 > 0.3 and best_runtime.mae < mean_runtime.mae
    counts = next(r for r in study["ablation"] if r["features"] == "counts_only")
    full = next(r for r in study["ablation"] if r["features"] == "structural_and_weights")
    h2 = full["mae_ms"] < counts["mae_ms"]
    inst_sel = study["instance_selection"]
    fixed = next(r for r in inst_sel if r["selector"] == "fixed_dijkstra_heap")
    learned = next(r for r in inst_sel if r["selector"] == "predict_then_select")
    gated = next(r for r in inst_sel if r["selector"] == "gated_predict_then_select")
    cheap = next(r for r in inst_sel if r["selector"] == "cheap_gated")
    aware = next(r for r in inst_sel if r["selector"] == "cost_aware")
    tree = next(r for r in inst_sel if r["selector"] == "decision_tree")
    oracle_row = next(r for r in inst_sel if r["selector"] == "oracle")
    h3 = learned["mean_runtime_ms"] < fixed["mean_runtime_ms"] and learned["sign_p"] < 0.05
    h6 = aware["median_e2e_ms"] < fixed["median_e2e_ms"]
    hold_lines = [
        "| Held-out family | Graphs | Fixed e2e ms | Cost-aware e2e ms | Learned regret | Cost-aware regret |",
        "|-----------------|--------|--------------|-------------------|----------------|-------------------|",
    ]
    for row in study["family_holdout"]:
        hold_lines.append(
            f"| {row['family']} | {int(row['graphs'])} | {row['fixed_e2e_ms']:.3f} | "
            f"{row['cost_aware_e2e_ms']:.3f} | {row['learned_regret']:.2f} | {row['cost_aware_regret']:.2f} |"
        )
    gap = fixed["mean_regret"] > 1.02
    fam = study["family_selection"]
    fam_learned = next(r for r in fam if r["selector"] == "predict_then_select")
    h4 = fam_learned["median_regret"] > learned["median_regret"]

    text = f"""# Learning-based algorithm selection for shortest paths

Measured study for the handbook *Machine Learning-Based Algorithmic Complexity Prediction and Algorithm Selection*. This is one local run, not a published result.

- Python {env.get('python', sys.version.split()[0])} on {env.get('os', platform.system())}
- CPU: {env.get('cpu', 'unknown')} ({env.get('cpu_count', os.cpu_count())} logical)
- RAM: {env.get('ram_gb', 'unknown')} GB
- NumPy: {env.get('numpy', 'unknown')}
- Timeout: {study.get('timeout_ms', TIMEOUT_MS):.0f} ms per algorithm run
- Graphs: Erdős–Rényi, Barabási–Albert, Watts–Strogatz, random geometric, grid, dense ER, low and high weight-bound sparse graphs, disconnected graphs, unweighted ER, directed negative-weight DAGs/potential graphs, and held-out edge lists in `data/raw/`
- Feasible set: BFS only when every weight is 1; 0-1 BFS on `{0, 1}` weights; heap Dijkstra, array Dijkstra, and Dial (when `C <= 50,000`) on nonnegative integer weights; Bellman–Ford and SPFA on every graph (including negative weights)
- Splits are by graph instance. Train/test under {SIZE_SPLIT} vertices; size shift uses graphs with at least {SIZE_SPLIT} vertices. Each graph is queried from a seed-derived source, not always vertex 0. Algorithm order is shuffled. Repeated timings of the same graph stay together.
- Timing uses {study.get('repeats', REPEATS)} repetitions. Batch end-to-end time charges feature extraction once and then solves {QUERY_BATCH} queries.

## Abstract

The question is whether graph features can predict the runtime and memory of feasible shortest-path algorithms well enough to choose one that beats a fixed Dijkstra implementation, after feature-extraction cost. On this machine, the best runtime model {"beat" if h1 else "did not beat"} a median baseline on unseen instances from familiar families ({best_runtime.name}, R² {best_runtime.r2:.2f}). Predict-then-select {"reduced" if h3 else "did not reduce"} mean runtime versus always using binary-heap Dijkstra. The cost-aware selector {"beat" if h6 else "did not beat"} fixed heap on end-to-end time. The oracle {"beat" if gap else "did not beat"} fixed heap on the instance split, measured by mean fixed-baseline regret, so a selection gap {"exists" if gap else "is still absent"}. Held-out geometric graphs were {"harder" if h4 else "not harder"} than new instances of familiar families, measured by selection regret.

## 1. Algorithms and complexity evidence

Log-log slopes are fit to median runtime against vertex count on Erdős–Rényi graphs with average degree near 4. A slope near 1 is consistent with roughly linear growth in V over this range when E grows with V. A slope near 2 is consistent with quadratic growth. Two or three sizes do not prove a Big-O bound.

{chr(10).join(growth_lines)}

### Unweighted BFS check

{bfs_note}

### 0-1 BFS check

{zero_note}

## 2. Prediction accuracy

Instance split: train and test are different graphs from the same non-geometric families and the small size band.

{score_table(study['instance_scores'])}

Size shift: models trained on graphs with fewer than {SIZE_SPLIT} vertices, tested on larger familiar-family graphs.

{score_table(study['size_scores'])}

**RQ1 / H1.** Useful accuracy means beating the median baseline with R² above 0.3 on the instance split. This run: {"supported" if h1 else "not supported"} (`{best_runtime.name}` MAE {best_runtime.mae:.3f} ms vs median baseline {mean_runtime.mae:.3f} ms).

**RQ2.** Memory scores are the rows whose target is `memory` in the same tables. Those models use tracemalloc peak. Process RSS is stored beside it in `observations.csv`.

Runtime relative MAE uses only points whose measured runtime is at least 0.02 ms.

**RQ3.** Shuffling a feature on the instance-split test and re-scoring the random-forest runtime model. Larger MAE increase means the model was using that column.

{chr(10).join(imp_lines)}

## 3. Algorithm selection

Speedup is median fixed-heap runtime divided by median selected runtime. Regret is selected runtime divided by the oracle runtime for that graph; 1.0 means the selector matched the fastest measured algorithm. End-to-end time adds feature extraction and inference. Full structural features (`clustering`, components, BFS depth) stay on the research predictors. Selection that must beat heap Dijkstra uses a cheap gate: unweighted graphs take BFS from the graph flag; other graphs extract counts and weights only.

### Unseen instances, familiar families

{sel_table(study['instance_selection'])}

### Larger graphs, familiar families

{sel_table(study['size_selection'])}

### Held-out geometric family

{sel_table(study['family_selection'])}

### Edge-list transfer

{sel_table(study['transfer_selection'])}

### Family holdout

Each row trains on the other familiar families with fewer than {SIZE_SPLIT} vertices and tests every graph of the held-out family.

{chr(10).join(hold_lines)}

**RQ4 / H3.** Predict-then-select versus always using heap Dijkstra on the instance split: {"supported" if h3 else "not supported"} (selected mean {learned['mean_runtime_ms']:.3f} ms, fixed mean {fixed['mean_runtime_ms']:.3f} ms, paired wins {int(learned['paired_wins'])}, losses {int(learned['paired_losses'])}, sign-test p {learned['sign_p']:.3f}, regret {learned['median_regret']:.2f}). Decision-tree label accuracy {tree.get('accuracy', 0.0):.2f}, macro precision {tree.get('macro_precision', 0.0):.2f}, macro recall {tree.get('macro_recall', 0.0):.2f}, macro F1 {tree.get('macro_f1', 0.0):.2f}.

{chr(10).join(conf_lines)}

Gated predict-then-select end-to-end {gated['median_e2e_ms']:.3f} ms versus fixed {fixed['median_e2e_ms']:.3f} ms. Cheap gate end-to-end {cheap['median_e2e_ms']:.3f} ms, regret {cheap['median_regret']:.2f}.

### Runtime error by family

{chr(10).join(err_lines)}

**RQ5 / H4.** Familiar-instance regret {learned['median_regret']:.2f} versus geometric-family regret {fam_learned['median_regret']:.2f}. {"Supported: the new family is harder." if h4 else "Not supported on this run: the held-out family was not harder by regret."} The family-holdout table repeats the test for Barabási–Albert, Watts–Strogatz, grid, and geometric graphs.

**RQ6.** Compare end-to-end milliseconds with the fixed selector, which pays no feature cost. This run: cost-aware selection {"beat" if h6 else "did not beat"} fixed heap ({aware['median_e2e_ms']:.3f} ms vs {fixed['median_e2e_ms']:.3f} ms). Batch end-to-end over {QUERY_BATCH} queries: cost-aware {aware['median_e2e_batch_ms']:.3f} ms, fixed {fixed['median_e2e_batch_ms']:.3f} ms. Mean fixed-baseline regret on the instance split is {fixed['mean_regret']:.2f}. The cost-aware selector keeps heap Dijkstra unless a cheap model, trained on `{', '.join(CHEAP)}`, predicts that BFS, 0-1 BFS, Dial, or Bellman–Ford saves more than the measured cheap-feature time.

The rule is: BFS on unweighted graphs; 0-1 BFS when every weight is 0 or 1; Dial when the weight bound is at most 2, average degree at most 8, and density under 0.08; otherwise heap Dijkstra. Array Dijkstra stays in the feasible set for learning but is not chosen by the hand rule on this CPython harness. The memory-constrained selector refuses an algorithm whose predicted memory exceeds heap Dijkstra's predicted memory. Full-feature predict-then-select remains the research selector; its end-to-end time still includes clustering and BFS depth.

## 4. Ablation

{chr(10).join(abl_lines)}

**H2.** Structural and weight features versus vertex/edge counts only: {"supported" if h2 else "not supported"} (MAE {full['mae_ms']:.3f} ms vs {counts['mae_ms']:.3f} ms).

## 5. Threats to validity

- Graph sizes stay local-PC scale, including a sparse 800-vertex band. Slopes can change at DIMACS scale.
- Linear size-shift error can grow on that larger band. Read the size-shift table beside the instance-split scores.
- {study.get('repeats', REPEATS)} repetitions in this run. Pass `--repeats 20` for the handbook range. The IQR column shows timing noise.
- A run slower than {study.get('timeout_ms', TIMEOUT_MS):.0f} ms is marked timeout and left out of selection.
- Memory is reported as tracemalloc peak and process RSS.
- Held-out edge lists in `data/raw/` include provenance in `PROVENANCE.md`. Network Repository and DIMACS archives are not bundled.
- Negative undirected weights are omitted: an undirected negative edge is a negative cycle of length 2.
- BFS is a different problem (hop count). It enters the feasible set only for unit weights, where hop count and weighted distance coincide.
- 0-1 BFS enters the feasible set only when every weight is 0 or 1.
- Full feature extraction uses one BFS for depth and a sampled clustering pass. The cheap gate skips those passes. Neither path computes all-pairs weighted distances.
- No second machine was available.

## 6. Conclusion

The portfolio mixes sparse, dense, low and high weight-bound, disconnected, and unweighted graphs so the oracle can beat fixed heap Dijkstra. Full-feature selection can win on algorithm time and still lose after clustering and BFS depth. The cost-aware selector keeps heap Dijkstra unless the predicted saving is larger than the cheap-feature cost. Batch queries charge that feature cost once. The same pipeline is the one to rerun when a sampled real network is dropped in as an edge list.
"""
    write_scaling_svg(study["growth"], out_dir / "scaling.svg")
    write_regret_svg(study["instance_selection"], out_dir / "regret.svg")
    text += "\n## Visuals\n\n- `results/scaling.svg` — log-log runtime scaling curves\n- `results/regret.svg` — end-to-end runtime and regret comparison across selectors\n"
    path = out_dir / "PAPER.md"
    path.write_text(text, encoding="utf-8")
    return path


def execute(
    out_dir: Path,
    seed: int = 1,
    repeats: int = REPEATS,
    timeout_ms: float = TIMEOUT_MS,
    scale: str = "standard",
    save_model: Path | None = None,
) -> Path:
    graphs = portfolio(seed=seed, scale=scale) + portfolio(seed=seed + 1, scale=scale)
    raw_dir = Path(__file__).resolve().parents[2] / "data" / "raw"
    if raw_dir.exists():
        for path in sorted(raw_dir.glob("*.txt")):
            graphs.append(load_edge_list(str(path), graph_id=path.stem))
    cases = build_cases(graphs, repeats=repeats, timeout_ms=timeout_ms)
    bad = [
        c.graph.graph_id
        for c in cases
        if (not c.runtime) or (not all(c.correct.values()))
    ]
    if bad:
        raise RuntimeError(f"correctness failed: {bad}")
    train, instance_test, size_test, family_test, transfer = split_cases(cases, seed=seed)

    if save_model is not None:
        all_small = train + instance_test
        cheap_time = LinearLog().fit(*_xy(all_small, CHEAP, "runtime"))
        full_time = LinearLog().fit(*_xy(all_small, FULL, "runtime"))
        overhead = statistics.median(c.cheap_feature_ms for c in all_small) if all_small else 0.0
        save_bundle(
            {
                "cheap_time": cheap_time,
                "full_time": full_time,
                "cheap_names": CHEAP,
                "full_names": FULL,
                "overhead_ms": overhead,
            },
            save_model,
        )

    study = {
        "cases": cases,
        "growth": growth_table(cases),
        "instance_scores": _eval_models(_fit_trio(train, FULL, "runtime"), instance_test, FULL, "runtime")
        + _eval_models(_fit_trio(train, FULL, "memory"), instance_test, FULL, "memory"),
        "size_scores": _eval_models(_fit_trio(train, FULL, "runtime"), size_test, FULL, "runtime")
        + _eval_models(_fit_trio(train, FULL, "memory"), size_test, FULL, "memory"),
        "instance_selection": evaluate_selectors(train, instance_test, FULL),
        "size_selection": evaluate_selectors(train, size_test, FULL),
        "family_selection": evaluate_selectors(train, family_test, FULL),
        "transfer_selection": evaluate_selectors(train, transfer or instance_test[:1], FULL),
        "family_holdout": family_holdout(cases),
        "ablation": ablation(train, instance_test),
        "importance": permutation_importance(train, instance_test),
        "family_errors": family_errors(train, instance_test),
        "bfs_unweighted": bfs_unweighted_table(cases),
        "zero_one": zero_one_table(cases),
        "environment": environment_record(),
        "repeats": repeats,
        "timeout_ms": timeout_ms,
        "scale": scale,
    }
    return write_outputs(study, out_dir)
