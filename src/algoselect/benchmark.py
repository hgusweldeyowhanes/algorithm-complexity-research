"""Feasibility, timing, and memory measurement. Timing and memory are separate calls."""
from __future__ import annotations

import os
import platform
import random
import sys
import time
import tracemalloc
from dataclasses import dataclass
from math import inf, isclose

from algoselect.algorithms import (
    bellman_ford,
    bfs_shortest_paths,
    dial,
    dijkstra_array,
    dijkstra_heap,
    spfa,
    zero_one_bfs,
)
from algoselect.graphs import GraphInstance

# Soft cap: a finished run slower than this is marked timeout and left out of selection.
DEFAULT_TIMEOUT_MS = 750.0
DIAL_MAX_WEIGHT = 50_000


def environment_record() -> dict[str, str]:
    ram = _ram_gb()
    return {
        "python": sys.version.split()[0],
        "os": f"{platform.system()} {platform.release()}",
        "cpu": platform.processor() or platform.machine() or "unknown",
        "cpu_count": str(os.cpu_count() or 0),
        "ram_gb": f"{ram:.1f}" if ram else "unknown",
        "numpy": _pkg_version("numpy"),
    }


def _pkg_version(name: str) -> str:
    try:
        module = __import__(name)
        return str(getattr(module, "__version__", "unknown"))
    except ImportError:
        return "missing"


def _ram_gb() -> float | None:
    if sys.platform == "win32":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return status.ullTotalPhys / (1024 ** 3)
        except (AttributeError, OSError, ValueError):
            return None
        return None
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page = os.sysconf("SC_PAGE_SIZE")
        return (pages * page) / (1024 ** 3)
    except (AttributeError, OSError, ValueError):
        return None


def rss_kb() -> float:
    """Current process resident set. Separate from tracemalloc Python allocations."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            getter = getattr(psapi, "GetProcessMemoryInfo", None) or getattr(
                kernel32, "K32GetProcessMemoryInfo", None
            )
            if getter is None:
                return 0.0
            getter.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            getter.restype = wintypes.BOOL
            ok = getter(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
            if ok:
                return counters.WorkingSetSize / 1024.0
        except (AttributeError, OSError, ValueError):
            return 0.0
        return 0.0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return usage / 1024.0
        return float(usage)
    except (ImportError, AttributeError, ValueError):
        return 0.0


def feasible(graph: GraphInstance) -> list[str]:
    """Algorithms that solve the same task as the graph's weights allow."""
    weights = [w for _u, _v, w in graph.edges] or [1]
    nonnegative = min(weights) >= 0
    max_w = max(weights)
    integer = all(float(w).is_integer() for w in weights)
    names: list[str] = []
    if graph.unweighted and all(w == 1 for w in weights):
        names.append("bfs")
    if nonnegative and integer and max_w <= 1:
        names.append("zero_one_bfs")
    if nonnegative:
        names.append("dijkstra_heap")
        names.append("dijkstra_array")
        if integer and max_w <= DIAL_MAX_WEIGHT:
            names.append("dial")
    names.append("bellman_ford")
    names.append("spfa")
    return names


def run_algorithm(
    name: str,
    graph: GraphInstance,
    source: int = 0,
    *,
    weight_bound: int | None = None,
) -> list[float]:
    if name == "bfs":
        return bfs_shortest_paths(graph.adj, source)
    if name == "zero_one_bfs":
        return zero_one_bfs(graph.adj, source)
    if name == "dijkstra_heap":
        return dijkstra_heap(graph.adj, source)
    if name == "dijkstra_array":
        return dijkstra_array(graph.adj, source)
    if name == "bellman_ford":
        return bellman_ford(graph.n, graph.edges, source)
    if name == "spfa":
        return spfa(graph.adj, source)
    if name == "dial":
        if weight_bound is not None:
            bound = weight_bound
        elif graph.weight_bound is not None:
            bound = graph.weight_bound
        else:
            bound = int(max((w for _u, _v, w in graph.edges), default=0))
        return dial(graph.adj, source, bound)
    raise KeyError(name)


def results_match(actual: list[float], expected: list[float], tolerance: float = 1e-9) -> bool:
    if len(actual) != len(expected):
        return False
    for a, e in zip(actual, expected):
        if a == inf and e == inf:
            continue
        if a == inf or e == inf:
            return False
        if not isclose(a, e, rel_tol=tolerance, abs_tol=tolerance):
            return False
    return True


def measure_runtime_ms(fn, repeats: int = 3) -> list[float]:
    fn()
    samples: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1_000_000)
    return samples


def measure_peak_kb(fn) -> float:
    tracemalloc.start()
    try:
        fn()
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def measure_rss_kb(fn) -> float:
    before = rss_kb()
    fn()
    after = rss_kb()
    return max(before, after)


@dataclass
class Observation:
    graph_id: str
    graph_family: str
    seed: int
    vertices: int
    edges: int
    density: float
    average_degree: float
    degree_variance: float
    weight_mean: float
    weight_std: float
    algorithm: str
    run: int
    runtime_ms: float
    peak_memory_kb: float
    peak_rss_kb: float
    correct: bool
    source: int = 0
    status: str = "ok"
    environment: str = ""


def _graph_stats(graph: GraphInstance) -> tuple[float, float, float, float, float]:
    n = graph.n
    edges = graph.edge_count
    max_possible = n * (n - 1) if graph.directed else n * (n - 1) / 2
    density = edges / max_possible if max_possible else 0.0
    degrees = [len(nbrs) for nbrs in graph.adj]
    avg = sum(degrees) / n if n else 0.0
    var = sum((d - avg) ** 2 for d in degrees) / n if n else 0.0
    edge_sample = graph.edges if graph.directed else graph.edges[::2]
    weights = [w for _u, _v, w in edge_sample] or [0]
    mean = sum(weights) / len(weights)
    wvar = sum((w - mean) ** 2 for w in weights) / len(weights)
    return density, avg, var, mean, wvar ** 0.5


def benchmark_graph(
    graph: GraphInstance,
    *,
    repeats: int = 5,
    source: int = 0,
    timeout_ms: float = DEFAULT_TIMEOUT_MS,
) -> list[Observation]:
    names = feasible(graph)
    env = environment_record()
    env_text = ";".join(f"{k}={v}" for k, v in env.items())
    density, avg, var, wmean, wstd = _graph_stats(graph)
    bound = graph.weight_bound if graph.weight_bound is not None else int(max((w for _u, _v, w in graph.edges), default=0))
    reference_name = "dijkstra_heap" if "dijkstra_heap" in names else ("spfa" if "spfa" in names else names[0])
    t0 = time.perf_counter()
    reference = run_algorithm(reference_name, graph, source, weight_bound=bound)
    ref_ms = (time.perf_counter() - t0) * 1000.0
    order = list(names)
    random.Random(graph.seed + source).shuffle(order)
    rows: list[Observation] = []
    for name in order:
        t0 = time.perf_counter()
        distances = run_algorithm(name, graph, source, weight_bound=bound)
        first_ms = (time.perf_counter() - t0) * 1000.0
        timed_out = first_ms > timeout_ms or ref_ms > timeout_ms
        if name == "bfs":
            hop_ref = dijkstra_heap(graph.adj, source) if "dijkstra_heap" in names else bfs_shortest_paths(graph.adj, source)
            correct = (not timed_out) and results_match(distances, hop_ref)
        elif reference_name == "bfs":
            correct = not timed_out
        else:
            correct = (not timed_out) and results_match(distances, reference)
        if timed_out:
            samples = [first_ms]
            peak = 0.0
            rss = rss_kb()
            status = "timeout"
        else:
            samples = measure_runtime_ms(lambda n=name: run_algorithm(n, graph, source, weight_bound=bound), repeats=repeats)
            if any(sample > timeout_ms for sample in samples):
                status = "timeout"
                correct = False
            else:
                status = "ok"
            peak = measure_peak_kb(lambda n=name: run_algorithm(n, graph, source, weight_bound=bound))
            rss = measure_rss_kb(lambda n=name: run_algorithm(n, graph, source, weight_bound=bound))
        for i, sample in enumerate(samples):
            rows.append(
                Observation(
                    graph_id=graph.graph_id,
                    graph_family=graph.family,
                    seed=graph.seed,
                    vertices=graph.n,
                    edges=graph.edge_count,
                    density=density,
                    average_degree=avg,
                    degree_variance=var,
                    weight_mean=wmean,
                    weight_std=wstd,
                    algorithm=name,
                    run=i,
                    runtime_ms=sample,
                    peak_memory_kb=peak,
                    peak_rss_kb=rss,
                    correct=correct,
                    source=source,
                    status=status,
                    environment=env_text,
                )
            )
    return rows
