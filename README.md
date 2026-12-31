# Algorithm complexity research

Learning-based **shortest-path algorithm selection**, from `algorithm_complexity_research_handbook.md`.

The system generates graphs, keeps only algorithms that are valid for that graph, measures runtime, tracemalloc memory, and process RSS, and compares a learned selector with a fixed algorithm, a hand-written rule, a cost-aware selector, and an oracle. The cost-aware selector keeps heap Dijkstra unless a cheap model predicts that another feasible algorithm saves more time than feature extraction costs.

| Algorithm | When it is allowed | Complexity used as a hint |
|-----------|--------------------|---------------------------|
| BFS | Every weight is 1 | O(V+E) hops |
| 0-1 BFS | Every weight is 0 or 1 | O(V+E) |
| Dijkstra, binary heap | Nonnegative weights | O((V+E) log V) |
| Dijkstra, array scan | Nonnegative weights | O(V²+E) |
| Dial | Nonnegative integer weights (`C <= 50,000`) | O(E+VC) |
| Bellman–Ford | Any weights; rejects a reachable negative cycle | O(VE) |
| SPFA | Any weights; queue-based Bellman–Ford | O(E)–O(VE) |

## Run

```bash
cd algorithm-complexity-research
PYTHONPATH=src python -m algoselect --seed 1 --save-model results/selector.pkl
PYTHONPATH=src python -m algoselect --inspect data/raw/heldout_road.txt --load-model results/selector.pkl
PYTHONPATH=src python -m algoselect --inspect-er 40
PYTHONPATH=src python -m algoselect --scale large --repeats 5
python -m pytest -q
```

`results/PAPER.md` is the measured write-up (prediction, selection regret, paired wins, family holdout, ablation, threats). `results/observations.csv` keeps every timing repetition, including graph stats, RSS, timeout status, query source, and the environment record.

Graph families are Erdős–Rényi, Barabási–Albert, Watts–Strogatz, random geometric, and grid. The portfolio also includes high weight bounds, isolated vertices, 0-1 weighted graphs, and a sparse 800-vertex band. `--inspect` loads one `u v w` edge list, prints feasible algorithms, and checks that those algorithms agree. `data/raw/*.txt` are held-out edge lists, not training graphs. Provenance is in `data/raw/PROVENANCE.md`. Network Repository and DIMACS graphs are not bundled. Default timing uses 5 repetitions. Pass `--repeats 20` for the handbook range. Pass `--timeout-ms` to change the per-run cap.

## Layout

```
src/algoselect/
  algorithms.py   shortest paths, including 0-1 BFS
  graphs.py       generators and edge-list loader
  features.py     full structure/weights, plus a cheap counts-and-weights extract
  benchmark.py    feasibility, timing, tracemalloc, RSS, timeout
  learn.py        median, linear, forest, decision tree
  selection.py    fixed, rule, cheap gate, cost-aware, predict-then-select, memory cap, oracle
  study.py        experiments and PAPER.md
```
