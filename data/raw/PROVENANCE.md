# Held-out edge lists

These graphs are loaded at study time and are excluded from training. They are local stand-ins in the handbook edge-list format, not Network Repository or DIMACS downloads.

| File | Source | License | Date | Format | Preprocessing |
|------|--------|---------|------|--------|---------------|
| `sample_edge_list.txt` | Hand-written sample | Project sample | 2026-12 | `u v w` | None |
| `heldout_units.txt` | Hand-written unit-weight path/mesh | Project sample | 2026-12 | `u v w` | None |
| `heldout_social.txt` | Hand-written sparse social-like graph | Project sample | 2026-12 | `u v w` | None |
| `heldout_road.txt` | Hand-written road-like corridors | Project sample | 2026-12 | `u v w` | None |
| `heldout_er_sparse.txt` | `erdos_renyi(90, 3, seed=91, weight_hi=20)` | Generated locally | 2026-12-28 | `u v w` | Undirected edges written once |
| `heldout_grid.txt` | `grid_graph(100, seed=92, weight_hi=12)` | Generated locally | 2026-12-28 | `u v w` | Undirected edges written once |

Drop a sampled Network Repository or DIMACS graph into this folder as `u v w` after recording the same provenance fields.
