"""Zero-dependency SVG visualizations for runtime scaling and selector regret."""
from __future__ import annotations

import math
from pathlib import Path
from xml.sax.saxutils import escape

PALETTE = ["#2563eb", "#e11d48", "#16a34a", "#ea580c", "#9333ea", "#0891b2", "#ca8a04"]


def write_scaling_svg(growth_rows: list[dict], path: Path) -> Path:
    """Render log-log runtime vs V scaling curves as a standalone SVG."""
    w, h = 760, 400
    pad_l, pad_r, pad_t, pad_b = 70, 160, 42, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    pts_all: list[tuple[float, float]] = []
    series: list[tuple[str, list[tuple[float, float]], float]] = []
    for row in growth_rows:
        pts = [
            (math.log10(max(1.0, float(n))), math.log10(max(1e-4, float(t))))
            for n, t in zip(row["sizes"], row["times"])
        ]
        if pts:
            series.append((row["algorithm"], pts, float(row["loglog_slope"])))
            pts_all.extend(pts)

    if not pts_all:
        path.write_text("<svg xmlns='http://www.w3.org/2000/svg' width='400' height='80'><text x='20' y='45'>No scaling data</text></svg>", encoding="utf-8")
        return path

    xmin = min(p[0] for p in pts_all)
    xmax = max(p[0] for p in pts_all) or xmin + 1.0
    ymin = min(p[1] for p in pts_all)
    ymax = max(p[1] for p in pts_all) or ymin + 1.0
    if xmax == xmin:
        xmax += 1.0
    if ymax == ymin:
        ymax += 1.0

    def sx(x: float) -> float:
        return pad_l + ((x - xmin) / (xmax - xmin)) * pw

    def sy(y: float) -> float:
        return pad_t + ph - ((y - ymin) / (ymax - ymin)) * ph

    elems = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='background:#ffffff;font-family:system-ui,sans-serif'>",
        f"<text x='{pad_l}' y='26' font-size='15' font-weight='700' fill='#0f172a'>Shortest-Path Runtime Scaling (log10 ms vs log10 V)</text>",
        f"<line x1='{pad_l}' y1='{pad_t + ph}' x2='{pad_l + pw}' y2='{pad_t + ph}' stroke='#cbd5e1' stroke-width='1.5'/>",
        f"<line x1='{pad_l}' y1='{pad_t}' x2='{pad_l}' y2='{pad_t + ph}' stroke='#cbd5e1' stroke-width='1.5'/>",
        f"<text x='{pad_l + pw / 2}' y='{h - 14}' text-anchor='middle' font-size='12' fill='#475569'>log10(V)</text>",
        f"<text x='18' y='{pad_t + ph / 2}' text-anchor='middle' font-size='12' fill='#475569' transform='rotate(-90 18 {pad_t + ph / 2})'>log10(ms)</text>",
    ]

    for i in range(5):
        frac = i / 4
        xv = xmin + frac * (xmax - xmin)
        yv = ymin + frac * (ymax - ymin)
        elems.append(f"<text x='{sx(xv):.1f}' y='{pad_t + ph + 18}' text-anchor='middle' font-size='10' fill='#64748b'>{xv:.2f}</text>")
        elems.append(f"<text x='{pad_l - 8}' y='{sy(yv) + 4:.1f}' text-anchor='end' font-size='10' fill='#64748b'>{yv:.2f}</text>")

    for idx, (algo, pts, slope) in enumerate(series):
        color = PALETTE[idx % len(PALETTE)]
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        elems.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='2.5'/>")
        for x, y in pts:
            elems.append(f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='3.5' fill='{color}'/>")
        ly = pad_t + 16 + idx * 22
        elems.append(f"<rect x='{pad_l + pw + 14}' y='{ly - 9}' width='12' height='12' rx='2' fill='{color}'/>")
        elems.append(f"<text x='{pad_l + pw + 32}' y='{ly + 1}' font-size='11' fill='#0f172a'>{escape(algo)} ({slope:.2f})</text>")

    elems.append("</svg>")
    path.write_text("\n".join(elems), encoding="utf-8")
    return path


def write_regret_svg(selector_rows: list[dict], path: Path, title: str = "End-to-End Runtime by Selector (ms)") -> Path:
    """Render a horizontal bar chart comparing median end-to-end runtime across selectors."""
    w, h = 760, max(240, 70 + len(selector_rows) * 32)
    pad_l, pad_r, pad_t = 195, 75, 44
    pw = w - pad_l - pad_r
    max_val = max((float(r["median_e2e_ms"]) for r in selector_rows), default=1.0) or 1.0

    elems = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='background:#ffffff;font-family:system-ui,sans-serif'>",
        f"<text x='20' y='26' font-size='15' font-weight='700' fill='#0f172a'>{escape(title)}</text>",
    ]
    for idx, row in enumerate(selector_rows):
        y = pad_t + idx * 30
        val = float(row["median_e2e_ms"])
        bw = (val / max_val) * pw
        name = str(row["selector"])
        color = "#16a34a" if name == "oracle" else "#0f172a" if name == "fixed_dijkstra_heap" else "#2563eb"
        elems.append(f"<text x='{pad_l - 10}' y='{y + 15}' text-anchor='end' font-size='11' fill='#334155'>{escape(name)}</text>")
        elems.append(f"<rect x='{pad_l}' y='{y + 2}' width='{max(2.0, bw):.1f}' height='18' rx='4' fill='{color}'/>")
        elems.append(f"<text x='{pad_l + bw + 8:.1f}' y='{y + 15}' font-size='11' fill='#0f172a'>{val:.3f} ms (regret {row['mean_regret']:.2f})</text>")
    elems.append("</svg>")
    path.write_text("\n".join(elems), encoding="utf-8")
    return path
