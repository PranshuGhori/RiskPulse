"""Minimal, deterministic SVG line charts for experiment reports (no plotting dependency).

Byte-identical output for identical input, so a regenerated report diffs cleanly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from xml.sax.saxutils import escape

PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b")
DASHES = ("", "6 3", "2 3", "8 3 2 3", "", "6 3")
W, H = 760, 360
LEFT, RIGHT, TOP, BOTTOM = 64, 170, 40, 48


def line_chart(
    series: Mapping[str, Sequence[tuple[float, float | None]]],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    y_range: tuple[float, float] | None = None,
    markers: Sequence[tuple[float, str]] = (),
    bands: Sequence[tuple[float, float, str]] = (),
    y_format: str = "{:.2f}",
) -> str:
    """Lines (``None`` breaks a line), vertical markers and shaded x-bands, as SVG text."""
    xs = [x for pts in series.values() for x, _ in pts]
    ys = [y for pts in series.values() for _, y in pts if y is not None]
    x0, x1 = min(xs), max(xs)
    y0, y1 = y_range if y_range else (min(ys), max(ys))
    if y1 == y0:
        y1 = y0 + 1.0
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def sx(x: float) -> float:
        return LEFT + (x - x0) / (x1 - x0 or 1) * pw

    def sy(y: float) -> float:
        return TOP + (1 - (y - y0) / (y1 - y0)) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        f'<text x="{W / 2:.1f}" y="22" text-anchor="middle" font-size="14" '
        f'font-weight="bold">{escape(title)}</text>',
    ]
    for a, b, label in bands:
        out.append(
            f'<rect x="{sx(a):.1f}" y="{TOP}" width="{sx(b) - sx(a):.1f}" height="{ph}" '
            f'fill="#f2e6c9" opacity="0.7"/><text x="{(sx(a) + sx(b)) / 2:.1f}" '
            f'y="{TOP + 14}" text-anchor="middle" fill="#7a5c00">{escape(label)}</text>'
        )
    for i in range(6):  # y grid
        v = y0 + (y1 - y0) * i / 5
        out.append(
            f'<line x1="{LEFT}" x2="{LEFT + pw}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" '
            f'stroke="#e5e5e5"/><text x="{LEFT - 6}" y="{sy(v) + 4:.1f}" '
            f'text-anchor="end">{escape(y_format.format(v))}</text>'
        )
    out.extend(  # x ticks
        f'<text x="{sx(x):.1f}" y="{TOP + ph + 16}" text-anchor="middle">{x:g}</text>'
        for x in sorted(set(xs))
    )
    for x, label in markers:
        out.append(
            f'<line x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{TOP}" y2="{TOP + ph}" '
            f'stroke="#555" stroke-dasharray="4 3"/><text x="{sx(x) + 4:.1f}" '
            f'y="{TOP + ph - 6}" fill="#555">{escape(label)}</text>'
        )
    out.append(f'<rect x="{LEFT}" y="{TOP}" width="{pw}" height="{ph}" fill="none" stroke="#999"/>')
    for k, (name, pts) in enumerate(series.items()):
        color, dash = PALETTE[k % len(PALETTE)], DASHES[k % len(DASHES)]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        seg: list[str] = []
        for x, y in [*pts, (x1 + 1, None)]:
            if y is None:
                if len(seg) > 1:
                    out.append(
                        f'<polyline points="{" ".join(seg)}" fill="none" stroke="{color}" '
                        f'stroke-width="2"{dash_attr}/>'
                    )
                seg = []
                continue
            seg.append(f"{sx(x):.1f},{sy(y):.1f}")
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{color}"/>')
        ly = TOP + 10 + 20 * k
        out.append(
            f'<line x1="{W - RIGHT + 12}" x2="{W - RIGHT + 40}" y1="{ly}" y2="{ly}" '
            f'stroke="{color}" stroke-width="2"{dash_attr}/><text x="{W - RIGHT + 46}" '
            f'y="{ly + 4}">{escape(name)}</text>'
        )
    out += [
        f'<text x="{LEFT + pw / 2:.1f}" y="{H - 10}" text-anchor="middle">{escape(xlabel)}</text>',
        f'<text transform="translate(16,{TOP + ph / 2:.1f}) rotate(-90)" '
        f'text-anchor="middle">{escape(ylabel)}</text>',
        "</svg>",
    ]
    return "\n".join(out) + "\n"
