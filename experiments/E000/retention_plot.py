"""Draw the frozen validation sweep with a standard-library SVG writer."""

import argparse
import json
from pathlib import Path


def plot(path):
    data = json.loads(path.read_text())
    rows = list(data["summary"].items())
    svg = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 420" width="800" height="420">
    <rect width="800" height="420" fill="#f7faf9"/>
    <g font-family="Helvetica,Arial,sans-serif" fill="#17354a">
    <text x="40" y="40" font-weight="bold" font-size="23">E000.3  ·  Delayed recall beyond training length</text>
    <text x="40" y="69" font-size="15">Frozen TITANS-MAC   /   Final digit accuracy   /   Validation only</text>"""
    ]
    for pct in range(0, 101, 25):
        y = 335 - 2.1 * pct
        color = "#b34820" if pct == 25 else "#cbdadd"
        svg.append(f'<path d="M80 {y}H750" stroke="{color}" stroke-dasharray="5 4"/>')
        svg.append(f'<text x="68" y="{y + 5}" text-anchor="end" font-size="14">{pct}%</text>')
    points = []
    for i, (length, row) in enumerate(rows):
        x = 125 + 145 * i
        y = 335 - 210 * row["accuracy"]
        err = 210 * row["quartet_se"]
        points.append(f"{x},{y}")
        svg.append(f'<path d="M{x} {y - err}v{2 * err}" stroke="#08726b" stroke-width="3"/>')
        svg.append(f'<circle cx="{x}" cy="{y}" r="6" fill="#08726b"/>')
        svg.append(
            f'<text x="{x}" y="{y - err - 14}" font-weight="bold" text-anchor="middle">{row["accuracy"]:.1%}</text>'
        )
        svg.append(f'<text x="{x}" y="360" text-anchor="middle">{int(length):,}</text>')
    svg.append(
        f'<polyline points="{" ".join(points)}" stroke="#08726b" stroke-width="2.5" fill="none"/>'
    )
    svg.append(
        f'<text x="40" y="395" font-size="14">Symbols per example · Trained at 64 · Orange = reset · Bars = ±1 SE across {len(data["quartets"])} quartets</text></g></svg>'
    )
    path.with_suffix(".svg").write_text("\n".join(svg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    plot(parser.parse_args().path)
