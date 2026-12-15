"""Summarize only committed E000 metrics using the standard library."""

import argparse
import hashlib
import json
import math
import statistics
from collections import defaultdict
from html import escape
from pathlib import Path


def read_run(folder):
    spec = json.loads((folder / "run.json").read_text())
    for ref in json.loads((folder / "checkpoints.json").read_text()):
        path = folder / ref["file"]
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]:
            break
    else:
        raise ValueError(f"no usable checkpoint in {folder}")
    validation = []
    peak = 0
    nll, targets = 0.0, 0
    with (folder / "metrics.jsonl").open("rb") as f:
        while f.tell() < ref["offset"]:
            line = f.readline()
            if not line:
                raise ValueError("missing metric entries")
            r = json.loads(line)
            if r["kind"] == "validation":
                r["train_bits"] = nll / targets / math.log(2)
                nll, targets = 0.0, 0
                validation.append(r)
            else:
                nll += r["loss"] * r["n"]
                targets += r["n"]
                peak = max(peak, r["mps_bytes"] or 0)
    if (folder / "test.json").exists():
        test = json.loads((folder / "test.json").read_text())
        if test["checkpoint"] != ref:
            raise ValueError("test belongs to different checkpoint")
        validation.append(
            {
                **test,
                "epoch": "test",
                "targets": validation[-1]["targets"],
                "seconds": validation[-1]["seconds"],
            }
        )
    return spec, validation, peak, ref


def plot(rows, key):
    lines = []
    for mode, color in [("normal", "#007970"), ("reset", "#b64b1a")]:
        points = [
            (25 + 295 * x["targets"] / rows[-1]["targets"], 110 - 100 * x[mode][key])
            for x in rows
            if mode in x
        ]
        if points:
            pairs = " ".join(f"{x},{y}" for x, y in points)
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{pairs}"/>'
            )
            lines.extend(f'<circle fill="{color}" cx="{x}" cy="{y}" r="3"/>' for x, y in points)
    return f"""<svg viewBox="0 0 340 135" width="340" role="img" aria-label="{key} accuracy by training exposure">
    <path d="M25 10V110H320 M25 85H320" fill="none" stroke="#a6b2ba" stroke-dasharray="3"/>
    <g font-size="11"><text x="0" y="14">1.0</text><text x="0" y="88">.25</text>
    <text x="24" y="126">0</text><text x="250" y="126">{rows[-1]["targets"]:,}</text></g>{"".join(lines)}</svg>"""


def report(root):
    html = [
        """<!doctype html><meta charset="utf-8"><title>E000 artificial recall</title>
    <style>a{color:#005e62}body{max-width:1100px;margin:auto;padding:2em;color:#193346;font:16px system-ui}
    section{border-top:2px solid #d1dfdf;margin-top:2em}td,th{text-align:right;padding:6px}
    th{background:#eaf3f5}b{color:#007970}i{color:#b64b1a}</style>
    <h1>E000 · Synthetic sequence benchmark</h1>
    <p>Validation accuracy by training symbols. Left is position 6, right is the last symbol.
    <b>Normal</b> and <i>segment reset</i>. Dashed line at 25%. Random runs have no query.
    SE uses independent quartets. Bits use the entire vocabulary. Test rows appear only after explicit evaluation.</p>"""
    ]
    overview = [
        "<h2>Latest validation by run</h2><table><tr><th>Run</th><th>Epoch</th><th>Final digit</th><th>Reset</th><th>Paired gain ± SE (pp)</th></tr>"
    ]
    groups = defaultdict(list)
    for index in sorted(root.glob("*/checkpoints.json")):
        spec, rows, peak, ref = read_run(index.parent)
        title = escape(index.parent.name)
        html.append(
            f"<section id='{title}'><h2>{title}</h2>Step {ref['step']} · {spec['params']:,} parameters · {spec['state']:,} state elements/stream"
        )
        if peak:
            html.append(f" · maximum sampled MPS allocation {peak / 2**20:.1f} MiB")
        if not rows:
            html.append("<p>No completed validation.</p></section>")
            continue
        vals = [r for r in rows if r["epoch"] != "test"]
        last = vals[-1]
        gain, reset = "—", "—"
        if "reset" in last:
            reset = f"{last['reset']['final']:.2%}"
            delta = [
                100 * (x - y)
                for x, y in zip(last["normal"]["groups"], last["reset"]["groups"], strict=True)
            ]
            gain = f"{statistics.mean(delta):+.2f} ± {statistics.stdev(delta) / math.sqrt(len(delta)):.2f}"
        overview.append(
            f"""<tr><td><a href="#{title}">{title}</a></td><td>{last["epoch"]}/{spec["budget"]["epochs"]}</td><td>{last["normal"]["final"]:.2%}</td><td>{reset}</td><td>{gain}</td></tr>"""
        )
        html.append("<p>" + plot(vals, "local") + plot(vals, "final") + "</p>")
        html.append(
            "<table><tr>"
            + "".join(
                f"<th>{x}</th>"
                for x in [
                    "Epoch",
                    "Mode",
                    "Local",
                    "Final",
                    "SE",
                    "Final bits",
                    "All bits",
                    "Train bits",
                    "Train s",
                    "Symbols/s",
                ]
            )
            + "</tr>"
        )
        for r in rows:
            for mode in ("normal", "reset"):
                if mode not in r:
                    continue
                x = r[mode]
                cells = [
                    r["epoch"],
                    mode,
                    f"{x['local']:.1%}",
                    f"{x['final']:.1%}",
                    f"{x['quartet_se']:.1%}",
                    f"{x['final_bits']:.3f}",
                    f"{x['bits']:.3f}",
                    f"{r['train_bits']:.3f}" if mode == "normal" and "train_bits" in r else "—",
                    f"{r['seconds']:.2f}",
                    f"{r['targets'] / r['seconds']:,.0f}",
                ]
                html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
                if r["epoch"] in (spec["budget"]["epochs"], "test"):
                    key = {k: v for k, v in spec.items() if k not in ("identity", "seed", "ecole")}
                    key["optimizer"] = dict(key["optimizer"], seed=None)
                    groups[json.dumps([key, mode, r["epoch"]], sort_keys=True)].append(
                        (spec["seed"], x["final"])
                    )
        html.append("</table></section>")
    html.append("<h2>Repeated seeds · final accuracy</h2>")
    for k, results in groups.items():
        if len(results) < 3:
            continue
        s, mode, epoch = json.loads(k)
        scores = [x[1] for x in results]
        label = " / ".join(
            map(
                str,
                [
                    s["stage"],
                    s["scale"],
                    s["task"],
                    s["model"],
                    mode,
                    s["length"],
                    s["horizon"],
                    s["optimizer"]["device"],
                    epoch,
                ],
            )
        )
        html.append(
            f"<p>{escape(label)} · mean {statistics.mean(scores):.2%}, sample SD {statistics.stdev(scores):.2%}, seeds {[x[0] for x in results]}</p>"
        )
    if not any(len(v) >= 3 for v in groups.values()):
        html.append("No matching group has three completed seeds yet.")
    html.insert(1, "".join(overview) + "</table>")
    dest = root / "report.html"
    dest.write_text("\n".join(html))
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2] / "runs" / "E000"
    )
    report(p.parse_args().root)
