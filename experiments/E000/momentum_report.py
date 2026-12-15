"""Offline E000.7 report with within-seed effects and paired choice rates."""

import argparse
import json
import statistics
from pathlib import Path

from gate_report import compare

LABELS = {
    "native": "100% momentum",
    "nine_tenths": "90% momentum",
    "half": "50% momentum",
    "zero": "0% momentum",
    "zero_large": "0% · match ordinary steps",
    "native_small": "100% · match zero-momentum steps",
}
PAIRS = [
    ("zero", "native", "Remove carryover, unconstrained"),
    ("zero_large", "native", "Remove carryover at ordinary sizes"),
    ("zero", "native_small", "Remove carryover at zero-momentum sizes"),
    ("native_small", "native", "Change size with ordinary carryover"),
    ("zero", "zero_large", "Change size without carryover"),
]


def load(folders):
    compare(folders)
    runs = {}
    for folder in folders:
        ref = json.loads((folder / "gates.json").read_text())
        results = {}
        for task in ("noise", "competing"):
            data = json.loads((folder / f"momentum_{task}.json").read_text())
            if (data["protocol"], data["task"]) != ("E000.7-v1", task) or any(
                data[k] != ref[k] for k in ("seed", "checkpoint", "validation")
            ):
                raise ValueError("mixed experiment identities")
            for g, r in zip(data["quartets"], ref["quartets"], strict=True):
                if (g["extra_sha256"], g["index"]) != (r["extra_sha256"], r["index"]):
                    raise ValueError("distractor mismatch")
                for key in LABELS:
                    s = g["scores"][key]
                    pred = s["predictions"]
                    if (
                        len(pred) != 4
                        or s["accuracy"] != sum(i == p for i, p in enumerate(pred)) / 4
                    ):
                        raise ValueError("original cue scoring error")
                    if task == "competing":
                        cues = g["competitor"]
                        if sorted(cues) != list(range(4)) or any(
                            i == p for i, p in enumerate(cues)
                        ):
                            raise ValueError("invalid competitor")
                        if s["new"] != sum(i == p for i, p in zip(cues, pred, strict=True)) / 4:
                            raise ValueError("competitor scoring error")
            results[task] = data["summary"]
            if task == "noise":
                baseline = data["quartets"]
            else:
                for key in LABELS:
                    pairs = [
                        (a, b, c)
                        for g, h in zip(baseline, data["quartets"], strict=True)
                        for a, b, c in zip(
                            g["scores"][key]["predictions"],
                            h["scores"][key]["predictions"],
                            h["competitor"],
                            strict=True,
                        )
                    ]
                    results[task][key]["incidental"] = statistics.mean(a == c for a, b, c in pairs)
                    results[task][key]["change"] = statistics.mean(a != b for a, b, c in pairs)
        runs[ref["seed"]] = results
    return dict(sorted(runs.items()))


def report(root, seeds):
    runs = load([root / f"pilot-micro-recall-mac-L64-H2-{seed}-cpu" for seed in seeds])

    def values(key, task="noise", measure="accuracy"):
        return [run[task][key][measure] for run in runs.values()]

    def avg(*args):
        return statistics.mean(values(*args))

    sections = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>E000.7 · Momentum and step size</title><style>
    body{margin:4% auto;max-width:1020px;padding:0 3%;font:16px/1.5 system-ui;color:#16334c}
    h2{margin-top:2em}p{max-width:85ch}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    td,th{text-align:right;padding:10px;border-bottom:1px solid #d8e1e4}th{background:#edf3f6}
    td:first-child,th:first-child{text-align:left}section{overflow:auto}summary{cursor:pointer}
    </style><small>DRAGGON LAB / E000.7 / SYNTHETIC VALIDATION</small>
    <h1>Momentum and the size of a memory update</h1>
    <p>Percentages scale the learned momentum gate during distraction. Both matched cases
    replay the reference step lengths separately for each example, layer and write.
    Query updates resume normally.</p>"""
    ]

    def table(title, headers, rows):
        sections.append(
            f"<h2>{title}</h2><section><table><tr>"
            + "".join(f"<th>{h}</th>" for h in headers)
            + "</tr>"
        )
        for row in rows:
            sections.append("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>")
        sections.append("</table></section>")

    table(
        "Recall after 32 random digits",
        ["Condition", *[f"Seed {s}" for s in runs], "Mean", "SD (pp)", "Bits"],
        [
            [
                label,
                *[f"{v:.2%}" for v in values(k)],
                f"{avg(k):.2%}",
                f"{statistics.stdev(values(k)) * 100:.2f}",
                f"{avg(k, 'noise', 'bits'):.3f}",
            ]
            for k, label in LABELS.items()
        ],
    )
    table(
        "Paired change in recall (percentage points)",
        ["Comparison", *runs, "Mean"],
        [
            [
                label,
                *[f"{100 * (x - y):+.2f}" for x, y in zip(values(a), values(b), strict=True)],
                f"{100 * (avg(a) - avg(b)):+.2f}",
            ]
            for a, b, label in PAIRS
        ],
    )
    sections.append(
        "<p>All seeds use the same validation examples. SD describes differences between seeds. Matching applies to the weight step, leaving the internal momentum buffer unscaled.</p>"
    )
    table(
        "Competing cue · mean choice rates",
        ["Condition", "First", "Second", "Other", "First bits", "Second bits"],
        [
            [
                label,
                f"{avg(k, 'competing'):.2%}",
                f"{avg(k, 'competing', 'new'):.2%}",
                f"{1 - avg(k, 'competing') - avg(k, 'competing', 'new'):.2%}",
                f"{avg(k, 'competing', 'bits'):.3f}",
                f"{avg(k, 'competing', 'new_bits'):.3f}",
            ]
            for k, label in LABELS.items()
        ],
    )
    sections.append(
        "<p>The second cue replaces six random digits. The model was never trained to switch cues, so neither choice is designated correct.</p>"
    )
    table(
        "Did the second cue change the answer?",
        [
            "Condition",
            "Matched before",
            "Matched after",
            "Net change (pp)",
            "Any prediction change",
        ],
        [
            [
                label,
                f"{avg(k, 'competing', 'incidental'):.2%}",
                f"{avg(k, 'competing', 'new'):.2%}",
                f"{100 * (avg(k, 'competing', 'new') - avg(k, 'competing', 'incidental')):+.2f}",
                f"{avg(k, 'competing', 'change'):.2%}",
            ]
            for k, label in LABELS.items()
        ],
    )
    sections.append(
        "<p>Before and after compare identical examples with six random digits or a competing cue. A model that always picks zero matches a quarter of second cues in both conditions.</p>"
    )
    for seed, run in runs.items():
        sections.append(f"<details><summary>Seed {seed} · step lengths and cue choices</summary>")
        table(
            "Mean step norm in noise and competing-cue response",
            ["Condition", "Layer 1", "Layer 2", "First", "Second"],
            [
                [
                    label,
                    *[f"{x:.6f}" for x in run["noise"][k]["mean_step"]],
                    f"{run['competing'][k]['accuracy']:.2%}",
                    f"{run['competing'][k]['new']:.2%}",
                ]
                for k, label in LABELS.items()
            ],
        )
        sections.append("</details>")
    error = max(
        v["max_relative_error"] for r in runs.values() for task in r.values() for v in task.values()
    )
    sections.append(
        f"<p>Largest relative step-length error across the matched controls: {error:.3g}.</p>"
    )
    (root / "momentum.html").write_text("\n".join(sections))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2] / "runs" / "E000"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    args = parser.parse_args()
    if len(args.seeds) < 2:
        parser.error("need at least two seeds")
    report(args.root, args.seeds)
