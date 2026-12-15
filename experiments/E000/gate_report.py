"""Compare matched E000.6 runs, keeping the individual seeds visible."""

import argparse
import json
import statistics
from pathlib import Path

LABELS = {
    "baseline64": "64 symbols · no distraction",
    "adaptive": "96 symbols · ordinary updates",
    "no_decay": "No decay (α = 0)",
    "no_momentum": "No momentum carry (η = 0)",
    "no_new_gradient": "No new gradient contribution (θ = 0)",
    "freeze": "Freeze writes",
    "restore_layer_1": "Restore first-layer weights",
    "restore_layer_2": "Restore second-layer weights",
}


def load(folder):
    data = json.loads((folder / "gates.json").read_text())
    spec = json.loads((folder / "run.json").read_text())
    latest = json.loads((folder / "checkpoints.json").read_text())[0]
    if (data["identity"], data["checkpoint"], data["seed"], data["validation"]) != (
        spec.pop("identity"),
        latest["sha256"],
        spec.pop("seed"),
        spec["hashes"]["validation"],
    ):
        raise ValueError("Gate results do not match run")
    spec.pop("ecole")
    spec["optimizer"].pop("seed")
    groups = data["quartets"]
    if [g["index"] for g in groups] != list(range(spec["budget"]["validation"] // 4)):
        raise ValueError("Incomplete validation")
    return (data["protocol"], spec, [g["extra_sha256"] for g in groups]), data


def compare(folders):
    pairs = [load(folder) for folder in folders]
    if any(sig != pairs[0][0] for sig, _ in pairs):
        raise ValueError("Expected identical protocol, examples and settings")
    runs = sorted((data for _, data in pairs), key=lambda d: d["seed"])
    if len({d["seed"] for d in runs}) != len(runs):
        raise ValueError("Duplicate training seed")
    rows = []
    for key, label in LABELS.items():
        scores = [d["summary"][key] for d in runs]
        acc = [s["accuracy"] for s in scores]
        rows.append(
            {
                "label": label,
                "scores": scores,
                "mean": statistics.mean(acc),
                "sd": statistics.stdev(acc) if len(runs) > 1 else None,
                "gain": statistics.mean(s["gain"] for s in scores),
            }
        )
    return runs, rows


def report(folders, dest):
    runs, rows = compare(folders)
    html = [
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E000.6 · Memory gates</title><style>
body{font:16px/1.55 system-ui;color:#192e40;max-width:1100px;margin:3% auto;padding:0 2%}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #d7e3e9;padding:12px;text-align:right}
td:first-child,th:first-child{text-align:left}th{background:#eef4f7}
small{color:#435967;display:block}div{overflow:auto}
input{accent-color:#047367}h1{margin-bottom:.2em}p{max-width:85ch}
</style><h1>Which memory updates affect recall?</h1>"""
    ]
    n = len(runs[0]["quartets"])
    html.append(
        f"<p>{len(runs)} training seeds · {n} shared validation quartets · {n * 4} answers per condition per seed</p>"
    )
    html.append("""<p>Each column follows one checkpoint through the same interventions. Compare the
first two rows to see how much the extra 32 symbols cost. All gate changes end before
the query. Both restoration rows use ordinary updates before restoring one layer.</p>
<label><input type="checkbox" checked onchange="document.querySelectorAll('td small').forEach(x=>x.style.display=this.checked?'block':'none')"> Show correct counts and answer loss</label>
<div><table><tr><th>Condition</th>""")
    html.extend(f"<th>Seed {int(r['seed'])}</th>" for r in runs)
    html.append("<th>Mean</th><th>SD (pp)</th><th>Δ (pp)</th></tr>")
    for row in rows:
        html.append(f"<tr><td>{row['label']}</td>")
        for value in row["scores"]:
            percent = value["accuracy"] * 100
            html.append(f"""<td style="background:linear-gradient(90deg,#d6f1ea {percent}%,white {percent}%)">
            <strong>{percent:.2f}%</strong><small>{value["correct"]}/{n * 4} · {value["bits"]:.3f} bits</small></td>""")
        sd = "—" if row["sd"] is None else f"{100 * row['sd']:.2f}"
        html.append(
            f"""<td>{row["mean"]:.2%}</td><td>{sd}</td><td>{100 * row["gain"]:+.2f}</td></tr>"""
        )
    html.append("""</table></div><p>Δ is the paired accuracy difference from ordinary 96-symbol updates.
SD is the sample standard deviation across seeds. Both use percentage points.
The 64-symbol row measures original learning. No seed was excluded. The same examples
are reused across runs. These are exploratory validation results.</p>""")
    dest.write_text("\n".join(html))
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2] / "runs" / "E000"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 42, 73])
    args = p.parse_args()
    report(
        [args.root / f"pilot-micro-recall-mac-L64-H2-{seed}-cpu" for seed in args.seeds],
        args.root / "gates.html",
    )
