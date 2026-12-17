"""Validate frozen transfer results and render a standalone comparison."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .exposure_report import MILESTONES, MODES, SEEDS, collect
    from .transfer_tasks import LAYOUTS, fingerprint, score, suite
else:
    from exposure_report import MILESTONES, MODES, SEEDS, collect
    from transfer_tasks import LAYOUTS, fingerprint, score, suite

HERE = Path(__file__).resolve().parent
LABELS = {
    "control": "Familiar layout",
    "jitter": "Shifted positions",
    "delay": "Longer delay",
    "repeat": "Repeated candidates",
    "two": "Two commands",
    "four": "Four commands",
}


def verify(rows, result):
    predictions = result["predictions"]
    if any(type(p) is not int or p not in range(4) for p in predictions):
        raise ValueError("invalid predicted digit")
    if not math.isfinite(result["bits"]) or result["bits"] < 0:
        raise ValueError("invalid loss")
    for key, value in score(rows, predictions).items():
        if value != result[key]:
            raise ValueError(f"prediction mismatch for {key}")


def program_counts(rows, predictions):
    counts = {}
    for row, pred in zip(rows, predictions, strict=True):
        program = "".join(c for c in row if c in "KR")
        values = counts.setdefault(program, {"correct": 0, "total": 0})
        values["correct"] += int(str(pred) == row[-1])
        values["total"] += 1
    return counts


def read(root, out):
    collect(root)
    tasks = suite()
    hashes = {k: fingerprint(rows) for k, rows in tasks.items()}
    code = [
        hashlib.sha256((HERE / f).read_bytes()).hexdigest()
        for f in ("transfer.py", "transfer_tasks.py")
    ]
    records = []
    programs = []
    for seed in SEEDS:
        for model in ("full", "mac"):
            folder = root / "w32" / f"pilot-micro-selective-{model}-L64-H2-{seed}-cpu"
            parent = json.loads((folder / "run.json").read_text())["identity"]
            for epoch in MILESTONES:
                path = folder / f"step-{160 * epoch}-{epoch}.pt"
                result = json.loads((out / f"{model}-{seed}-{epoch}.json").read_text())
                expected = {
                    "study": "E000.11",
                    "model": model,
                    "seed": seed,
                    "epoch": epoch,
                    "parent": parent,
                    "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "hashes": hashes,
                    "code": code,
                }
                if result["metadata"] != expected:
                    raise ValueError(f"mismatched result for {path}")
                for case, rows in tasks.items():
                    for mode in ["mac", "reset"] if model == "mac" else ["full"]:
                        values = result["results"][case][mode]
                        verify(rows, values)
                        for program, counts in program_counts(rows, values["predictions"]).items():
                            programs.append(
                                {
                                    "case": case,
                                    "mode": mode,
                                    "epoch": epoch,
                                    "seed": seed,
                                    "program": program,
                                    **counts,
                                }
                            )
                        records.append(
                            {
                                "case": case,
                                "mode": mode,
                                "epoch": epoch,
                                "seed": seed,
                                **{k: v for k, v in values.items() if k != "predictions"},
                            }
                        )
    return records, programs


def aggregate(records, epoch, seed="Mean"):
    for case in LAYOUTS:
        for mode in MODES:
            subset = [
                r
                for r in records
                if r["epoch"] == epoch
                and r["case"] == case
                and r["mode"] == mode
                and seed in ("Mean", r["seed"])
            ]
            yield (
                case,
                mode,
                subset[0]["n"],
                [r["both"] for r in subset],
                {
                    k: mean(r[k] for r in subset)
                    for k in ("paired", "overall", "keep", "replace", "switch", "bits")
                },
            )


def dashboard(records):
    tables = []
    for epoch in reversed(MILESTONES):
        for seed in ("Mean", *SEEDS):
            cells = []
            for case, mode, n, counts, s in aggregate(records, epoch, seed):
                values = "".join(
                    f'<td style="--p:{s[k]:.2%}">{s[k]:.1%}</td>'
                    for k in ("paired", "overall", "keep", "replace", "switch")
                )
                count = " / ".join(map(str, counts))
                cells.append(
                    f"<tr><th>{LABELS[case]}</th><th>{mode}</th><td>{count} of {n}</td>"
                    f"{values}<td>{s['bits']:.3f}</td></tr>"
                )
            tables.append(f'<tbody data-key="{epoch}-{seed}">' + "".join(cells) + "</tbody>")
    return f"""<!doctype html><meta charset="utf-8"><title>E000.11 | Transfer</title>
<style>
body{{font:16px system-ui;background:#f6f6f2;color:#123146;max-width:1120px;margin:4% auto;padding:0 1em}}
select{{font:inherit;margin:8px;padding:4px}}table{{width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:7px;white-space:nowrap}}th:first-child{{text-align:left}}
tr:nth-child(3n+1)>*{{border-top:1px solid #799ba8}}
td{{background:linear-gradient(to right,#b8e5d9 var(--p,0%),white 0)}}
td:nth-child(4){{font-weight:bold;background:linear-gradient(to right,#ffd592 var(--p),white 0)}}
</style>
<small>DRAGGON LAB / E000.11 / FROZEN CHECKPOINTS</small>
<h1>Does the rule survive a change of layout?</h1>
<p>Each pair changes only the final command. K keeps the register and R replaces it.
Both counts pairs where the correct digit changes and the model gets both answers right.</p>
<label>Epoch<select id="epoch"><option>16<option>8<option>4</select></label>
<label>Seed<select id="seed"><option>Mean<option>17<option>42<option>73</select></label>
<div style="overflow:auto"><table><thead><tr><th>Probe<th>Mode<th>Solved by seed<th>Both<th>Overall<th>Keep<th>Replace<th>Switch<th>Bits</tr></thead>
{"".join(tables)}</table></div>
<p>Counts follow seeds 17 / 42 / 73. Switch measures how often predictions change
on eligible pairs, including wrong changes. Keep and Replace include unchanged answers.
Lower answer bits indicate more probability on the correct digit.</p>
<p>Reset clears MAC state after 32 inputs. Longer delay moves the first two commands
into the first segment. Four commands use closer spacing. Compare these conditions
with the familiar layout before interpreting a drop as a memory limit.</p>
<script>
function update(){{
 const key=['epoch','seed'].map(id=>document.getElementById(id).value).join('-')
 document.querySelectorAll('tbody').forEach(t=>t.hidden=t.dataset.key!==key)
}}
document.onchange=update
update()
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/E00010"))
    parser.add_argument("--out", type=Path, default=Path("runs/E00011"))
    args = parser.parse_args()
    records, programs = read(args.root, args.out)
    with (args.out / "programs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(programs[0]))
        writer.writeheader()
        writer.writerows(programs)
    with (args.out / "transfer.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.out / "transfer.html").write_text(dashboard(records))
    for case, mode, n, counts, s in aggregate(records, 16):
        print(case, mode, counts, n, *(round(x, 4) for x in s.values()))
