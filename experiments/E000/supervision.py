"""E000.9 matched validation comparison. Standard library only."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .selective_report import MODES, PROGRAMS, read_run, summary
else:
    from selective_report import MODES, PROGRAMS, read_run, summary

WEIGHTS = (1, 8, 32)
SEEDS = (17, 42, 73)
METRICS = ("overall", "both", *PROGRAMS, "answer_bits")


def collect(root, baseline=None):
    records = []
    protocol = None
    for seed in SEEDS:
        for model in MODES[:3]:
            name = f"pilot-micro-selective-{model}-L64-H2-{seed}-cpu"
            reference = None
            for weight in WEIGHTS:
                folder = root / f"w{weight}" / name
                spec, events, _, head = read_run(folder)
                events = [e for e in events if e["epoch"] != "test"]
                identity = spec.pop("identity")
                spec.pop("ecole")
                if (
                    hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
                    != identity
                ):
                    raise ValueError(f"invalid identity in {folder}")
                if (spec.pop("answer_weight"), spec["seed"], spec["model"], spec["task"]) != (
                    weight,
                    seed,
                    model,
                    "selective",
                ):
                    raise ValueError(f"mislabelled run in {folder}")
                if reference is not None and spec != reference:
                    raise ValueError(f"settings changed with weight in {folder}")
                reference = spec
                common = {
                    k: v
                    for k, v in spec.items()
                    if k not in ("seed", "model", "model_config", "params", "state", "optimizer")
                }
                common["optimizer"] = {
                    k: v
                    for k, v in spec["optimizer"].items()
                    if k not in ("seed", "microbatch_size")
                }
                if protocol is not None and common != protocol:
                    raise ValueError("mixed protocols")
                protocol = common
                if (
                    head["step"] != 640
                    or head["epoch"] != 4
                    or [(e["epoch"], e["targets"]) for e in events]
                    != [(i, i * 81920) for i in range(1, 5)]
                ):
                    raise ValueError(f"incomplete pilot in {folder}")
                if baseline and weight == 1:
                    old_spec, old, _, _ = read_run(baseline / name)
                    for key in ("hashes", "model_config", "optimizer", "budget", "torch"):
                        if old_spec[key] != spec[key]:
                            raise ValueError(f"baseline mismatch in {key}")
                    for prev, current in zip(old[:4], events, strict=True):
                        if any(prev.get(k) != current.get(k) for k in ("normal", "reset")):
                            raise ValueError(f"validation differs from E000.8 in {folder}")
                for event in events:
                    for mode in [model, "reset"] if model == "mac" else [model]:
                        scores = event["reset" if mode == "reset" else "normal"]
                        if sum(pair["n"] for pair in scores["pairs"].values()) != 144:
                            raise ValueError("changed pair denominator")
                        records.append(
                            {
                                "mode": mode,
                                "weight": weight,
                                "seed": seed,
                                "epoch": event["epoch"],
                                "targets": event["targets"],
                                **dict(zip(METRICS, summary(scores), strict=True)),
                            }
                        )
    return records


def render(records):
    rows = []
    for mode in MODES:
        for weight in WEIGHTS:
            values = [r for r in records if r["mode"] == mode and r["weight"] == weight]
            scores = [mean(r[k] for r in values) for k in METRICS]
            cells = "".join(f'<td style="--p:{v:.2%}">{v:.2%}</td>' for v in scores[:-1])
            rows.append(
                f"<tr><th>{mode}</th><th>{weight}×</th>{cells}<td>{scores[-1]:.3f}</td></tr>"
            )
    return "".join(rows)


def dashboard(records):
    sections = []
    for epoch in range(4, 0, -1):
        for seed in ("Mean", *SEEDS):
            selected = [r for r in records if r["epoch"] == epoch and seed in ("Mean", r["seed"])]
            sections.append(f'<tbody data-key="{epoch}-{seed}">{render(selected)}</tbody>')
    headers = "".join(
        f"<th>{k}</th>" for k in ("Model", "Weight", "Overall", "Both", *PROGRAMS, "Bits")
    )
    return f"""<!doctype html><meta charset="utf-8"><title>E000.9 | Answer weighting</title>
<style>
body{{font:16px system-ui;margin:4%;background:#f6f6f2;color:#112e40}}
table{{border-spacing:4px;font-variant-numeric:tabular-nums}}
th,td{{padding:8px;text-align:right}}tr:nth-child(3n+1)>*{{border-top:2px solid #b3c8ce}}
td{{background:linear-gradient(to right,#a5dfcc var(--p,0%),white 0)}}
td:nth-child(4){{font-weight:bold;background:linear-gradient(to right,#ffca80 var(--p),white 0)}}
select{{font:inherit;padding:5px;margin:10px}}
</style>
<small>DRAGGON LAB / E000.9 / SYNTHETIC VALIDATION</small>
<h1>How much should the final answer count?</h1>
<p>Every row uses the same examples. The final answer receives 1.56%, 11.27% or 33.68%
of the training weight. All validation scores use the original unweighted protocol.</p>
<label>Epoch<select id="epoch"><option>4<option>3<option>2<option>1</select></label>
<label>Seed<select id="seed"><option>Mean<option>17<option>42<option>73</select></label>
<div style="overflow:auto"><table><thead><tr>{headers}</tr></thead>{"".join(sections)}</table></div>
<p><b>Both</b> counts pairs where both answers are correct among 144 pairs where the last
instruction matters. Overall counts 320 answers. K keeps the register and R replaces it.</p>
<p>Short and reset can score at most 85% overall. Reset clears MAC state at the segment
boundary. Bits measures full-vocabulary loss at the final answer. Lower is better.</p>
<script>
function update() {{
 const key = ['epoch','seed'].map(id => document.getElementById(id).value).join('-')
 document.querySelectorAll('tbody').forEach(t => t.hidden = t.dataset.key !== key)
}}
document.onchange = update
update()
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/E0009"))
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    records = collect(args.root, args.baseline)
    with (args.root / "supervision.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.root / "supervision.html").write_text(dashboard(records))
    print("Mode weight overall both bits pairs-by-seed")
    for mode in MODES:
        for weight in WEIGHTS:
            subset = [
                r
                for r in records
                if r["mode"] == mode and r["weight"] == weight and r["epoch"] == 4
            ]
            print(
                mode,
                weight,
                *(round(mean(r[k] for r in subset), 5) for k in ("overall", "both", "answer_bits")),
                [round(r["both"] * 144) for r in subset],
            )
