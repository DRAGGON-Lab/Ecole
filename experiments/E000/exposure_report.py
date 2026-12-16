"""Audit E000.10 and compare full-attention and MAC validation trajectories."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

if __package__:
    from .exposure import MILESTONES, fingerprint, parent_data, verify_prefix
    from .selective_report import PROGRAMS, read_run, summary
else:
    from exposure import MILESTONES, fingerprint, parent_data, verify_prefix
    from selective_report import PROGRAMS, read_run, summary

MODES = ("full", "mac", "reset")
SEEDS = (17, 42, 73)
METRICS = ("overall", "both", *PROGRAMS, "answer_bits")


def audit(folder, source=None, *, width=False, smoke=False):
    if (smoke and not width) or (width and source is not None):
        raise ValueError("invalid archive protocol")
    epochs, steps = (2, 5) if smoke else (16, 160)
    study = "E000.15" if width else "E000.10"
    spec, events, _, head = read_run(folder)
    identity = spec.pop("identity")
    spec.pop("ecole")
    if fingerprint(spec) != identity or spec["study"] != study:
        raise ValueError("invalid exposure manifest")
    if (
        spec["task"],
        spec["answer_weight"],
        spec["horizon"],
        spec["length"],
        spec["budget"]["epochs"],
        spec["optimizer"]["device"],
    ) != ("selective", 32, 2, 64, epochs, "cpu"):
        raise ValueError("wrong exposure protocol")
    if (head["epoch"], head["step"]) != (epochs, steps * epochs):
        raise ValueError(f"incomplete continuation in {folder}")
    log = folder / "metrics.jsonl"
    if not width:
        lineage = spec.pop("parent")
        verify_prefix(log, lineage)
    if source:
        expected = {**spec, "code": spec["code"][:-1], "budget": {**spec["budget"], "epochs": 4}}
        expected.pop("study")
        if parent_data(source / "w32" / folder.name, expected)[0] != lineage:
            raise ValueError("different parent")
    refs = json.loads((folder / "checkpoints.json").read_text())
    milestones = (epochs,) if smoke else MILESTONES
    for epoch in milestones:
        name = f"step-{epoch * steps}-{epoch}.pt"
        ref = next((item for item in refs if item["file"] == name), None)
        if not ref or hashlib.sha256((folder / name).read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError(f"invalid milestone {name}")
    with log.open("rb") as f:
        for step in range(1, steps * epochs + 1):
            entry = json.loads(f.readline())
            epoch = (step - 1) // steps + 1
            if (entry["kind"], entry["epoch"], entry["step"], entry["targets"], entry["n"]) != (
                "train",
                epoch,
                step,
                step * 512,
                512,
            ):
                raise ValueError("inconsistent step history")
            if step % steps == 0:
                event = json.loads(f.readline())
                if (event["kind"], event["epoch"], event["targets"]) != (
                    "validation",
                    epoch,
                    step * 512,
                ):
                    raise ValueError("inconsistent validation history")
                if epoch in milestones and not any(
                    (item["epoch"], item["step"], item["offset"]) == (epoch, step, f.tell())
                    for item in refs
                ):
                    raise ValueError("misaligned checkpoint")
        if f.tell() != head["offset"]:
            raise ValueError("unexpected committed records")
    return spec, events[:epochs]


def collect(root, source=None):
    records = []
    protocol = None
    for seed in SEEDS:
        for model in ("full", "mac"):
            folder = root / "w32" / f"pilot-micro-selective-{model}-L64-H2-{seed}-cpu"
            spec, events = audit(folder, source)
            if (spec["seed"], spec["optimizer"]["seed"], spec["model"]) != (seed, seed, model):
                raise ValueError("mislabelled run")
            common = {
                k: v
                for k, v in spec.items()
                if k not in ("seed", "model", "model_config", "params", "state", "optimizer")
            }
            common["optimizer"] = {
                k: v for k, v in spec["optimizer"].items() if k not in ("seed", "microbatch_size")
            }
            if protocol is not None and common != protocol:
                raise ValueError("different protocols")
            protocol = common
            for event in events:
                for mode in ["mac", "reset"] if model == "mac" else ["full"]:
                    scores = event["reset" if mode == "reset" else "normal"]
                    if sum(x["n"] for x in scores["pairs"].values()) != 144:
                        raise ValueError("wrong pair count")
                    records.append(
                        {
                            "mode": mode,
                            "seed": seed,
                            "epoch": event["epoch"],
                            "targets": event["targets"],
                            "seconds": event["seconds"],
                            **dict(zip(METRICS, summary(scores), strict=True)),
                        }
                    )
    return records


def table(records):
    rows = []
    for mode in MODES:
        for epoch in MILESTONES:
            group = [r for r in records if r["mode"] == mode and r["epoch"] == epoch]
            both = mean(r["both"] for r in group)
            counts = " / ".join(str(round(r["both"] * 144)) for r in group)
            rows.append(
                f"<tr><th>{mode}</th><td>{epoch}</td><td>{group[0]['targets']:,}</td>"
                f"<td>{counts}</td><td>{both:.2%}</td>"
                f"<td>{mean(r['overall'] for r in group):.2%}</td>"
                f"<td>{mean(r['answer_bits'] for r in group):.3f}</td></tr>"
            )
    return "".join(rows)


def dashboard(records):
    return f"""<!doctype html><meta charset="utf-8"><title>E000.10 | Exposure</title>
<style>
body{{background:#faf9f5;color:#123146;max-width:980px;margin:4% auto;padding:0 1em;font:16px system-ui}}
select,table{{font:inherit}}select{{padding:6px;margin:8px}}
table{{width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:7px}}
tr:nth-child(3n+1)>*{{border-top:1px solid #9aadb1}}td:nth-child(5){{font-weight:bold}}
svg{{width:100%;font-size:13px}} small{{letter-spacing:2px}}
</style>
<small>DRAGGON LAB / E000.10 / VALIDATION</small><h1>Does more practice improve conditional memory?</h1>
<p>Each pass repeats the same 1,280 examples. Epochs 1–4 come from the 32× E000.9 runs.</p>
<label>Seed<select id="seed"><option>Mean<option>17<option>42<option>73</select></label>
<label>Score<select id="score"><option value="both">Both answers<option value="overall">Overall
<option>K<option>KKK<option>RKK<option>KRK<option>RRK<option>RRR</select></label>
<svg viewBox="0 0 900 340" role="img" aria-label="Validation accuracy by epoch"></svg>
<p>Hover over points for exact values. The table shows all seeds in order 17 / 42 / 73.</p>
<div style="overflow:auto"><table><thead><tr><th>Mode<th>Epoch<th>Targets<th>Pairs / 144 per seed<th>Both<th>Overall<th>Answer bits</tr></thead>
<tbody>{table(records)}</tbody></table></div>
<p>Both requires two correct predictions when the last command changes the answer.
Overall includes all 320 prompts. Reset clears MAC state before segment two.
Lower answer bits indicate higher assigned probability on the correct digit.</p>
<script>
const data={json.dumps(records, allow_nan=False)}
function draw(){{
 const seed=document.querySelector('#seed').value, score=document.querySelector('#score').value
 let html=''
 for(let i=0;i<=4;i++){{
   const y=295-i*60
   html+=`<path stroke="#cdd6d8" d="M60 ${{y}}H860"/><text x="8" y="${{y+5}}">${{25*i}}%</text>`
 }}
 for(let i=1;i<=16;i++)html+=`<text text-anchor="middle" x="${{60+53*(i-1)}}" y="318">${{i}}</text>`
 html+='<text x="434" y="338">Epoch</text>'
 for(const [index,mode] of ['full','mac','reset'].entries()){{
   const color=['#246092','#087359','#b45123'][index], points=[]
   html+=`<text x="${{60+index*180}}" y="24" fill="${{color}}">● ${{mode}}</text>`
   for(let i=1;i<=16;i++){{
     const rows=data.filter(r=>r.mode===mode && r.epoch===i && (seed==='Mean'||r.seed===Number(seed)))
     const v=rows.reduce((a,r)=>a+r[score],0)/rows.length,x=60+53*(i-1),y=295-240*v
     points.push(x+','+y)
     html+=`<circle cx="${{x}}" cy="${{y}}" r="4" fill="${{color}}"><title>${{mode}} · epoch ${{i}} · ${{(100*v).toFixed(2)}}%</title></circle>`
   }}
   html+=`<polyline points="${{points.join(' ')}}" stroke="${{color}}" stroke-width="2" fill="none" pointer-events="none"/>`
 }}
 document.querySelector('svg').innerHTML=html
}}
document.onchange=draw
draw()
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/E00010"))
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    records = collect(args.root, args.source)
    with (args.root / "exposure.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (args.root / "exposure.html").write_text(dashboard(records))
    print("Mode, epoch, targets, pairs by seed, paired accuracy, overall accuracy, answer bits")
    for mode in MODES:
        for epoch in MILESTONES:
            group = [r for r in records if r["mode"] == mode and r["epoch"] == epoch]
            print(
                mode,
                epoch,
                group[0]["targets"],
                [round(r["both"] * 144) for r in group],
                *(round(mean(r[k] for r in group), 6) for k in ("both", "overall", "answer_bits")),
            )
