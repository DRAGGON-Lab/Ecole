"""Verify E000.12 retrieval and E000.13 free-running generation results."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

if __package__:
    from .context_tasks import GROUPS, LENGTHS, SOURCES, stream
    from .exposure import fingerprint
    from .exposure_report import SEEDS, collect
    from .generation_tasks import TEMPERATURES, assess, tasks
else:
    from context_tasks import GROUPS, LENGTHS, SOURCES, stream
    from exposure import fingerprint
    from exposure_report import SEEDS, collect
    from generation_tasks import TEMPERATURES, assess, tasks

HERE = Path(__file__).resolve().parent
MODES = ("window", "mac", "reset")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected):
    data = json.loads(path.read_text())
    if data["metadata"] != expected:
        raise ValueError(f"incompatible result {path}")
    return data


def verify(row):
    pred = row["predictions"]
    if len(pred) != 4 or any(type(p) != int or p not in range(4) for p in pred):
        raise ValueError("invalid predictions")
    if sum(i == p for i, p in enumerate(pred)) != row["correct"]:
        raise ValueError("incorrect retrieval count")
    if not math.isfinite(row["bits"]) or row["bits"] < 0:
        raise ValueError("invalid answer loss")
    if (
        row["mode"] == "window"
        and row["length"] >= 128
        or row["mode"] == "reset"
        and row["length"] >= 96
    ) and len(set(pred)) != 1:
        raise ValueError("hidden-target symmetry failed")


def retrieval(folder, base):
    model, seed = base["model"], base["seed"]
    code = [
        sha(HERE / f)
        for f in ("long_context.py", "context_tasks.py", "retention.py", "transfer.py")
    ]
    modes = ("window",) if model == "full" else ("mac", "reset")
    for source in SOURCES:
        for group in range(GROUPS):
            expected = {
                **base,
                "study": "E000.12",
                "code": code,
                "source": source,
                "group": group,
                "inputs": fingerprint(stream(source, group)),
            }
            results = read(folder / f"{model}-{seed}-{source}-{group}.json", expected)["results"]
            if [(r["mode"], r["length"]) for r in results] != [
                (m, n) for n in LENGTHS for m in modes
            ]:
                raise ValueError("missing or reordered query")
            for row in results:
                verify(row)
                yield {
                    "seed": seed,
                    "source": source,
                    "group": group,
                    **row,
                    "accuracy": row["correct"] / 4,
                    "distinct": len(set(row["predictions"])),
                }


def generation(folder, base):
    model, seed = base["model"], base["seed"]
    code = [
        sha(HERE / f)
        for f in (
            "generate_digits.py",
            "generation_tasks.py",
            "context_tasks.py",
            "long_context.py",
            "transfer.py",
        )
    ]
    for task, prompts in tasks().items():
        for temp in TEMPERATURES:
            expected = {**base, "study": "E000.13", "code": code, "task": task, "temperature": temp}
            rows = read(folder / f"{model}-{seed}-{task}-{int(temp)}.json", expected)["rows"]
            for i, (prompt, row) in enumerate(zip(prompts, rows, strict=True)):
                text = row["completion"]
                draw = 13000 + (i // 2 if task == "finish" else i)
                if row != {
                    "prompt": prompt,
                    "completion": text,
                    "draw": draw,
                    **assess(task, prompt, text),
                }:
                    raise ValueError("generation grading mismatch")
                yield {"seed": seed, "model": model, "task": task, "temperature": temp, **row}


def load_all(root):
    collect(root / "E00010")
    retrieval_rows, generation_rows = [], []
    for name in ("full", "mac"):
        for seed in SEEDS:
            folder = root / "E00010" / "w32" / f"pilot-micro-selective-{name}-L64-H2-{seed}-cpu"
            base = {
                "seed": seed,
                "model": name,
                "parent": json.loads((folder / "run.json").read_text())["identity"],
                "checkpoint": sha(folder / "step-2560-16.pt"),
            }
            retrieval_rows.extend(retrieval(root / "E00012", base))
            generation_rows.extend(generation(root / "E00013", base))
    return retrieval_rows, generation_rows


def summarize(rows):
    for source in SOURCES:
        for mode in MODES:
            for length in LENGTHS:
                subset = [
                    r
                    for r in rows
                    if r["source"] == source and r["mode"] == mode and r["length"] == length
                ]
                yield {
                    "source": source,
                    "mode": mode,
                    "length": length,
                    **{
                        key: mean(r[key] for r in subset)
                        for key in ("accuracy", "bits", "distinct")
                    },
                }


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def dashboard(recall, samples):
    tables = []
    for seed in ("Mean", *SEEDS):
        subset = [r for r in recall if seed in ("Mean", r["seed"])]
        for metric in ("accuracy", "bits", "distinct"):
            rows = []
            for source in SOURCES:
                for mode in MODES:
                    series = [
                        r for r in summarize(subset) if r["mode"] == mode and r["source"] == source
                    ]
                    cells = ""
                    for row in series:
                        value = row[metric]
                        label = f"{value:.1%}" if metric == "accuracy" else f"{value:.2f}"
                        cells += f'<td style="--p:{row["accuracy"]:.2%}">{label}</td>'
                    rows.append(f"<tr><th>{source}</th><th>{mode}</th>{cells}</tr>")
            tables.append(f'<tbody data-key="{seed}-{metric}">' + "".join(rows) + "</tbody>")
    headers = "".join(f"<th>{n}</th>" for n in LENGTHS)
    return f"""<!doctype html><meta charset="utf-8"><title>E000 | Retrieval and generation</title>
<style>
body{{font:16px system-ui;color:#123146;background:#faf9f4;max-width:1100px;margin:4% auto;padding:0 1em}}
select{{font:inherit;margin:8px;padding:4px}}table{{width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:right;padding:8px}}td{{background:linear-gradient(to right,#9edcca var(--p,0%),white 0)}}
tr:nth-child(3n+1)>*{{border-top:1px solid #799ba8}}pre{{overflow:auto;background:white;padding:16px;line-height:1.7}}
small{{letter-spacing:2px}}b{{color:#07665a}}
</style>
<small>DRAGGON LAB / E000.12 + E000.13 / EPOCH 16</small>
<h1>How far does a remembered digit travel?</h1>
<p>Each background has four possible answers. Chance accuracy is 25%.
Window sees the last 64 inputs. MAC carries state across 32-token segments.
Reset sees only the final segment.</p>
<label>Training seed<select id="seed"><option>Mean<option>17<option>42<option>73</select></label>
<label>Measure<select id="metric"><option value="accuracy">Digit accuracy<option value="bits">Answer bits
<option value="distinct">Distinct predictions per quartet</select></label>
<div style="overflow:auto"><table><thead><tr><th>Source<th>Mode{headers}</tr></thead>{"".join(tables)}</table></div>
<p>Columns count inputs including BOS and Q. Bars always show accuracy.
One distinct prediction means the four different targets received the same guess.
Lower bits are better. These 64-token checkpoints have no full-attention baseline beyond 64.</p>
<h2>What did each model generate?</h2>
<label>Task<select id="task"><option value="program">Generate program<option value="finish">Finish command<option value="cue">Complete cue</select></label>
<label>Decoder<select id="temp"><option value="0">Greedy<option value="1">Sampled</select></label>
<p>After the divider, every symbol is generated. The final answer on command and program
tasks is greedy in both modes. Validity requires correct structure and register value.
Repeated candidates are allowed. The table above and samples below share the seed filter.</p>
<div id="samples"></div>
<script>
const rows={json.dumps(samples, allow_nan=False)}
const get=id=>document.getElementById(id).value
function draw(){{
 const seed=get('seed')
 document.querySelectorAll('tbody').forEach(t=>t.hidden=t.dataset.key!==seed+'-'+get('metric'))
 const pane=document.getElementById('samples')
 pane.replaceChildren()
 for(const model of ['full','mac']){{
 const subset=rows.filter(r=>r.model===model && (seed==='Mean'||r.seed===Number(seed)) &&
 r.temperature===Number(get('temp')) && r.task===get('task'))
 const title=document.createElement('b'), examples=document.createElement('pre')
 title.textContent=model+' · '+subset.filter(r=>r.valid).length+' / '+subset.length+' valid'
 examples.textContent=subset.map(r=>r.seed+'  '+(r.valid?'✓':'×')+'  '+r.prompt+' | '+r.completion).join('\\n')
 pane.append(title,examples)
 }}
}}
document.onchange=draw
draw()
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    root = parser.parse_args().root
    recall, samples = load_all(root)
    write(root / "E00012" / "quartets.csv", recall)
    write(root / "E00012" / "retrieval.csv", list(summarize(recall)))
    write(root / "E00013" / "samples.csv", samples)
    (root / "E00013" / "comparison.html").write_text(dashboard(recall, samples))
    for r in summarize(recall):
        if r["mode"] == "mac":
            print(
                r["source"],
                r["length"],
                *(round(r[k], 3) for k in ("accuracy", "bits", "distinct")),
            )
