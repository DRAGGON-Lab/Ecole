"""Audit matched continuations and compare E000.14 against E000.12 retrieval."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

if __package__:
    from .conditional_tasks import DIGITS, GROUPS, LENGTHS, SIZES, TASKS, grade, inputs, prompt
    from .context_report import SEEDS, collect, fingerprint, read, retrieval, sha, write
else:
    from conditional_tasks import DIGITS, GROUPS, LENGTHS, SIZES, TASKS, grade, inputs, prompt
    from context_report import SEEDS, collect, fingerprint, read, retrieval, sha, write

HERE = Path(__file__).resolve().parent
FILES = (
    "conditional.py",
    "conditional_tasks.py",
    "context_tasks.py",
    "generation_tasks.py",
    "long_context.py",
    "retention.py",
    "transfer.py",
)


def verify(records, model, group, reference, *, lengths=LENGTHS):
    modes = ("window",) if model == "full" else ("mac", "reset")
    trials = {(r["mode"], r["context"], r["task"], r["size"]): r for r in records}
    keys = {(m, n, t, s) for m in modes for n in lengths for t in TASKS for s in SIZES}
    if set(trials) != keys or len(records) != len(keys):
        raise ValueError("incomplete or duplicate trial")
    rows, block = inputs(group)
    for (mode, n, task, size), trial in trials.items():
        outputs = trial["outputs"]
        if (
            len(outputs) != 4
            or any(len(s) != size for s in outputs)
            or not math.isfinite(trial["seconds"])
            or trial["seconds"] <= 0
        ):
            raise ValueError("invalid output or timing")
        prefixes = [prompt(row, n, task, size, block) for row in rows]
        width = {"window": 64, "reset": 32, "mac": len(prefixes[0])}[mode]
        if len({p[-width:] for p in prefixes}) == 1 and len(set(outputs)) != 1:
            raise ValueError("hidden instruction influenced output")
        if task == "echo":
            if trial["digits"] != reference[mode, group, n]:
                raise ValueError("E000.12 retrieval mismatch")
            if outputs != [s[:size] for s in trials[mode, n, task, 32]["outputs"]]:
                raise ValueError("inconsistent echo prefixes")
        grades = [
            grade(task, block, digit, text) for digit, text in zip(DIGITS, outputs, strict=True)
        ]
        multiple = sum(g["exact"] for g in grades) >= 2
        for i, text in enumerate(outputs):
            yield {
                "mode": mode,
                "context": n,
                "task": task,
                "size": size,
                "group": group,
                "target": DIGITS[i],
                "prompt_tokens": len(prefixes[i]) + 1,
                "output": text,
                **grades[i],
                "multiple": multiple,
                "distinct": len(set(outputs)),
                "batch_ms": trial["seconds"] * 1000,
                "retrieved": reference[mode, group, n][i] == i,
            }


def load(root):
    collect(root / "E00010")
    code = [sha(HERE / f) for f in FILES]
    for model in ("full", "mac"):
        for seed in SEEDS:
            folder = root / "E00010" / "w32" / f"pilot-micro-selective-{model}-L64-H2-{seed}-cpu"
            base = {
                "model": model,
                "seed": seed,
                "parent": json.loads((folder / "run.json").read_text())["identity"],
                "checkpoint": sha(folder / "step-2560-16.pt"),
            }
            ref = {
                (r["mode"], r["group"], r["length"]): r["predictions"]
                for r in retrieval(root / "E00012", base)
                if r["source"] == "write"
            }
            for group in range(GROUPS):
                meta = {
                    **base,
                    "study": "E000.14",
                    "code": code,
                    "group": group,
                    "inputs": fingerprint(list(inputs(group))),
                }
                records = read(root / "E00014" / f"{model}-{seed}-{group}.json", meta)["results"]
                for row in verify(records, model, group, ref):
                    yield {"seed": seed, **row}


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("task", "mode", "context", "size"))
        groups.setdefault(key, []).append(row)
    for (task, mode, n, size), values in sorted(groups.items()):
        yield {
            "task": task,
            "mode": mode,
            "context": n,
            "size": size,
            "trials": len(values),
            **{
                key: mean(v[key] for v in values)
                for key in ("exact", "structure", "answer", "retrieved", "multiple", "distinct")
            },
            "batch_ms": median(v["batch_ms"] for v in values),
        }


def dashboard(rows):
    # No external dependencies or prompt files are needed to inspect the archive.
    data = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    blocks = json.dumps([inputs(g)[1] for g in range(GROUPS)])
    return (
        """<!doctype html><meta charset="utf-8"><title>E000.14 | Conditional generation</title>
<style>
body{margin:4% auto;max-width:1080px;padding:0 1em;background:#faf9f5;color:#123146;font:16px system-ui}
select{margin:6px;padding:5px;font:inherit}table{width:100%;font-variant-numeric:tabular-nums}
td,th{padding:7px;text-align:right;white-space:nowrap}tr:nth-child(3n+1)>*{border-top:1px solid #a5b5bd}
td:nth-child(3){font-weight:bold;background:linear-gradient(to right,#ade1cd var(--p),white 0)}
pre{background:white;line-height:1.6;padding:1em;overflow:auto}small{letter-spacing:2px}
</style>
<small>DRAGGON LAB / E000.14 / FROZEN EPOCH 16</small>
<h1>Can a distant write guide generation?</h1>
<label>Task<select id="task"><option value="program">Preserve register<option value="echo">Repeat digit</select></label>
<label>Symbols<select id="size"><option>8<option>16<option>32</select></label>
<label>Seed<select id="seed"><option>All<option>17<option>42<option>73</select></label>
<p id="rule"></p>
<div style="overflow:auto"><table><thead><tr><th>Context<th>Mode<th>Complete<th>Structure<th>Answer<th>Recall¹<th>2+<th>Distinct<th>Batch ms</tr></thead>
<tbody id="scores"></tbody></table></div>
<p>¹ Recall ranks digits on the E000.12 query. Generation chooses among seven symbols.
2+ is the share of matched sets with at least two correct continuations.
Distinct counts different continuations per four matched prompts. Batch times are medians
for four streams after processing the shared context. Window sees 64 tokens. Reset drops
MAC state at each segment boundary.</p>
<h2>Inspect a matched set</h2>
<label>Context<select id="context"></select></label>
<label>Background<select id="group"></select></label>
<p>Only the digit following the distant R changes. The divider separates the local prompt
ending from the generated text. A check mark indicates complete success.</p>
<pre id="examples"></pre>
<script>
const data=DATA_ROWS, blocks=BLOCK_ROWS, lengths=LENGTH_ROWS
const el=id=>document.getElementById(id)
for(const n of lengths)el('context').add(new Option(n,n))
blocks.forEach((_,i)=>el('group').add(new Option(i,i)))
function draw(){
 const task=el('task').value,size=+el('size').value,seed=el('seed').value
 const selected=data.filter(r=>r.task===task && r.size===size && (seed==='All'||r.seed===+seed))
 el('rule').textContent=task==='echo'?
 'Generate the stored digit repeatedly after Q. Structure requires one repeated digit. Answer scores the first symbol.':
 'Finish three K commands, Q and the stored digit. Structure checks the command layout. Answer scores the last symbol. Prompt length is context plus '+(33-size)+' tokens.'
 let html=''
 for(const n of lengths)for(const mode of ['window','mac','reset']){
  const rows=selected.filter(r=>r.context===n && r.mode===mode)
  const avg=k=>rows.reduce((s,r)=>s+Number(r[k]),0)/rows.length
  const times=rows.map(r=>r.batch_ms).sort((a,b)=>a-b),mid=times.length/2
  html+='<tr><th>'+n+'</th><th>'+mode+'</th>'
  for(const k of ['exact','structure','answer','retrieved','multiple']){
   const pct=(100*avg(k)).toFixed(1)+'%'
   html+='<td style="--p:'+pct+'">'+pct+'</td>'
  }
  html+='<td>'+avg('distinct').toFixed(2)+'</td><td>'+((times[mid-1]+times[mid])/2).toFixed(1)+'</td></tr>'
 }
 el('scores').innerHTML=html
 el('examples').textContent=selected.filter(r=>r.context===+el('context').value && r.group===+el('group').value)
 .map(r=>r.seed+' '+r.mode.padEnd(6)+' '+(r.exact?'✓':'×')+' R'+r.target.repeat(4)+' … '+
 (task==='echo'?'Q':blocks[r.group].slice(0,33-size))+' | '+r.output).join('\\n')
}
document.onchange=draw
draw()
</script>""".replace("DATA_ROWS", data)
        .replace("BLOCK_ROWS", blocks)
        .replace("LENGTH_ROWS", json.dumps(LENGTHS))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    root = parser.parse_args().root
    rows = list(load(root))
    out = root / "E00014"
    write(out / "continuations.csv", rows)
    write(out / "summary.csv", list(summarize(rows)))
    (out / "conditional.html").write_text(dashboard(rows))
    print(len(rows), "scored continuations including nested echo prefixes")
