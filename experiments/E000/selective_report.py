"""Compare complete, matched E000.8 validation runs without loading model weights."""

import argparse
from pathlib import Path
from statistics import mean

if __package__:
    from .report import read_run
else:
    from report import read_run

PROGRAMS = ("K", "R", "KKK", "RRR", "RKK", "KRK", "RRK", "KKR", "RKR", "KRR")
MODES = ("short", "full", "mac", "reset")


def collect(root):
    runs = {}
    protocol = None
    for folder in sorted(root.glob("*-selective-*/run.json")):
        spec, events, _, checkpoint = read_run(folder.parent)
        settings = [
            spec[k]
            for k in (
                "stage",
                "scale",
                "length",
                "horizon",
                "hashes",
                "budget",
                "code",
                "torch",
                "atcg",
            )
        ]
        settings.append(spec["optimizer"]["device"])
        if spec["task"] != "selective" or (protocol is not None and protocol != settings):
            raise ValueError("incompatible protocols")
        protocol = settings
        epochs = spec["budget"]["epochs"]
        events = [v for v in events if v["epoch"] != "test"]
        if checkpoint["epoch"] != epochs or [v["epoch"] for v in events] != list(
            range(1, epochs + 1)
        ):
            raise ValueError(f"incomplete run {folder}")
        key = spec["seed"], spec["model"]
        if key in runs:
            raise ValueError("duplicate run")
        runs[key] = events
    seeds = sorted({k[0] for k in runs})
    if not seeds or set(runs) != {(s, m) for s in seeds for m in MODES[:3]}:
        raise ValueError("require short, full and mac for each seed")
    return runs, seeds


def summary(scores):
    pairs = scores["pairs"].values()
    return [
        scores["final"],
        sum(p["both"] for p in pairs) / sum(p["n"] for p in pairs),
        *(scores["programs"][k] for k in PROGRAMS),
        scores["final_bits"],
    ]


def render(runs, seeds):
    epochs = len(next(iter(runs.values())))
    options = "".join(f"<option>{x}</option>" for x in ["Mean", *seeds])
    tables = []
    for epoch in range(epochs, 0, -1):
        for seed in ["Mean", *seeds]:
            subset = seeds if seed == "Mean" else [seed]
            rows = []
            for mode in MODES:
                model = "mac" if mode == "reset" else mode
                field = "reset" if mode == "reset" else "normal"
                values = [summary(runs[s, model][epoch - 1][field]) for s in subset]
                scores = [mean(column) for column in zip(*values, strict=True)]
                cells = "".join(f'<td style="--p:{x:.2%}">{x:.1%}</td>' for x in scores[:-1])
                rows.append(f"<tr><th>{mode}</th>{cells}<td>{scores[-1]:.3f}</td></tr>")
            tables.append(
                f'<tbody data-seed="{seed}" data-epoch="{epoch}">' + "".join(rows) + "</tbody>"
            )
    headings = "".join(f"<th>{k}</th>" for k in ("Mode", "Overall", "Both", *PROGRAMS, "Bits"))
    return f"""<!doctype html><meta charset="utf-8"><title>E000.8 | Conditional memory</title>
<style>
body {{font:16px system-ui;background:#fafaf6;color:#102e38;margin:5%}}
table {{border-spacing:4px;font-variant-numeric:tabular-nums}}
td,th {{padding:12px 7px;text-align:right}}
td {{background:linear-gradient(to right,#ace2cf var(--p,0%),#ebeeeb 0)}}
td:nth-child(3) {{font-weight:bold}} select,input {{margin:1em}}
</style>
<small>DRAGGON LAB / E000.8 / VALIDATION</small>
<h1>When should memory change?</h1>
<p>K keeps the stored digit. R replaces it with the next candidate. Read programs left to right.</p>
<label>Training seed<select id="seed">{options}</select></label>
<label>Epoch<input type="range" min="1" max="{epochs}" value="{epochs}" id="epoch"></label>
<output id="number"></output>
<div style="overflow:auto"><table><thead><tr>{headings}</tr></thead>{"".join(tables)}</table></div>
<p><b>Both</b> requires correct answers to both instructions when flipping the final command
changes the answer. Copying the last candidate scores 55% overall and 0% on Both.</p>
<p>Reset clears MAC state before the second segment. Short and reset have no access to
the original digit on K and KKK. Bits measures final answer loss over the full vocabulary.
Lower is better. Accuracy ranks only the four digits.</p>
<script>
function update() {{
 const epoch = document.querySelector('#epoch').value
 const seed = document.querySelector('#seed').value
 document.querySelector('#number').value = epoch
 document.querySelectorAll('tbody').forEach(t => {{
   t.hidden = t.dataset.seed !== seed || t.dataset.epoch !== epoch
 }})
}}
document.oninput = update
update()
</script>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/E0008"))
    root = parser.parse_args().root
    runs, seeds = collect(root)
    (root / "selective.html").write_text(render(runs, seeds))
    print("Final validation", "overall", "both", *PROGRAMS, "bits")
    for mode in MODES:
        field = "reset" if mode == "reset" else "normal"
        values = [summary(runs[s, "mac" if field == "reset" else mode][-1][field]) for s in seeds]
        print(mode, *(round(mean(col), 4) for col in zip(*values, strict=True)))
