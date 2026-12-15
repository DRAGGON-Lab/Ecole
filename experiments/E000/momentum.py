"""E000.7: matched step lengths and competing cues on artificial validation streams."""

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from bench import TOK, atomic
from memory_probe import PILOT, load_validation
from retention import advance, distractors, score

# Gate multipliers, not absolute eta values. Replay a reference norm separately
# for each example, block and position. Keep the optimizer-like buffer native.
CONDITIONS = {
    "native": (1.0, None),
    "zero": (0.0, None),
    "half": (0.5, None),
    "nine_tenths": (0.9, None),
    "zero_large": (0.0, "native"),
    "native_small": (1.0, "zero"),
}
TASKS = ("noise", "competing")


def step_size(old, new):
    delta = torch.cat([(new[k] - v).reshape(-1) for k, v in old.items()])
    return delta.double().norm().item()


def instrument(memory, multiplier, targets, norms):
    write = memory._write

    def wrapper(weights, momentum, key, value, gates, position, create_graph):
        if create_graph or position != len(norms) % 32:
            raise RuntimeError("requires ordered 32-step evaluation")
        if multiplier != 1:
            gates = replace(gates, eta={k: v * multiplier for k, v in gates.eta.items()})
        proposed, buffer = write(weights, momentum, key, value, gates, position, create_graph)
        with torch.no_grad():
            size = step_size(weights, proposed)
            if not math.isfinite(size) or size <= 0:
                raise FloatingPointError("undefined step direction")
            if targets is not None:
                target = targets[len(norms)]
                scale = target / size
                proposed = type(proposed)(
                    (k, (v + (proposed[k] - v) * scale).requires_grad_(True))
                    for k, v in weights.items()
                )
                size = step_size(weights, proposed)
                if not math.isclose(size, target, rel_tol=1e-4, abs_tol=1e-7):
                    raise FloatingPointError("step length mismatch")
            norms.append(size)
        return proposed, buffer

    return wrapper


def intervene(model, inputs, states, multiplier, targets=None):
    norms = [[] for _ in model.blocks]
    with ExitStack() as stack:
        for j, block in enumerate(model.blocks):
            memory = block.mac.memory
            ref = None if targets is None else targets[j]
            stack.enter_context(
                patch.object(memory, "_write", instrument(memory, multiplier, ref, norms[j]))
            )
        result, _ = advance(model, inputs, states)
    if any(len(layer) != inputs.numel() for layer in norms):
        raise RuntimeError("incomplete update trace")
    return result, norms


def challenge(task, index):
    noise, sha = distractors(index)
    middle = noise[0].repeat(4, 1)
    if task == "noise":
        return middle, sha, None
    if task != "competing":
        raise ValueError("unknown synthetic task")
    # Vary the second digit, always different from the first. Every quartet
    # contains each original digit once and each competitor once.
    new = (torch.arange(4) + 1 + index % 3) % 4
    middle[:, :6] = torch.tensor([TOK.encode(str(d) * 4 + "Q" + str(d)) for d in new.tolist()])
    return middle, sha, new


def measure(model, rows, index, task, prior):
    ids = torch.tensor([TOK.encode(r, add_bos=True) for r in rows])
    query = ids[:, 32:-1]
    if (
        ids.shape != (4, 65)
        or ids[:, -1].tolist() != list(range(4))
        or not query.eq(query[0]).all()
    ):
        raise ValueError("invalid quartet")
    middle, sha, new = challenge(task, index)
    if sha != prior["extra_sha256"] or index != prior["index"]:
        raise ValueError("changed distractors")
    before, _ = advance(model, ids[:, :32], None)
    traces = {}
    results = {}
    for name, (factor, reference) in CONDITIONS.items():
        target = traces.get(reference)
        state, norms = intervene(model, middle, before, factor, target)
        traces[name] = norms
        _, logits = advance(model, query, state)
        row = score(logits)
        if new is not None:
            row["new"] = torch.tensor(row["predictions"]).eq(new).float().mean().item()
            row["new_bits"] = -logits.log_softmax(-1)[
                torch.arange(4), new
            ].mean().item() / math.log(2)
        elif name in ("native", "zero"):
            old = prior["scores"]["adaptive" if name == "native" else "no_momentum"]
            if old["predictions"] != row["predictions"] or not math.isclose(
                old["bits"], row["bits"], abs_tol=1e-5
            ):
                raise ValueError("E000.6 replication failed")
        row["mean_step"] = [statistics.mean(v) for v in norms]
        if target is not None:
            row["max_relative_error"] = max(
                abs(a / b - 1)
                for layer, ref in zip(norms, target, strict=True)
                for a, b in zip(layer, ref, strict=True)
            )
        results[name] = row
    return {
        "index": index,
        "extra_sha256": sha,
        "competitor": None if new is None else new.tolist(),
        "scores": results,
    }


def worker(folder, task, rank, n):
    model, rows, ref, fp = load_validation(folder)
    prior = json.loads((folder / "gates.json").read_text())
    if (ref["sha256"], fp) != (prior["checkpoint"], prior["validation"]) or len(rows) != 4 * len(
        prior["quartets"]
    ):
        raise ValueError("wrong E000.6 run")
    groups = []
    for i in range(rank, len(rows) // 4, n):
        groups.append(measure(model, rows[4 * i : 4 * i + 4], i, task, prior["quartets"][i]))
        if rank == 0 and i % 16 == 0:
            print(task, prior["seed"], i + 1, flush=True)
    return (ref["sha256"], fp, prior["seed"]), groups


def summarize(groups):
    summary = {}
    for name in CONDITIONS:
        values = [g["scores"][name] for g in groups]
        row = {
            key: statistics.mean(r[key] for r in values)
            for key in ("accuracy", "bits", "new", "new_bits")
            if key in values[0]
        }
        row["mean_step"] = [
            statistics.mean(v) for v in zip(*(r["mean_step"] for r in values), strict=True)
        ]
        row["max_relative_error"] = max(r.get("max_relative_error", 0) for r in values)
        summary[name] = row
    return summary


def run(folder, task, n=1):
    if n == 1:
        parts = [worker(folder, task, 0, 1)]
    else:
        with ProcessPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(worker, folder, task, i, n) for i in range(n)]
            parts = [job.result() for job in jobs]
    if len({p[0] for p in parts}) != 1:
        raise ValueError("mixed checkpoints")
    (checkpoint, validation, seed), _ = parts[0]
    groups = sorted([g for _, part in parts for g in part], key=lambda g: g["index"])
    summary = summarize(groups)
    atomic(
        folder / f"momentum_{task}.json",
        {
            "protocol": "E000.7-v1",
            "task": task,
            "checkpoint": checkpoint,
            "validation": validation,
            "seed": seed,
            "summary": summary,
            "quartets": groups,
        },
    )
    print(task, seed, {k: (v["accuracy"], v.get("new")) for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=PILOT)
    p.add_argument("--task", choices=TASKS, default="noise")
    p.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = p.parse_args()
    run(args.run, args.task, args.workers)
