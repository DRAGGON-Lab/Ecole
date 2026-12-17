"""E000.5. Trace writes, then read each fast-weight snapshot in a fixed context."""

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


def vector(values):
    return torch.cat([x.detach().reshape(-1) for x in values.values()]).double()


def recorder(memory, log):
    write = memory._write

    def trace(weights, momentum, key, value, gates, position, create_graph):
        new, surprise = write(weights, momentum, key, value, gates, position, create_graph)
        if position == 0:
            log.append(([weights], []))
        snapshots, metrics = log[-1]
        if len(snapshots) != position + 1:
            raise RuntimeError("unexpected MAC write order")
        initial = vector(snapshots[0])
        prev = vector(weights)
        now = vector(new)
        with torch.no_grad():
            averages = {}
            for name in ("alpha", "eta", "theta"):
                gate = getattr(gates, name)
                # Count each channel once, excluding repeated biases and normalization.
                averages[name] = (
                    torch.cat(
                        [
                            gate[k][position].flatten()
                            for k in ("in_projection.weight", "out_projection.weight")
                        ]
                    )
                    .double()
                    .mean()
                    .item()
                )
            metrics.append(
                dict(
                    norm=now.norm().item(),
                    cosine=torch.cosine_similarity(initial, now, dim=0).item(),
                    update=(now - prev).norm().item(),
                    momentum=vector(surprise).norm().item(),
                    **averages,
                )
            )
        snapshots.append(new)
        return new, surprise

    return trace


def replay(start, logs, k, layers):
    return tuple(
        replace(
            s,
            blocks=tuple(
                replace(b, fast_weights=logs[j][i][0][k]) if j in layers else b
                for j, b in enumerate(s.blocks)
            ),
        )
        for i, s in enumerate(start)
    )


def measure(model, rows, index, prior, positions):
    ids = torch.tensor([TOK.encode(r, add_bos=True) for r in rows])
    query = ids[:, 32:-1]
    extra, sha = distractors(index)
    if prior["extra_sha256"] != sha or index != prior["index"]:
        raise ValueError("wrong distractors")
    middle = extra[0].repeat(4, 1)
    before, _ = advance(model, ids[:, :32], None)
    plain, normal_logits = advance(model, middle, before)
    logs = [[], []]
    with ExitStack() as stack:
        for layer, log in zip(model.blocks, logs, strict=True):
            mem = layer.mac.memory
            stack.enter_context(patch.object(mem, "_write", recorder(mem, log)))
        after, traced_logits = advance(model, middle, before)
    torch.testing.assert_close(normal_logits, traced_logits, rtol=0, atol=0)
    for a, b in zip(plain, after, strict=True):
        for first, second in zip(a.blocks, b.blocks, strict=True):
            torch.testing.assert_close(first.state_dict(), second.state_dict(), rtol=0, atol=0)

    def read(state):
        return score(advance(model, query, state)[1])

    curve = {k: read(replay(before, logs, k, (0, 1))) for k in positions}
    cases = {"adaptive": read(after)}
    for j in range(2):
        cases[f"restore_layer_{j + 1}"] = read(replay(after, logs, 0, (j,)))
    for case, current in (("adaptive", cases["adaptive"]), ("post_fast_only", curve[32])):
        reference = prior["scores"][case]
        if reference["predictions"] != current["predictions"] or not math.isclose(
            reference["bits"], current["bits"], abs_tol=1e-5
        ):
            raise ValueError("E000.4 mismatch")
    traces = []
    for log in logs:
        if len(log) != 4 or any(len(metrics) != 32 for _, metrics in log):
            raise RuntimeError("incomplete write trace")
        traces.append(
            [
                {key: statistics.mean(x[key] for x in step) for key in step[0]}
                for step in zip(*(m for _, m in log), strict=True)
            ]
        )
    return {"index": index, "curve": curve, "cases": cases, "layers": traces}


def worker(folder, rank, n):
    model, rows, ref, fp = load_validation(folder)
    prior = json.loads((folder / "forgetting.json").read_text())
    if (ref["sha256"], fp) != (prior["checkpoint"], prior["validation"]) or len(rows) != 4 * len(
        prior["quartets"]
    ):
        raise ValueError("E000.4 identity mismatch")
    groups = []
    for i in range(rank, len(rows) // 4, n):
        groups.append(measure(model, rows[4 * i : 4 * i + 4], i, prior["quartets"][i], range(33)))
        if rank == 0:
            print("Processed quartet", i + 1, flush=True)
    return ref["sha256"], fp, groups


def aggregate(results):
    a = [x["accuracy"] for x in results]
    return {
        "accuracy": statistics.mean(a),
        "se": statistics.stdev(a) / math.sqrt(len(a)),
        "bits": statistics.mean(x["bits"] for x in results),
    }


def run(folder, n=1):
    if n == 1:
        parts = [worker(folder, 0, 1)]
    else:
        with ProcessPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(worker, folder, i, n) for i in range(n)]
            parts = [job.result() for job in jobs]
    if len({(c, f) for c, f, _ in parts}) != 1:
        raise ValueError("mixed runs")
    groups = sorted([g for _, _, part in parts for g in part], key=lambda g: g["index"])
    curve = [aggregate([g["curve"][i] for g in groups]) for i in range(33)]
    cases = {k: aggregate([g["cases"][k] for g in groups]) for k in groups[0]["cases"]}
    layers = [
        [
            {
                key: statistics.mean(g["layers"][j][i][key] for g in groups)
                for key in groups[0]["layers"][j][i]
            }
            for i in range(32)
        ]
        for j in range(2)
    ]
    atomic(
        folder / "dynamics.json",
        {
            "protocol": "E000.5-v1",
            "checkpoint": parts[0][0],
            "validation": parts[0][1],
            "curve": curve,
            "cases": cases,
            "layers": layers,
            "quartets": groups,
        },
    )
    print(cases)
    print([x["accuracy"] for x in curve])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PILOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.run, args.workers)
