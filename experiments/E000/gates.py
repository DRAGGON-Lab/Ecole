"""E000.6: paired interventions on the middle segment of artificial recall."""

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import torch
from bench import TOK, atomic
from memory_probe import PILOT, load_validation
from retention import advance, distractors, score

PROTOCOL = "E000.6-v1"
GATES = {"no_decay": "alpha", "no_momentum": "eta", "no_new_gradient": "theta"}


def disable(gates, name):
    return replace(
        gates, **{name: {k: torch.zeros_like(v) for k, v in getattr(gates, name).items()}}
    )


def middle_state(model, inputs, before, condition):
    if condition == "freeze":
        out = model.forward_segment(inputs, before, memory_mode="frozen")
        return tuple(s.detach() for s in out.states)
    if condition == "adaptive":
        return advance(model, inputs, before)[0]
    name = GATES[condition]
    calls = [0] * len(model.blocks)

    def hook(i):
        def intervene(module, args, gates):
            calls[i] += 1
            return disable(gates, name)

        return intervene

    with ExitStack() as stack:
        for i, block in enumerate(model.blocks):
            stack.enter_context(block.mac.memory.gates.register_forward_hook(hook(i)))
        states, _ = advance(model, inputs, before)
    if calls != [len(before)] * len(model.blocks):
        raise RuntimeError(f"unexpected gate calls {calls}")
    return states


def measure(model, rows, index):
    ids = torch.tensor([TOK.encode(r, add_bos=True) for r in rows])
    query = ids[:, 32:-1]
    if (
        ids.shape != (4, 65)
        or ids[:, -1].tolist() != list(range(4))
        or not query.eq(query[0]).all()
    ):
        raise ValueError("invalid recall quartet")
    noise, sha = distractors(index)
    middle = noise[0].repeat(4, 1)
    before, _ = advance(model, ids[:, :32], None)

    def read(state):
        return score(advance(model, query, state)[1])

    scores = {"baseline64": read(before)}
    after = middle_state(model, middle, before, "adaptive")
    scores["adaptive"] = read(after)
    for case in (*GATES, "freeze"):
        scores[case] = read(middle_state(model, middle, before, case))
    # Replicate E000.5: only restore fast weights for the named block.
    for j in range(2):
        restored = tuple(
            replace(
                a,
                blocks=tuple(
                    replace(block, fast_weights=b.blocks[i].fast_weights) if i == j else block
                    for i, block in enumerate(a.blocks)
                ),
            )
            for a, b in zip(after, before, strict=True)
        )
        scores[f"restore_layer_{j + 1}"] = read(restored)
    return {"index": index, "extra_sha256": sha, "scores": scores}


def worker(folder, rank, n):
    model, rows, ref, fp = load_validation(folder)
    groups = []
    for i in range(rank, len(rows) // 4, n):
        groups.append(measure(model, rows[4 * i : 4 * i + 4], i))
        if rank == 0 and i % 16 == 0:
            print("Processed quartet", i + 1, flush=True)
    return ref["sha256"], fp, groups


def summarize(groups):
    results = {}
    for case in groups[0]["scores"]:
        values = [g["scores"][case] for g in groups]
        diffs = [
            v["accuracy"] - g["scores"]["adaptive"]["accuracy"]
            for v, g in zip(values, groups, strict=True)
        ]
        results[case] = {
            "accuracy": statistics.mean(v["accuracy"] for v in values),
            "bits": statistics.mean(v["bits"] for v in values),
            "gain": statistics.mean(diffs),
            "gain_se": statistics.stdev(diffs) / math.sqrt(len(groups)),
            "correct": sum(int(4 * v["accuracy"]) for v in values),
        }
    return results


def run(folder, n=1):
    if n == 1:
        parts = [worker(folder, 0, 1)]
    else:
        with ProcessPoolExecutor(max_workers=n) as pool:
            jobs = [pool.submit(worker, folder, i, n) for i in range(n)]
            parts = [job.result() for job in jobs]
    if len({(c, f) for c, f, _ in parts}) != 1:
        raise ValueError("mixed checkpoints")
    groups = sorted([g for _, _, part in parts for g in part], key=lambda g: g["index"])
    summary = summarize(groups)
    spec = json.loads((folder / "run.json").read_text())
    if [g["index"] for g in groups] != list(range(spec["budget"]["validation"] // 4)):
        raise ValueError("incomplete validation")
    with (folder / "metrics.jsonl").open() as f:
        final = next(
            json.loads(line)
            for line in f
            if '"validation"' in line and json.loads(line)["epoch"] == spec["budget"]["epochs"]
        )
    if final["normal"]["groups"] != [g["scores"]["baseline64"]["accuracy"] for g in groups]:
        raise ValueError("64-symbol accuracy changed")
    if not math.isclose(final["normal"]["final_bits"], summary["baseline64"]["bits"], abs_tol=1e-5):
        raise ValueError("64-symbol loss changed")
    for prior_name, cases in [
        ("forgetting", {"adaptive": "adaptive", "freeze": "freeze_middle"}),
        ("dynamics", {"restore_layer_1": "restore_layer_1", "restore_layer_2": "restore_layer_2"}),
    ]:
        path = folder / (prior_name + ".json")
        if not path.exists():
            continue
        prior = json.loads(path.read_text())
        if (prior["checkpoint"], prior["validation"]) != parts[0][:2]:
            raise ValueError("wrong reference")
        for g, old in zip(groups, prior["quartets"], strict=True):
            if g["index"] != old["index"]:
                raise ValueError("wrong quartet")
            for key, other in cases.items():
                scores = old["scores" if prior_name == "forgetting" else "cases"][other]
                got = g["scores"][key]
                if got["predictions"] != scores["predictions"] or not math.isclose(
                    got["bits"], scores["bits"], abs_tol=1e-5
                ):
                    raise ValueError(f"failed to reproduce {key}")
    atomic(
        folder / "gates.json",
        {
            "protocol": PROTOCOL,
            "seed": spec["seed"],
            "identity": spec["identity"],
            "checkpoint": parts[0][0],
            "validation": parts[0][1],
            "summary": summary,
            "quartets": groups,
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PILOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    run(args.run, args.workers)
