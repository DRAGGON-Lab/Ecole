"""Frozen E000 validation sweep with shared prefixes and a fixed final query."""

import argparse
import hashlib
import math
import random
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from bench import TOK, atomic
from memory_probe import PILOT, load_validation

LENGTHS = (64, 128, 256, 512, 1024)


def score(logits):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite final logits")
    digits = logits[:, :4]
    labels = torch.arange(4)
    pred = digits.argmax(-1)
    return {
        "predictions": pred.tolist(),
        "accuracy": pred.eq(labels).float().mean().item(),
        "bits": -logits.log_softmax(-1).diagonal().mean().item() / math.log(2),
        "digit_probability": digits.softmax(-1).diagonal().mean().item(),
    }


def advance(model, inputs, states):
    out = model.forward_segment(inputs, states)
    return tuple(s.detach() for s in out.states), out.logits[:, -1].detach()


def distractors(index):
    rng = random.Random(f"E000-retention-v1/{index}")
    noise = "".join(rng.choices("0123", k=max(LENGTHS) - 64))
    extra = torch.tensor(TOK.encode(noise)).reshape(-1, 32)
    return extra, hashlib.sha256(noise.encode()).hexdigest()


def probe(model, rows, index, midpoint=False):
    ids = torch.tensor([TOK.encode(r, add_bos=True) for r in rows])
    query = ids[:, 32:-1]
    if (
        ids.shape != (4, 65)
        or ids[:, -1].tolist() != list(range(4))
        or not query.eq(query[0]).all()
    ):
        raise ValueError("invalid validation quartet")
    states, _ = advance(model, ids[:, :32], None)
    _, reset = advance(model, query, None)
    control = score(reset)
    if len(set(control["predictions"])) != 1:
        raise ValueError("reset symmetry broken")
    extra, noise_hash = distractors(index)
    results = {}
    if midpoint:
        extra = extra[:1]
    for i in range(len(extra) + 1):
        length = 64 + i * 32
        if length in ((96,) if midpoint else LENGTHS):
            # Discard the query branch so no earlier query can refresh the cue.
            _, logits = advance(model, query, states)
            results[length] = score(logits)
        if i < len(extra):
            states, _ = advance(model, extra[i].repeat(4, 1), states)
    return {
        "index": index,
        "extra_sha256": noise_hash,
        "reset": control,
        "lengths": results,
    }


def worker(folder, rank, workers, midpoint):
    model, rows, ref, fp = load_validation(folder)
    results = []
    for i in range(rank, len(rows) // 4, workers):
        results.append(probe(model, rows[4 * i : 4 * i + 4], i, midpoint))
        if rank == 0:
            print("Quartet", i + 1, "of", len(rows) // 4, flush=True)
    return ref["sha256"], fp, results


def run(folder, workers=1, midpoint=False):
    if workers == 1:
        parts = [worker(folder, 0, 1, midpoint)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(worker, folder, i, workers, midpoint) for i in range(workers)]
            parts = [f.result() for f in futures]
    if len({(c, v) for c, v, _ in parts}) != 1:
        raise ValueError("inputs changed during evaluation")
    groups = sorted([g for _, _, part in parts for g in part], key=lambda g: g["index"])
    summary = {}
    for length in (96,) if midpoint else LENGTHS:
        scores = [g["lengths"][length] for g in groups]
        acc = [s["accuracy"] for s in scores]
        summary[length] = {
            "accuracy": statistics.mean(acc),
            "quartet_se": statistics.stdev(acc) / math.sqrt(len(groups)),
            "correct": int(sum(acc) * 4),
            "bits": statistics.mean(s["bits"] for s in scores),
            "digit_probability": statistics.mean(s["digit_probability"] for s in scores),
            "distinct_predictions": statistics.mean(len(set(s["predictions"])) for s in scores),
        }
        print(length, summary[length])
    atomic(
        folder / ("midpoint.json" if midpoint else "retention.json"),
        {
            "protocol": "E000-retention-v1",
            "checkpoint": parts[0][0],
            "validation": parts[0][1],
            "summary": summary,
            "quartets": groups,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PILOT)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    parser.add_argument(
        "--midpoint", action="store_true", help="Only evaluate the exploratory 96-symbol condition"
    )
    args = parser.parse_args()
    run(args.run, args.workers, args.midpoint)
