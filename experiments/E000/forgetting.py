"""E000.4: intervene only around the extra 32 digits of E000.3."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
from bench import TOK, atomic
from memory_probe import FIELDS, PILOT, load_validation, transplant
from retention import advance, distractors, score


def swap_fast(base, source):
    return tuple(transplant(a, b, FIELDS["fast"]) for a, b in zip(base, source, strict=True))


def intervene(model, rows, index):
    ids = torch.tensor([TOK.encode(row, add_bos=True) for row in rows])
    query = ids[:, 32:-1]
    if (
        ids.shape != (4, 65)
        or ids[:, -1].tolist() != list(range(4))
        or not query.eq(query[0]).all()
    ):
        raise ValueError("invalid recall quartet")
    extra, noise_hash = distractors(index)
    middle = extra[0].repeat(4, 1)
    before, _ = advance(model, ids[:, :32], None)
    after, _ = advance(model, middle, before)
    frozen = model.forward_segment(middle, before, memory_mode="frozen")
    protected = tuple(s.detach() for s in frozen.states)
    for original, held in zip(before, protected, strict=True):
        for a, b in zip(original.blocks, held.blocks, strict=True):
            for field in FIELDS["fast_and_momentum"]:
                torch.testing.assert_close(getattr(a, field), getattr(b, field), rtol=0, atol=0)

    cases = {
        "adaptive": after,
        "freeze_middle": protected,
        "restore_fast": swap_fast(after, before),
        "reset": None,
        "post_fast_only": swap_fast(before, after),
    }
    scores = {}
    for name, states in cases.items():
        # Each final query starts from its own state and resumes adaptive writes.
        _, logits = advance(model, query, states)
        scores[name] = score(logits)
    if len(set(scores["reset"]["predictions"])) != 1:
        raise ValueError("reset symmetry broken")
    return {"index": index, "extra_sha256": noise_hash, "scores": scores}


def check_reference(result, ref):
    if (result["index"], result["extra_sha256"]) != (ref["index"], ref["extra_sha256"]):
        raise ValueError("different distractors")
    for case, prior in (("adaptive", ref["lengths"]["96"]), ("reset", ref["reset"])):
        current = result["scores"][case]
        if current["predictions"] != prior["predictions"] or not math.isclose(
            current["bits"], prior["bits"], abs_tol=1e-5
        ):
            raise ValueError(f"{case} failed to reproduce midpoint")


def run(folder):
    model, rows, ref, fp = load_validation(folder)
    prior = json.loads((folder / "midpoint.json").read_text())
    if (prior["checkpoint"], prior["validation"]) != (ref["sha256"], fp):
        raise ValueError("midpoint and checkpoint mismatch")
    groups = []
    for i, reference in zip(range(len(rows) // 4), prior["quartets"], strict=True):
        result = intervene(model, rows[4 * i : 4 * i + 4], i)
        check_reference(result, reference)
        groups.append(result)
        if len(groups) % 16 == 0:
            print(len(groups), "quartets complete", flush=True)
    summary = {}
    for name in groups[0]["scores"]:
        values = [g["scores"][name] for g in groups]
        gains = [
            v["accuracy"] - g["scores"]["adaptive"]["accuracy"]
            for v, g in zip(values, groups, strict=True)
        ]
        summary[name] = {
            "correct": sum(int(4 * v["accuracy"]) for v in values),
            "accuracy": statistics.mean(v["accuracy"] for v in values),
            "bits": statistics.mean(v["bits"] for v in values),
            "gain": statistics.mean(gains),
            "gain_se": statistics.stdev(gains) / math.sqrt(len(groups)),
        }
        print(name, summary[name])
    atomic(
        folder / "forgetting.json",
        {
            "protocol": "E000.4-v1",
            "checkpoint": ref["sha256"],
            "validation": fp,
            "summary": summary,
            "quartets": groups,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PILOT)
    run(parser.parse_args().run)
