"""Intervene on recurrent state at the E000 segment boundary. Validation only."""

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import replace
from pathlib import Path

import torch
from atcg.runtime import load_model_checkpoint
from bench import HERE, TOK, atomic, digest
from tasks import examples

PILOT = HERE.parents[1] / "runs/E000/pilot-micro-recall-mac-L64-H2-17-cpu"
FIELDS = {
    "fast": ("fast_weights",),
    "momentum": ("surprise",),
    "history": ("query_history", "output_query_history", "write_history"),
    "fast_and_momentum": ("fast_weights", "surprise"),
}


def transplant(own, donor, fields):
    """Replace only the named components, in both blocks."""
    blocks = tuple(
        replace(a, **{k: getattr(b, k) for k in fields})
        for a, b in zip(own.blocks, donor.blocks, strict=True)
    )
    return replace(own, blocks=blocks)


def quartet(model, rows):
    ids = torch.tensor([TOK.encode(r, add_bos=True) for r in rows])
    suffix = ids[:, 32:-1]
    labels = ids[:, -1]
    if labels.tolist() != list(range(4)) or not torch.equal(suffix, suffix[:1].expand_as(suffix)):
        raise ValueError("expected four balanced answers and identical second-segment inputs")
    states = tuple(s.detach() for s in model.forward_segment(ids[:, :32]).states)
    donors = states[1:] + states[:1]
    cases = {"carry": states, "reset": None, "whole": donors}
    for name, fields in FIELDS.items():
        cases[name] = tuple(transplant(a, b, fields) for a, b in zip(states, donors, strict=True))
    results = {}
    for name, initial in cases.items():
        logits = model.forward_segment(suffix, initial).logits[:, -1].detach()
        if not torch.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        pred = logits[:, :4].argmax(-1)
        results[name] = {
            "predictions": pred.tolist(),
            "original": pred.eq(labels).float().mean().item(),
            "donor": pred.eq(labels.roll(-1)).float().mean().item(),
            "original_bits": -logits.log_softmax(-1).diagonal().mean().item() / math.log(2),
        }
    if len(set(results["reset"]["predictions"])) != 1:
        raise ValueError("reset lost suffix symmetry")
    if (
        results["whole"]["predictions"]
        != results["carry"]["predictions"][1:] + results["carry"]["predictions"][:1]
    ):
        raise ValueError("whole state swap failed permutation control")
    return results


def load_validation(folder):
    torch.set_num_threads(1)
    spec = json.loads((folder / "run.json").read_text())
    ref = json.loads((folder / "checkpoints.json").read_text())[0]
    if (spec["model"], spec["task"], spec["length"], ref["epoch"]) != (
        "mac",
        "recall",
        64,
        spec["budget"]["epochs"],
    ):
        raise ValueError("requires a completed 64-symbol MAC recall run")
    rows = examples("recall", "validation", spec["budget"]["validation"])
    fingerprint = hashlib.sha256("\n".join(rows).encode()).hexdigest()
    path = folder / ref["file"]
    if fingerprint != spec["hashes"]["validation"] or digest(path) != ref["sha256"]:
        raise ValueError("checkpoint or validation data changed")
    model, loaded = load_model_checkpoint(path)
    if loaded.experiment_state["dataset_fingerprint"] != spec["identity"]:
        raise ValueError("wrong experiment")
    return model, rows, ref, fingerprint


def run(folder):
    model, rows, ref, fingerprint = load_validation(folder)
    groups = [quartet(model, rows[i : i + 4]) for i in range(0, len(rows), 4)]
    summary = {}
    for case in groups[0]:
        summary[case] = {
            k: statistics.mean(g[case][k] for g in groups)
            for k in ("original", "donor", "original_bits")
        }
        print(case, summary[case], groups[0][case]["predictions"])
    atomic(
        folder / "memory_probe.json",
        {
            "checkpoint": ref["sha256"],
            "validation": fingerprint,
            "summary": summary,
            "quartets": groups,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=PILOT)
    run(parser.parse_args().run)
