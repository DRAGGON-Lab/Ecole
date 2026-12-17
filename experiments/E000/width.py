"""Audit, compare and optionally probe paired E000.15 synthetic models."""

import argparse
import dataclasses
import inspect
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import atcg.models
import torch
from atcg.runtime import load_model_checkpoint
from bench import HERE, OrderedComparisonTrainer, atomic, digest, make, ready, revision
from conditional import evaluate
from conditional_report import FILES, verify
from conditional_tasks import inputs
from context_report import verify as verify_retrieval
from context_tasks import GROUPS, LENGTHS, SOURCES, stream
from exposure import fingerprint
from exposure_report import SEEDS, audit
from long_context import probe
from selective import BUDGETS, partitions
from selective_report import summary
from transfer import TOKENIZER


def archive(root, name, seed, smoke, wide):
    stage = "smoke" if smoke else "pilot"
    folder = root / "w32" / f"{stage}-micro-selective-{name}-L64-H2-{seed}-cpu"
    spec, events = audit(folder, width=wide, smoke=smoke)
    ref = make(name, "micro", 64, "cpu", seed, TOKENIZER, width=wide)
    budget = dataclasses.replace(BUDGETS[stage], epochs=2 if smoke else 16, scale="micro")
    expected = {
        "stage": stage,
        "seed": seed,
        "model": name,
        "scale": "micro",
        "model_config": ref.model.config.to_dict(),
        "params": ref.model.parameter_count(),
        "state": ref.model.recurrent_state_elements(),
        "optimizer": dataclasses.asdict(ref.config),
        "torch": str(torch.__version__),
        "atcg": revision(Path(atcg.models.__file__).parent),
        "runtime": digest(Path(inspect.getfile(OrderedComparisonTrainer))),
        "budget": dataclasses.asdict(budget),
        "hashes": partitions("selective", budget, 64)[1],
    }
    for key, value in expected.items():
        if spec[key] != value:
            raise ValueError(f"unexpected {key} in {folder}")
    if wide and spec["code"] != [
        digest(HERE / f) for f in ("bench.py", "tasks.py", "selective.py", "exposure.py")
    ]:
        raise ValueError("different width driver")
    path = folder / ("step-10-2.pt" if smoke else "step-2560-16.pt")
    identity = json.loads((folder / "run.json").read_text())["identity"]
    model, loaded = load_model_checkpoint(path)
    if (
        model.training
        or model.config != ref.model.config
        or loaded.experiment_state["dataset_fingerprint"] != identity
        or loaded.training_state.step != (10 if smoke else 2560)
        or loaded.training_state.tokens_seen != events[-1]["targets"]
    ):
        raise ValueError("checkpoint disagrees with run")
    meta = {
        "study": spec["study"],
        "model": name,
        "seed": seed,
        "identity": identity,
        "checkpoint": digest(path),
    }
    return model, meta, events


def trials(model, group, lengths):
    retrieval = []
    for source in SOURCES:
        result = probe(model, stream(source, group), lengths)
        for (mode, n), scores in result.items():
            row = {"source": source, "mode": mode, "length": n, **scores}
            verify_retrieval(row)
            retrieval.append(row)
    return {"retrieval": retrieval, "generation": evaluate(model, *inputs(group), lengths=lengths)}


def evaluate_groups(model, meta, out, smoke):
    lengths = (64, 128) if smoke else LENGTHS
    out.mkdir(parents=True, exist_ok=True)
    code = {
        f: digest(HERE / f)
        for f in (*FILES, "width.py", "conditional_report.py", "context_report.py")
    }
    before = {k: v.clone() for k, v in model.state_dict().items()}
    values = defaultdict(list)
    for group in range(1 if smoke else GROUPS):
        path = out / f"{meta['study']}-{meta['model']}-{meta['seed']}-{group}.json"
        expected = {**meta, "code": code, "group": group, "lengths": list(lengths)}
        if path.exists():
            data = json.loads(path.read_text())
            if data["metadata"] != expected or data["digest"] != fingerprint(data["results"]):
                raise ValueError(f"incompatible probe archive {path}")
            results = data["results"]
        else:
            results = trials(model, group, lengths)
            torch.testing.assert_close(before, model.state_dict(), rtol=0, atol=0)
        ref = {}
        for r in results["retrieval"]:
            verify_retrieval(r)
            key = (r["mode"], group, r["length"])
            values[r["mode"], r["length"], r["source"]].append(r["correct"] / 4)
            if r["source"] == "write":
                ref[key] = r["predictions"]
        for r in verify(results["generation"], meta["model"], group, ref, lengths=lengths):
            values[r["mode"], r["context"], f"{r['task']}-{r['size']}"].append(int(r["exact"]))
        if not path.exists():
            atomic(path, {"metadata": expected, "digest": fingerprint(results), "results": results})
    return [
        {"mode": mode, "context": n, "task": task, "accuracy": mean(scores)}
        for (mode, n, task), scores in sorted(values.items())
    ]


def compare(root, historical, smoke, seed, probes):
    ready("cpu")
    seeds = (seed,) if seed is not None else ((17,) if smoke else SEEDS)
    arms = [(root, True)] if smoke else [(historical, False), (root, True)]
    rows = []
    for s in seeds:
        for folder, wide in arms:
            for name in ("full", "mac"):
                model, meta, events = archive(folder, name, s, smoke, wide)
                last = events[-1]
                accuracy, paired, *_ = summary(last["normal"])
                row = {
                    **meta,
                    "params": model.parameter_count(),
                    "targets": last["targets"],
                    "training_seconds": last["seconds"],
                    "validation_accuracy": accuracy,
                    "both_correct": paired,
                    "answer_bits": last["normal"]["final_bits"],
                    "reset_accuracy": last.get("reset", {}).get("final"),
                }
                if probes:
                    row["probes"] = evaluate_groups(
                        model, meta, root / "probes" / ("smoke" if smoke else "pilot"), smoke
                    )
                rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/E00015"))
    parser.add_argument("--historical", type=Path, default=Path("runs/E00010"))
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--probes", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.root, args.historical, not args.pilot, args.seed, args.probes),
            indent=2,
            allow_nan=False,
        )
    )
