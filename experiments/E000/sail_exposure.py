"""E000.16e. Extend the verified 4SAIL S03 comparisons in a separate run tree."""

import argparse
import dataclasses
import fcntl
import json
import random
import signal
import tempfile
import zipfile
from pathlib import Path

import atcg.models
import bench
import sail_study as base
import torch
from atcg.runtime import load_checkpoint, restore_ordered_trainer
from exposure import fingerprint
from sail_report import report

ROOT = Path("runs/E00016e")
STUDY = "E000.16e"


def matrix(smoke):
    for seed in (17,) if smoke else base.SEEDS:
        for width in (2, 4):
            yield f"S03-{width}x-{seed}", width, seed


def arm_spec(common, arm, trainer):
    # Match the frozen E000.16d run_arm identity, including the optimizer and horizon.
    return {
        **common,
        "arm": arm,
        "model": trainer.model.config.to_dict(),
        "optimizer": dataclasses.asdict(trainer.config),
        "state_elements": trainer.model.recurrent_state_elements(),
        "gradient_horizon": base.SPAN // trainer.segment_length,
    }


def protocol(source, train, val, width, seed, smoke):
    counts, order = base.matched(train, width, seed)
    validation_targets = sum(map(len, val))
    expected = {
        "study": "E000.16d",
        "language": "S03",
        "width": width,
        "seed": seed,
        "smoke": smoke,
        "counts": counts,
        "order": order,
        "release": base.RELEASE,
        "epochs": 1 if smoke else 5,
        "targets": sum(map(len, train)),
        "validation_targets": validation_targets,
        "oracle_bits": sum(base.oracle_bits("S03", "linear", row) for row in val)
        / validation_targets,
        "alphabet": base.ALPHABET,
        "horizon_targets": base.SPAN,
        "torch": str(torch.__version__),
        "atcg": bench.revision(Path(atcg.models.__file__).parent),
        "code": [
            bench.digest(path)
            for path in (
                Path(base.__file__),
                bench.HERE / "bench.py",
                bench.HERE / "sail4/languages.py",
            )
        ],
    }
    group = json.loads((source / "comparison.json").read_text())
    if group["protocol"] != expected or set(group["results"]) != set(base.SEGMENTS):
        raise ValueError(f"incompatible parent comparison {source}")
    parents = {}
    for arm, result in group["results"].items():
        trainer = base.make(arm, width, seed)
        spec = arm_spec(expected, arm, trainer)
        manifest = json.loads((source / arm / "run.json").read_text())
        identity = fingerprint(spec)
        if (
            manifest["spec"] != spec
            or identity != manifest["identity"]
            or result["identity"] != identity
        ):
            raise ValueError(f"incompatible parent identity {source / arm}")
        parents[arm] = {"identity": identity, "checkpoint": result["checkpoint"]}
    return {
        **expected,
        "study": STUDY,
        "epochs": 3 if smoke else 16,
        "parent_epoch": expected["epochs"],
        "parents": parents,
        "continuation_code": bench.digest(Path(__file__)),
    }


def restore_parent(source, arm, common, train):
    """Only a complete epoch boundary is eligible. Never fall back to an earlier parent."""
    parent = common["parents"][arm]
    epoch = common["parent_epoch"]
    trainer = base.make(arm, common["width"], common["seed"])
    steps = epoch * sum(
        1 for _ in base.batches(train, trainer.segment_length).iter_batches(bench.BATCH)
    )
    targets = epoch * common["targets"]
    entry = base.history_for(source)[0]
    path = source / entry["file"]
    if (
        not entry["boundary"]
        or (entry["epoch"], entry["step"], entry["targets"]) != (epoch, steps, targets)
        or entry["sha256"] != parent["checkpoint"]
        or bench.digest(path) != parent["checkpoint"]
    ):
        raise ValueError(f"invalid final parent checkpoint {source}")
    cursor = restore_ordered_trainer(str(path), trainer, dataset_fingerprint=parent["identity"])
    state = dict(load_checkpoint(path).experiment_state)
    metrics = json.loads((source / "metrics.json").read_text())
    if (
        cursor != 0
        or trainer.state_store.active_streams
        or (trainer.state.step, trainer.state.tokens_seen) != (steps, targets)
        or state["epoch"] != epoch
        or len(state["epochs"]) != epoch
        or len(state["steps"]) != steps
        or metrics["checkpoint"] != entry
        or metrics["identity"] != parent["identity"]
        or metrics["epochs"] != state["epochs"]
        or metrics["steps"] != state["steps"]
    ):
        raise ValueError(f"inconsistent parent progress {source}")
    random.setstate(state.pop("python_rng"))
    return trainer, state


def initialize(source, folder, arm, common, train):
    """Publish a complete initial checkpoint before handing control to the original runner."""
    if folder.exists():
        manifest = json.loads((folder / "run.json").read_text())
        spec = arm_spec(common, arm, base.make(arm, common["width"], common["seed"]))
        if manifest["spec"] != spec or manifest["identity"] != fingerprint(spec):
            raise ValueError(f"incompatible continuation {folder}")
        entry = base.intact(folder)
        if not common["parent_epoch"] <= entry["epoch"] <= common["epochs"]:
            raise ValueError(f"invalid continuation epoch {folder}")
        return entry
    trainer, state = restore_parent(source, arm, common, train)
    spec = arm_spec(common, arm, trainer)
    identity = fingerprint(spec)
    state["dataset_fingerprint"] = identity
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=f".{arm}-") as tmp:
        staging = Path(tmp)
        bench.atomic(
            staging / "run.json",
            {"identity": identity, "spec": spec, "ecole": bench.revision(bench.HERE)},
        )
        entry = base.commit(staging, trainer, state, None)
        staging.rename(folder)
    return entry


def finish(root, reports):
    bench.atomic(root / "results.json", reports)
    tmp = root / "analysis.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(root / "results.json", "results.json")
        for key in reports:
            for arm in base.SEGMENTS:
                for name in ("run.json", "metrics.json", "checkpoints.json"):
                    rel = Path(key) / arm / name
                    bundle.write(root / rel, rel)
    tmp.replace(root / "analysis.zip")
    report(root / "analysis.zip")
    print("Complete", root / "analysis.zip")


def execute(root, parents, smoke, prepare_only, stop):
    train, val = base.documents("S03", smoke)
    plans = {}
    # Check the entire matrix before taking even one extra optimizer step.
    for key, width, seed in matrix(smoke):
        common = protocol(parents / key, train, val, width, seed, smoke)
        plans[key] = common
        for arm in base.SEGMENTS:
            if stop():
                return False
            entry = initialize(parents / key / arm, root / key / arm, arm, common, train)
            print(key, arm, "ready at epoch", entry["epoch"], "step", entry["step"])
    if prepare_only:
        print("Prepared", len(plans) * len(base.SEGMENTS), "runs. No training performed.")
        return True
    reports = {}
    for key, common in plans.items():
        results = {}
        for arm in base.SEGMENTS:
            if stop():
                return False
            result = base.run_arm(root / key / arm, arm, common, train, val, stop, 300)
            if result is None:
                return False
            if result["targets"] != common["epochs"] * common["targets"]:
                raise ValueError("incorrect final exposure")
            results[arm] = result
        mac = results["mac"]["validation"]["bits_per_token"]
        gaps = {
            arm: r["validation"]["bits_per_token"] - mac
            for arm, r in results.items()
            if arm != "mac"
        }
        reports[key] = {"protocol": common, "results": results, "mac_advantage_bits": gaps}
        bench.atomic(root / key / "comparison.json", reports[key])
    finish(root, reports)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "smoke", "full", "status"))
    args = parser.parse_args()
    smoke = args.action == "smoke"
    stage = "smoke" if smoke else "full"
    root = ROOT / stage
    if args.action == "status":
        for key, _, _ in matrix(False):
            for arm in base.SEGMENTS:
                folder = root / key / arm
                if not folder.exists():
                    print(key, arm, "pending")
                    continue
                ref = base.intact(folder)
                print(
                    key,
                    arm,
                    "epochs",
                    ref["epoch"],
                    "/ 16 steps",
                    ref["step"],
                    "targets",
                    ref["targets"],
                )
        return

    stopping = False

    def interrupt(*_):
        nonlocal stopping
        if stopping:
            raise KeyboardInterrupt
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base.preflight()
        if not execute(root, base.ROOT / stage, smoke, args.action == "prepare", lambda: stopping):
            print("Paused. Repeat the command to continue.")


if __name__ == "__main__":
    main()
