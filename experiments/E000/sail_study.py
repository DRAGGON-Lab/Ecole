"""E000.16d. Matched CPU comparisons on the frozen 4SAIL small linear release."""

import argparse
import dataclasses
import fcntl
import inspect
import json
import math
import random
import signal
import time
import zipfile
from pathlib import Path

import atcg.models
import bench
import torch
from atcg.runtime import (
    load_checkpoint,
    restore_ordered_trainer,
    save_checkpoint,
    validate_ordered_model,
)
from atcg.sequence import FixedAlphabetTokenizer
from exposure import fingerprint
from exposure_report import SEEDS
from fidelity import SOURCES
from sail4.corpus import verify
from sail4.languages import ALPHABET, oracle_bits
from sail_report import report as summarize

SOURCE = Path("runs/4SAIL/v1/small-linear")
RELEASE = "a94d2ea08229804769ebbff979f1a06f27f3430ef933568bf814eba238e44cf9"
ROOT = Path("runs/E00016d")
LANGUAGES = ("S01", "S02", "S03")
SEGMENTS = {"transformer64": 64, "transformer256": 256, "mac": 32}
SPAN = 256
TOK = FixedAlphabetTokenizer(alphabet=ALPHABET)


def preflight():
    bench.ready("cpu")
    for module, expected in SOURCES.items():
        if bench.digest(Path(inspect.getfile(module))) != expected:
            raise ValueError("different synbio-torch source")
    if verify(SOURCE)["fingerprint"] != RELEASE:
        raise ValueError("expected 4SAIL v1 small linear")


def documents(language, smoke):
    if language not in LANGUAGES:
        raise ValueError("unknown language")
    rows = []
    for split in ("train", "validation"):
        docs = (SOURCE / language / f"{split}.txt").read_text().splitlines()
        if smoke:
            docs = [docs[0][:391], docs[1][:417]] if split == "train" else [docs[0][:273]]
        rows.append(docs)
    return rows


def make(arm, width, seed):
    return bench.make(
        "mac" if arm == "mac" else "full",
        "micro",
        SEGMENTS[arm],
        "cpu",
        seed,
        TOK,
        width=width == 4,
    )


def batches(rows, segment):
    return bench.dataset(rows, segment, SPAN // segment, TOK)


def schedule(ds):
    """Compare exact target order and document offsets independent of segmentation."""
    return fingerprint(
        [
            [
                (
                    h.stream_id,
                    h.segments[0].token_offset,
                    [token for seg in h.segments for token in seg.target_ids],
                )
                for h in batch
            ]
            for batch in ds.iter_batches(bench.BATCH)
        ]
    )


def matched(rows, width, seed):
    if width not in (2, 4):
        raise ValueError("invalid memory expansion")
    sizes = {}
    orders = set()
    for arm, segment in SEGMENTS.items():
        trainer = make(arm, width, seed)
        sizes[arm] = trainer.model.parameter_count()
        orders.add(schedule(batches(rows, segment)))
    if set(sizes) != {"mac", "transformer64", "transformer256"}:
        raise ValueError("both matched Transformer controls are required")
    if len(orders) != 1 or any(abs(n / sizes["mac"] - 1) > 0.05 for n in sizes.values()):
        raise ValueError("unmatched order or trainable parameters")
    return sizes, orders.pop()


def score(trainer, validation, reset=False):
    metrics = validate_ordered_model(
        trainer.model,
        validation,
        pad_id=TOK.pad_id,
        batch_size=bench.BATCH,
        device="cpu",
        reset_state_each_segment=reset,
        offset_boundaries=(128, 4608),
    )
    if not math.isfinite(metrics.mean_nll):
        raise FloatingPointError("nonfinite validation loss")
    return dataclasses.asdict(metrics)


def history_for(folder):
    entries = json.loads((folder / "checkpoints.json").read_text())
    for e in entries:
        if e["file"] != f"step-{int(e['step'])}-{int(e['epoch'])}.pt":
            raise ValueError("invalid checkpoint filename")
    return entries


def intact(folder):
    for entry in history_for(folder):
        path = folder / entry["file"]
        if path.is_file() and bench.digest(path) == entry["sha256"]:
            return entry
        print("Skipping damaged checkpoint", path, flush=True)
    raise ValueError(f"no intact checkpoint in {folder}")


def commit(folder, trainer, state, previous):
    step = trainer.state.step
    path = folder / f"step-{step}-{state['epoch']}.pt"
    save_checkpoint(
        path,
        model=trainer.model,
        optimizer=trainer.optimizer,
        training_state=trainer.state,
        stream_state=trainer.state_store.state_dict(),
        experiment_state={**state, "python_rng": random.getstate()},
    )
    entry = {
        "file": path.name,
        "sha256": bench.digest(path),
        "step": step,
        "epoch": state["epoch"],
        "targets": trainer.state.tokens_seen,
    }
    history = history_for(folder) if previous else []
    kept = [entry]
    for item in history:
        if (
            (item == previous or item.get("boundary"))
            and item["step"] <= step
            and item["file"] != path.name
        ):
            kept.append(item)
    entry["boundary"] = state["global_batch_index"] == 0
    bench.atomic(folder / "checkpoints.json", kept)
    bench.atomic(
        folder / "metrics.json",
        {
            "identity": state["dataset_fingerprint"],
            "checkpoint": entry,
            "steps": state["steps"],
            "epochs": state["epochs"],
        },
    )
    for old in history:
        if old not in kept and old["file"] != path.name:
            (folder / old["file"]).unlink(missing_ok=True)
    return entry


def run_arm(folder, arm, common, train, validation, stop, interval):
    folder.mkdir(parents=True, exist_ok=True)
    trainer = make(arm, common["width"], common["seed"])
    ds = batches(train, trainer.segment_length)
    val = batches(validation, trainer.segment_length)
    spec = {
        **common,
        "arm": arm,
        "model": trainer.model.config.to_dict(),
        "optimizer": dataclasses.asdict(trainer.config),
        "state_elements": trainer.model.recurrent_state_elements(),
        "gradient_horizon": SPAN // trainer.segment_length,
    }
    identity = fingerprint(spec)
    manifest = folder / "run.json"
    prev = None
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if saved["identity"] != identity or saved["spec"] != spec:
            raise ValueError(f"incompatible run {folder}")
    elif any(folder.iterdir()):
        raise ValueError(f"unidentified run {folder}")
    else:
        bench.atomic(
            manifest, {"identity": identity, "ecole": bench.revision(bench.HERE), "spec": spec}
        )
    if (folder / "checkpoints.json").exists():
        prev = intact(folder)
        path = folder / prev["file"]
        restore_ordered_trainer(str(path), trainer, dataset_fingerprint=identity)
        state = dict(load_checkpoint(path).experiment_state)
        random.setstate(state.pop("python_rng"))
        if (prev["step"], prev["targets"], prev["epoch"]) != (
            trainer.state.step,
            trainer.state.tokens_seen,
            state["epoch"],
        ):
            raise ValueError("checkpoint index mismatch")
        if len(state["steps"]) != trainer.state.step or len(state["epochs"]) != state["epoch"]:
            raise ValueError("inconsistent progress")
        bench.atomic(
            folder / "metrics.json",
            {
                "identity": identity,
                "checkpoint": prev,
                "steps": state["steps"],
                "epochs": state["epochs"],
            },
        )
    else:
        state = {
            "epoch": 0,
            "global_batch_index": 0,
            "dataset_fingerprint": identity,
            "steps": [],
            "epochs": [],
        }
        prev = commit(folder, trainer, state, None)
    last = time.monotonic()
    for epoch in range(state["epoch"], common["epochs"]):
        for i, batch in enumerate(ds.iter_batches(bench.BATCH)):
            if i < state["global_batch_index"]:
                continue
            row = bench.step(trainer, batch)
            state["steps"].append({"epoch": epoch + 1, **row})
            state["global_batch_index"] = i + 1
            if stop() or time.monotonic() - last >= interval:
                prev = commit(folder, trainer, state, prev)
                last = time.monotonic()
                if stop():
                    return None
        if (
            trainer.state_store.active_streams
            or trainer.state.tokens_seen != (epoch + 1) * common["targets"]
        ):
            raise ValueError("stream boundary or exposure mismatch")
        metrics = score(trainer, val)
        if metrics["token_count"] != common["validation_targets"]:
            raise ValueError("validation exposure mismatch")
        record = {
            "epoch": epoch + 1,
            "targets": trainer.state.tokens_seen,
            "validation": metrics,
            "excess_bits": metrics["bits_per_token"] - common["oracle_bits"],
        }
        if arm == "mac" and epoch + 1 == common["epochs"]:
            record["reset"] = score(trainer, val, True)
        state["epochs"].append(record)
        state.update(epoch=epoch + 1, global_batch_index=0)
        prev = commit(folder, trainer, state, prev)
        last = time.monotonic()
        print(folder, epoch + 1, round(metrics["bits_per_token"], 5), "bits/symbol", flush=True)
        if stop():
            return None
    return {
        **state["epochs"][-1],
        "identity": identity,
        "parameters": common["counts"][arm],
        "checkpoint": prev["sha256"],
        "seconds": sum(r["seconds"] for r in state["steps"]),
    }


def group(root, language, width, seed, smoke, stop, interval=300):
    train, val = documents(language, smoke)
    counts, order = matched(train, width, seed)
    total = sum(map(len, val))
    common = {
        "study": "E000.16d",
        "language": language,
        "width": width,
        "seed": seed,
        "smoke": smoke,
        "counts": counts,
        "order": order,
        "release": RELEASE,
        "epochs": 1 if smoke else 5,
        "targets": sum(map(len, train)),
        "validation_targets": total,
        "oracle_bits": sum(oracle_bits(language, "linear", row) for row in val) / total,
        "alphabet": ALPHABET,
        "horizon_targets": SPAN,
        "torch": str(torch.__version__),
        "atcg": bench.revision(Path(atcg.models.__file__).parent),
        "code": [
            bench.digest(f)
            for f in (Path(__file__), bench.HERE / "bench.py", bench.HERE / "sail4/languages.py")
        ],
    }
    base = root / f"{language}-{width}x-{seed}"
    results = {}
    for arm in SEGMENTS:
        if stop():
            return None
        result = run_arm(base / arm, arm, common, train, val, stop, interval)
        if result is None:
            return None
        results[arm] = result
    if len({r["targets"] for r in results.values()}) != 1:
        raise ValueError("different training exposure")
    mac = results["mac"]["validation"]["bits_per_token"]
    gaps = {
        arm: r["validation"]["bits_per_token"] - mac for arm, r in results.items() if arm != "mac"
    }
    report = {"protocol": common, "results": results, "mac_advantage_bits": gaps}
    bench.atomic(base / "comparison.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "full", "status"))
    parser.add_argument("--language", choices=LANGUAGES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--width", type=int, choices=(2, 4))
    args = parser.parse_args()
    smoke = args.action == "smoke"
    root = ROOT / ("smoke" if smoke else "full")
    languages = (args.language,) if args.language else LANGUAGES
    seeds = (args.seed,) if args.seed else ((17,) if smoke else SEEDS)
    widths = (args.width,) if args.width else (2, 4)
    if args.action == "status":
        for seed in seeds:
            for language in languages:
                for width in widths:
                    base = root / f"{language}-{width}x-{seed}"
                    for arm in SEGMENTS:
                        path = base / arm
                        if not (path / "checkpoints.json").is_file():
                            print(path, "pending")
                            continue
                        ref = intact(path)
                        print(
                            path,
                            "epochs",
                            ref["epoch"],
                            "steps",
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

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight()
        reports = {}
        for seed in seeds:
            for language in languages:
                for width in widths:
                    report = group(root, language, width, seed, smoke, lambda: stopping)
                    if report is None:
                        print("Paused. Repeat the command to continue.")
                        return
                    reports[f"{language}-{width}x-{seed}"] = report
        if not (args.language or args.seed or args.width):
            bench.atomic(root / "results.json", reports)
            with zipfile.ZipFile(root / "analysis.tmp", "w", zipfile.ZIP_DEFLATED) as bundle:
                bundle.write(root / "results.json", "results.json")
                for key in reports:
                    for arm in SEGMENTS:
                        for name in ("run.json", "metrics.json", "checkpoints.json"):
                            rel = Path(key) / arm / name
                            bundle.write(root / rel, rel)
            (root / "analysis.tmp").replace(root / "analysis.zip")
            summarize(root / "analysis.zip")
            print("Complete", root / "analysis.zip")


if __name__ == "__main__":
    main()
