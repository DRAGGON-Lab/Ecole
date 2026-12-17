"""Launch or resume the CPU E000.15 matrix, verify evaluations and package measurements."""

import argparse
import csv
import fcntl
import json
import platform
import resource
import sys
import time
import zipfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

import bench
import conditional_report
import context_report
import torch
import width
from context_tasks import GROUPS, SOURCES
from exposure_report import SEEDS
from report import read_run
from width_report import contrasts

RUNS = Path("runs")
ARMS = ("full", "mac")
BASE = RUNS / "E00010"
TIMINGS = RUNS / "E00015-device.json"


def folder(root, smoke, arm, seed):
    stage = "smoke" if smoke else "pilot"
    return root / "w32" / f"{stage}-micro-selective-{arm}-L64-H2-{seed}-cpu"


def status(path):
    if not (path / "run.json").exists():
        return "start", 0
    spec, _, _, ref = read_run(path)
    if spec["study"] != "E000.15":
        raise ValueError(f"wrong study in {path}")
    return ("complete" if ref["epoch"] == spec["budget"]["epochs"] else "resume"), ref["step"]


def log(root, event, **data):
    entry = {"utc": datetime.now(UTC).isoformat(), "event": event, **data}
    with (root / "sessions.jsonl").open("a") as f:
        f.write(json.dumps(entry, allow_nan=False) + "\n")
    print(event, data, flush=True)


def train_pair_member(root, smoke, arm, seed, pause):
    path = folder(root, smoke, arm, seed)
    action, step = status(path)
    if action != "complete":
        log(root, action, model=arm, seed=seed, step=step)
        start = time.monotonic()
        args = [
            action,
            "--width",
            "--stage",
            "smoke" if smoke else "pilot",
            "--model",
            arm,
            "--seed",
            str(seed),
            "--root",
            str(root),
        ]
        if pause:
            args += ["--pause-at", str(pause)]
        bench.train(bench.parse(args))
        action, step = status(path)
        log(
            root,
            "completed" if action == "complete" else "paused",
            model=arm,
            seed=seed,
            step=step,
            wall_seconds=time.monotonic() - start,
            process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        )
        if action != "complete":
            return False
    width.archive(root, arm, seed, smoke, True)
    print("Verified", path)
    return True


def historical_probes():
    """Reuse independently verified earlier E000.12/14 results when present."""
    if not all((RUNS / name).is_dir() for name in ("E00012", "E00014")):
        return {}
    scores = defaultdict(lambda: defaultdict(list))
    for r in conditional_report.load(RUNS):
        arm = "full" if r["mode"] == "window" else "mac"
        scores[arm, r["seed"]][r["mode"], r["context"], f"{r['task']}-{r['size']}"].append(
            int(r["exact"])
        )
    for arm in ARMS:
        for seed in SEEDS:
            path = folder(BASE, False, arm, seed)
            base = {
                "seed": seed,
                "model": arm,
                "parent": json.loads((path / "run.json").read_text())["identity"],
                "checkpoint": bench.digest(path / "step-2560-16.pt"),
            }
            for r in context_report.retrieval(RUNS / "E00012", base):
                scores[arm, seed][r["mode"], r["length"], r["source"]].append(r["accuracy"])
    return {
        key: [
            {"mode": mode, "context": n, "task": task, "accuracy": mean(v)}
            for (mode, n, task), v in sorted(group.items())
        ]
        for key, group in scores.items()
    }


def epoch_table(path, rows, smoke):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = None
        for row in rows:
            source = BASE if row["study"] == "E000.10" else path.parent
            run = folder(source, smoke, row["model"], row["seed"])
            spec, events, _, _ = read_run(run)
            for e in events:
                if e["epoch"] == "test":
                    continue
                record = {
                    k: row[k]
                    for k in ("study", "model", "seed", "params", "identity", "checkpoint")
                }
                record["final_checkpoint_sha256"] = record.pop("checkpoint")
                record.update(
                    state_elements=spec["state"],
                    epoch=e["epoch"],
                    targets=e["targets"],
                    active_seconds=e["seconds"],
                    targets_per_second=e["targets"] / e["seconds"],
                    weighted_train_bits=e["train_bits"],
                    validation_bits=e["normal"]["bits"],
                    answer_bits=e["normal"]["final_bits"],
                    accuracy=e["normal"]["final"],
                    reset_accuracy=e.get("reset", {}).get("final"),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
    temp.replace(path)


def package(root, rows, smoke, reused):
    """Only include metrics, metadata and synthetic probe outputs, never model weights."""
    temp = root / "analysis.zip.tmp"
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
        if TIMINGS.is_file():
            z.write(TIMINGS, "device_benchmark.json")
        for name in (
            "sessions.jsonl",
            "environment.json",
            "epochs.csv",
            "results.json",
            "comparison.json",
        ):
            z.write(root / name, name)
        for row in rows:
            old = row["study"] == "E000.10"
            path = folder(BASE if old else root, smoke, row["model"], row["seed"])
            for name in ("run.json", "metrics.jsonl", "checkpoints.json"):
                z.write(path / name, f"{row['study']}/{path.name}/{name}")
            prefix = f"{row['model']}-{row['seed']}-"
            for group in range(1 if smoke else GROUPS):
                if old and reused:
                    for source in SOURCES:
                        name = f"{prefix}{source}-{group}.json"
                        z.write(RUNS / "E00012" / name, f"probes/E00012/{name}")
                    name = f"{prefix}{group}.json"
                    z.write(RUNS / "E00014" / name, f"probes/E00014/{name}")
                else:
                    cache = root / "probes" / ("smoke" if smoke else "pilot")
                    name = f"{row['study']}-{prefix}{group}.json"
                    z.write(cache / name, f"probes/{name}")
    temp.replace(root / "analysis.zip")


def launch(root, smoke, pause):
    bench.ready("cpu")
    seeds = (17,) if smoke else SEEDS
    log(root, "session", smoke=smoke, revision=bench.revision(bench.HERE), device="cpu")
    bench.atomic(
        root / "environment.json",
        {
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
            "mps_visible": torch.backends.mps.is_available(),
            "device": "cpu",
            "launcher_sha256": bench.digest(Path(__file__)),
            "evaluation_sha256": bench.digest(bench.HERE / "width.py"),
        },
    )
    previous = {}
    if not smoke:
        for seed in seeds:
            for arm in ARMS:
                width.archive(BASE, arm, seed, False, False)
        previous = historical_probes()
        log(root, "historical_verified", cached_models=len(previous))
    for seed in seeds:
        for arm in ARMS:
            if not train_pair_member(root, smoke, arm, seed, pause):
                print("Run the same command again to continue.")
                return
    rows = width.compare(root, BASE, smoke, None, False)
    for row in rows:
        arm, seed = row["model"], row["seed"]
        old = row["study"] == "E000.10"
        if old and previous:
            row["probes"] = previous[arm, seed]
            continue
        log(root, "evaluating", study=row["study"], model=arm, seed=seed)
        start = time.monotonic()
        model, meta, _ = width.archive(BASE if old else root, arm, seed, smoke, not old)
        row["probes"] = width.evaluate_groups(
            model, meta, root / "probes" / ("smoke" if smoke else "pilot"), smoke
        )
        log(
            root,
            "evaluated",
            study=row["study"],
            model=arm,
            seed=seed,
            wall_seconds=time.monotonic() - start,
        )
    bench.atomic(root / "results.json", rows)
    bench.atomic(root / "comparison.json", {"smoke_only": True} if smoke else contrasts(rows))
    epoch_table(root / "epochs.csv", rows, smoke)
    log(root, "verified", models=len(rows))
    package(root, rows, smoke, bool(previous))
    print("Finished. Analysis bundle", root / "analysis.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("smoke", "full", "status", "benchmark"))
    parser.add_argument("--pause-at", type=int, help="stop at this global step in a smoke run")
    args = parser.parse_args()
    smoke = args.action == "smoke"
    if args.pause_at is not None and (not smoke or not 1 <= args.pause_at < 10):
        parser.error("--pause-at accepts smoke steps 1 to 9 only")
    root = RUNS / ("E00015-smoke" if smoke else "E00015")
    if args.action == "status":
        for seed in SEEDS:
            for arm in ARMS:
                state, step = status(folder(root, False, arm, seed))
                probes = len(list((root / "probes" / "pilot").glob(f"E000.15-{arm}-{seed}-*.json")))
                print(arm, seed, state, f"step {step}/2560", f"probe files {probes}/{GROUPS}")
        if (root / "analysis.zip").is_file():
            print("Analysis bundle", root / "analysis.zip")
        return
    if args.action == "benchmark":
        from width_speed import benchmark

        result = benchmark()
        bench.atomic(TIMINGS, result)
        print(json.dumps(result, indent=2))
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / "launcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(root, smoke, args.pause_at)


if __name__ == "__main__":
    main()
