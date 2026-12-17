"""Synchronized E000.15 device timings using the pilot batches. No weights are saved."""

import json
import os
import platform
import statistics
import sys
import traceback

import torch
from bench import BATCH, dataset, make, ready, step
from selective import BUDGETS, partitions
from transfer import TOKENIZER


def measure(arm, device, rows, repeats):
    ready(device)
    trainer = make(arm, "micro", 64, device, 17, TOKENIZER, width=True)
    batches = dataset(rows, trainer.segment_length, 2, TOKENIZER).iter_batches(BATCH)
    samples = []
    for i in range(repeats + 1):
        row = step(trainer, next(batches), 32)
        samples.append(row)
        print(device, arm, i, row["seconds"], file=sys.stderr, flush=True)
    seconds = statistics.median(r["seconds"] for r in samples[1:])
    return {"samples": samples, "median_seconds": seconds, "targets_per_second": 512 / seconds}


def benchmark():
    if os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("disable MPS fallback before comparing devices")
    rows, hashes = partitions("selective", BUDGETS["pilot"], 64)
    results = {}
    for device in ("cpu", "mps"):
        results[device] = {}
        for arm in ("full", "mac"):
            try:
                results[device][arm] = measure(
                    arm, device, rows["train"], 20 if arm == "full" else 3
                )
            except RuntimeError:
                if device == "cpu":
                    raise
                results[device][arm] = {"error": traceback.format_exc()}
    totals = {
        dev: sum(m["median_seconds"] for m in arms.values()) * 2560 * 3
        for dev, arms in results.items()
        if all("median_seconds" in m for m in arms.values())
    }
    return {
        "torch": str(torch.__version__),
        "macos": platform.mac_ver()[0],
        "mps_available": torch.backends.mps.is_available(),
        "hashes": hashes,
        "results": results,
        "estimated_training_seconds": totals,
        "fastest_shared_device": min(totals, key=totals.get),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
