"""Read a completed E000.16d bundle without importing the training environment."""

import argparse
import csv
import json
import math
import zipfile
from pathlib import Path
from statistics import mean

ARMS = ("transformer64", "transformer256", "mac")


def paired_rows(bundle):
    with zipfile.ZipFile(bundle) as z:
        groups = json.loads(z.read("results.json"))
        smoke = groups["S01-2x-17"]["protocol"]["smoke"]
        seeds = (17,) if smoke else (17, 42, 73)
        expected = {
            f"{lang}-{width}x-{seed}"
            for lang in ("S01", "S02", "S03")
            for width in (2, 4)
            for seed in seeds
        }
        if set(groups) != expected:
            raise ValueError("incomplete comparison matrix")
        for key, group in groups.items():
            spec = group["protocol"]
            if (
                spec["smoke"] != smoke
                or key != f"{spec['language']}-{spec['width']}x-{spec['seed']}"
                or set(group["results"]) != set(ARMS)
            ):
                raise ValueError("missing or mislabelled comparison")
            epochs = {}
            for arm in ARMS:
                metrics = json.loads(z.read(f"{key}/{arm}/metrics.json"))
                run = json.loads(z.read(f"{key}/{arm}/run.json"))
                index = json.loads(z.read(f"{key}/{arm}/checkpoints.json"))
                result = group["results"][arm]
                if (
                    run["identity"] != result["identity"]
                    or metrics["identity"] != run["identity"]
                    or any(run["spec"][k] != v for k, v in spec.items())
                    or run["spec"]["arm"] != arm
                    or metrics["checkpoint"] != index[0]
                    or result["checkpoint"] != index[0]["sha256"]
                    or len(metrics["epochs"]) != spec["epochs"]
                    or result["parameters"] != spec["counts"][arm]
                    or abs(result["parameters"] / spec["counts"]["mac"] - 1) > 0.05
                    or result["validation"] != metrics["epochs"][-1]["validation"]
                ):
                    raise ValueError(f"incompatible paired metrics for {key}/{arm}")
                epochs[arm] = metrics["epochs"]
            for i in range(spec["epochs"]):
                bits = {}
                for arm in ARMS:
                    event = epochs[arm][i]
                    val = event["validation"]
                    if (
                        event["epoch"] != i + 1
                        or event["targets"] != (i + 1) * spec["targets"]
                        or val["token_count"] != spec["validation_targets"]
                        or not math.isfinite(val["bits_per_token"])
                    ):
                        raise ValueError("invalid exposure or validation")
                    bits[arm] = val["bits_per_token"]
                reset = epochs["mac"][i].get("reset", {})
                yield {
                    "stage": "smoke" if smoke else "full",
                    "language": spec["language"],
                    "width": spec["width"],
                    "seed": spec["seed"],
                    "epoch": i + 1,
                    "training_targets": (i + 1) * spec["targets"],
                    "oracle": spec["oracle_bits"],
                    **bits,
                    "reset": reset.get("bits_per_token", ""),
                    "mac_gain_vs_64": bits["transformer64"] - bits["mac"],
                    "mac_gain_vs_256": bits["transformer256"] - bits["mac"],
                }


def report(bundle):
    rows = list(paired_rows(bundle))
    output = bundle.with_name("paired.csv")
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(rows[0]["stage"], "· final validation bits/symbol · lower is better")
    print("Language  Width   Oracle     T64    T256     MAC   Reset")
    last = max(r["epoch"] for r in rows)
    for language in ("S01", "S02", "S03"):
        for width in (2, 4):
            matched = [
                r
                for r in rows
                if r["language"] == language and r["width"] == width and r["epoch"] == last
            ]
            print(
                language,
                f"{width:10}×",
                *(f"{mean(r[k] for r in matched):7.4f}" for k in ("oracle", *ARMS, "reset")),
            )
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    report(parser.parse_args().bundle)
