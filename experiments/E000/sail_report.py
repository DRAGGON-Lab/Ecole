"""Read completed E000.16d and E000.16e bundles without the training environment."""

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
        if not groups:
            raise ValueError("empty comparison matrix")
        first = next(iter(groups.values()))["protocol"]
        study = first["study"]
        if study not in ("E000.16d", "E000.16e"):
            raise ValueError("unknown study")
        extended = study == "E000.16e"
        smoke = first["smoke"]
        seeds = (17,) if smoke else (17, 42, 73)
        expected = {
            f"{lang}-{width}x-{seed}"
            for lang in (("S03",) if extended else ("S01", "S02", "S03"))
            for width in (2, 4)
            for seed in seeds
        }
        if set(groups) != expected:
            raise ValueError("incomplete comparison matrix")
        for key, group in groups.items():
            spec = group["protocol"]
            if (
                spec["study"] != study
                or spec["smoke"] != smoke
                or key != f"{spec['language']}-{spec['width']}x-{spec['seed']}"
                or set(group["results"]) != set(ARMS)
            ):
                raise ValueError("missing or mislabelled comparison")
            if extended and (
                (spec["parent_epoch"], spec["epochs"]) != ((1, 3) if smoke else (5, 16))
                or set(spec["parents"]) != set(ARMS)
            ):
                raise ValueError("invalid continuation protocol")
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
                if extended:
                    parent = spec["parents"][arm]
                    inherited = metrics["epochs"][spec["parent_epoch"] - 1]
                    if (
                        run["identity"] == parent["identity"]
                        or inherited["epoch"] != spec["parent_epoch"]
                        or not index[0]["boundary"]
                        or index[0]["epoch"] != spec["epochs"]
                        or index[0]["targets"] != spec["epochs"] * spec["targets"]
                    ):
                        raise ValueError(f"invalid continuation progress for {key}/{arm}")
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
                if (
                    extended
                    and i + 1 in (spec["parent_epoch"], spec["epochs"])
                    and (
                        reset.get("token_count") != spec["validation_targets"]
                        or not math.isfinite(reset["bits_per_token"])
                    )
                ):
                    raise ValueError(f"missing MAC reset evaluation for {key}")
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
    for language in sorted({r["language"] for r in rows}):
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
    if last == 16:
        print("S03 · change from epoch 5 in bits/symbol · negative means improvement")
        print("Width  Epoch      T64      T256       MAC")
        for width in (2, 4):
            by_epoch = {
                e: [r for r in rows if r["width"] == width and r["epoch"] == e]
                for e in (5, 6, 8, 12, 16)
            }
            for epoch in (6, 8, 12, 16):
                print(
                    f"{width:4}× {epoch:6}",
                    *(
                        f"{mean(r[k] for r in by_epoch[epoch]) - mean(r[k] for r in by_epoch[5]):+9.5f}"
                        for k in ARMS
                    ),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    report(parser.parse_args().bundle)
