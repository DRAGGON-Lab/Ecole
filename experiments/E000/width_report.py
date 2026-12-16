"""Pair E000.15 with E000.10 by seed. Positive differences favor MAC."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def contrasts(rows):
    arms = {}
    for row in rows:
        key = row["study"], row["model"], row["seed"]
        if key in arms or row["targets"] != 1310720:
            raise ValueError("duplicate or unequal exposure")
        metrics = {"validation": row["validation_accuracy"], "both": row["both_correct"]}
        for probe in row.get("probes", []):
            if probe["mode"] == "reset":
                continue
            if probe["mode"] != ("window" if row["model"] == "full" else "mac"):
                raise ValueError("wrong probe mode")
            label = f"{probe['task']}@{probe['context']}"
            if label in metrics:
                raise ValueError("duplicate probe")
            metrics[label] = probe["accuracy"]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in metrics.values()):
            raise ValueError("invalid accuracy")
        arms[key] = metrics
    seeds = (17, 42, 73)
    if set(arms) != {
        (study, model, seed)
        for study in ("E000.10", "E000.15")
        for model in ("full", "mac")
        for seed in seeds
    }:
        raise ValueError("require both study pairs for all seeds")
    keys = next(iter(arms.values())).keys()
    if any(row.keys() != keys for row in arms.values()):
        raise ValueError("inconsistent probe sets")
    result = {}
    for metric in keys:
        gaps = {}
        for study in ("E000.10", "E000.15"):
            gaps[study] = [
                arms[study, "mac", s][metric] - arms[study, "full", s][metric] for s in seeds
            ]
        change = [b - a for a, b in zip(gaps["E000.10"], gaps["E000.15"], strict=True)]
        result[metric] = {**gaps, "change": change, "mean_change": mean(change)}
    return {"seeds": seeds, "accuracy_gaps": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(contrasts(json.loads(parser.parse_args().results.read_text())), indent=2))
