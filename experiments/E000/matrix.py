"""Print the predeclared E000 run grid. Never launches jobs or opens test results."""

import argparse
import shlex
import sys
from pathlib import Path

if __package__:
    from .tasks import MODELS, TASKS
else:
    from tasks import MODELS, TASKS


def grid(phase):
    if phase == "controls":
        for task in TASKS:
            for model in MODELS:
                yield "pilot", task, model, 2, 17, 64
    elif phase == "confirm":
        for seed in (17, 42, 73):
            for model in MODELS:
                yield "study", "recall", model, 2, seed, 64
            # The one-segment gradient condition is a separate sensitivity analysis.
            for model in ("short", "mac"):
                yield "study", "recall", model, 1, seed, 64
    else:
        # Exploratory retraining at increasing lengths, without transfer claims.
        for length in (128, 256, 512, 1024):
            for model in MODELS:
                yield "study", "recall", model, 2, 17, length


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["controls", "confirm", "length"])
    args = parser.parse_args()
    for stage, task, model, horizon, seed, length in grid(args.phase):
        cmd = [
            sys.executable,
            str(Path(__file__).with_name("bench.py")),
            "start",
            "--stage",
            stage,
            "--task",
            task,
            "--model",
            model,
            "--horizon",
            str(horizon),
            "--seed",
            str(seed),
            "--length",
            str(length),
        ]
        print(shlex.join(cmd))
