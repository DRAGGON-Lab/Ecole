"""Closed, deterministic artificial tasks. No external data inputs."""

import hashlib
import random
from dataclasses import dataclass

TASKS = ("random", "local", "recall")
MODELS = ("short", "full", "mac")
# width, feed-forward sizes for attention and MAC
SIZES = {"nano": (32, 300, 84), "micro": (64, 568, 160), "small": (128, 1128, 336)}


@dataclass(frozen=True)
class Budget:
    train: int
    validation: int
    test: int
    epochs: int
    scale: str


BUDGETS = {
    "smoke": Budget(64, 16, 16, 2, "nano"),
    "pilot": Budget(1024, 256, 512, 4, "micro"),
    "study": Budget(4096, 1024, 2048, 8, "micro"),
    "large": Budget(16384, 1024, 2048, 8, "micro"),
    "extended": Budget(65536, 1024, 2048, 16, "micro"),
}


def examples(task, split, count, length=64):
    if task not in TASKS or split not in ("train", "validation", "test"):
        raise ValueError("unknown task or partition")
    if count < 4 or count % 4 or length < 64 or length % 32:
        raise ValueError("need complete quartets and 32-symbol segments")
    rng = random.Random(f"E000-v1/{split}/{task}/{length}")
    rows = []
    for _ in range(count // 4):
        if task == "random":
            rows.extend("".join(rng.choices("0123", k=length)) for _ in range(4))
            continue
        noise = "".join(rng.choices("0123", k=length - 8))
        for cue in "0123":
            answer = cue if task == "recall" else noise[-1]
            rows.append(cue * 4 + "Q" + cue + noise + "Q" + answer)
    if split == "train":
        rng.shuffle(rows)
    return rows


def partitions(task, budget, length):
    seen = set()
    result = {}
    hashes = {}
    for split in ("train", "validation", "test"):
        rows = examples(task, split, getattr(budget, split), length)
        if seen.intersection(rows) or len(set(rows)) != len(rows):
            raise ValueError("duplicate artificial sequence")
        seen.update(rows)
        result[split] = rows
        hashes[split] = hashlib.sha256("\n".join(rows).encode()).hexdigest()
    return result, hashes
