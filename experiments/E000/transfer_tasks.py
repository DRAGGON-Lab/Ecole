"""E000.11 deterministic out-of-distribution digit-register probes."""

import hashlib
import random
from itertools import product

LAYOUTS = {
    "control": (31, 41, 51),
    "jitter": (31, 41, 51),
    "delay": (11, 21, 31),
    "repeat": (31, 41, 51),
    "two": (41, 51),
    "four": (31, 38, 45, 52),
}


def examples(case):
    """Keep each K/R pair adjacent. Last symbol is the answer, never an input."""
    starts = LAYOUTS[case]
    size = len(starts)
    rows = []
    for ops in product("KR", repeat=size - 1):
        prefix = "".join(ops)
        # All triple conditions share background, cue, and candidate order.
        rng = random.Random(f"E000.11/v1/{prefix}")
        order = rng.sample(range(4), size)
        for shift in range(4):
            digits = [str((d + shift) % 4) for d in order]
            noise = rng.choices("0123", k=56)
            positions = starts
            if case == "jitter":
                jitter = random.Random(f"E000.11/jitter/{prefix}/{shift}")
                positions = tuple(p + jitter.choice((1, 2, 3, 4, 5)) for p in starts)
            if case == "repeat":
                digits[1] = digits[0]
            for cue, last in product("0123", "KR"):
                prompt = list(cue * 4 + "Q" + cue) + noise + ["Q"]
                value = cue
                for pos, cmd, digit in zip(positions, prefix + last, digits, strict=True):
                    prompt[pos : pos + 5] = cmd + digit * 4
                    if cmd == "R":
                        value = digit
                rows.append("".join(prompt) + value)
    return rows


def suite():
    tasks = {case: examples(case) for case in LAYOUTS}
    seen = set()
    for rows in tasks.values():
        for row in rows:
            if len(row) != 64 or row[:-1] in seen:
                raise ValueError("invalid or duplicate prompt")
            seen.add(row[:-1])
    return tasks


def fingerprint(rows):
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def score(rows, predictions):
    if not rows or len(rows) != len(predictions) or len(rows) % 2:
        raise ValueError("incomplete predictions")
    hits = [r[-1] == str(p) for r, p in zip(rows, predictions, strict=True)]
    changed = both = switched = 0
    for i in range(0, len(rows), 2):
        a, b = rows[i : i + 2]
        flips = [(x, y) for x, y in zip(a[:-1], b[:-1], strict=True) if x != y]
        if flips != [("K", "R")] or a.rfind("K") < a.rfind("R"):
            raise ValueError("expected paired final commands")
        if a[-1] != b[-1]:
            changed += 1
            both += int(hits[i] and hits[i + 1])
            switched += int(predictions[i] != predictions[i + 1])
    return {
        "overall": sum(hits) / len(rows),
        "keep": sum(hits[::2]) * 2 / len(rows),
        "replace": sum(hits[1::2]) * 2 / len(rows),
        "both": both,
        "n": changed,
        "paired": both / changed,
        "switch": switched / changed,
    }
