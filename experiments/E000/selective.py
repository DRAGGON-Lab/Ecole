"""E000.8. Closed four-digit register with conditional writes."""

import hashlib
import random
from collections import defaultdict
from itertools import product

if __package__:
    from .tasks import Budget
else:
    from tasks import Budget

ALPHABET = "0123QKR"
PREFIXES = ("", "KK", "KR", "RK", "RR")
BUDGETS = {
    "smoke": Budget(40, 40, 40, 2, "nano"),
    "pilot": Budget(1280, 320, 640, 4, "micro"),
}


def examples(split, count):
    if split not in ("train", "validation", "test") or count <= 0 or count % 40:
        raise ValueError("expected complete 40-row blocks in a known split")
    rng = random.Random(f"E000.8/v1/{split}")
    rows = []
    for block in range(count // 40):
        if block % 4 == 0:
            offsets = {p: rng.sample(range(4), 3) for p in PREFIXES}
        for prefix in PREFIXES:
            noise = "".join(rng.choices("0123", k=56))
            # Every slot covers all digits once per four blocks, with distinct candidates.
            first, second, last = (str((block + x) % 4) for x in offsets[prefix])
            for cue, command in product("0123", "KR"):
                row = cue * 4 + "Q" + cue + noise[:25]
                value = cue
                for i, (op, digit) in enumerate(
                    zip(prefix.rjust(2) + command, (first, second, last), strict=True)
                ):
                    slot = noise[25 + 10 * i : 35 + 10 * i]
                    row += slot if op == " " else op + digit * 4 + slot[5:]
                    if op == "R":
                        value = digit
                rows.append(row + noise[-1] + "Q" + value)
    if split == "train":
        rng.shuffle(rows)
    return rows


def partitions(task, budget, length):
    if task != "selective" or length != 64:
        raise ValueError("selective requires length 64")
    result, hashes, seen = {}, {}, set()
    for split in ("train", "validation", "test"):
        rows = examples(split, getattr(budget, split))
        prompts = {row[:-1] for row in rows}
        if len(prompts) != len(rows) or seen.intersection(prompts):
            raise ValueError("duplicate prompt")
        seen.update(prompts)
        result[split] = rows
        hashes[split] = hashlib.sha256("\n".join(rows).encode()).hexdigest()
    return result, hashes


def diagnostics(rows, predictions):
    """Validation/test only. Adjacent prompts flip just the final command."""
    if len(rows) != len(predictions) or len(rows) % 2:
        raise ValueError("incomplete predictions")
    programs = defaultdict(list)
    pairs = defaultdict(list)
    for i in range(0, len(rows), 2):
        keep, replace = rows[i : i + 2]
        if (
            keep[51] + replace[51] != "KR"
            or keep[:51] != replace[:51]
            or keep[52:-1] != replace[52:-1]
        ):
            raise ValueError("unpaired prompts")
        prefix = "".join(x for x in keep[:51] if x in "KR")
        correct = []
        for j, op in enumerate("KR"):
            hit = str(predictions[i + j]) == rows[i + j][-1]
            programs[prefix + op].append(hit)
            correct.append(hit)
        if keep[-1] != replace[-1]:
            pairs[prefix or "single"].append(all(correct))
    return {
        "programs": {k: sum(v) / len(v) for k, v in programs.items()},
        "pairs": {k: {"both": sum(v), "n": len(v)} for k, v in pairs.items()},
    }
