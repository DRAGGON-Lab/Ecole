"""E000.14 frozen conditional generation on matched artificial prompts."""

import random

if __package__:
    from .context_tasks import DIGITS, GROUPS, LENGTHS, stream
    from .generation_tasks import ALPHABET
else:
    from context_tasks import DIGITS, GROUPS, LENGTHS, stream
    from generation_tasks import ALPHABET

SIZES = (8, 16, 32)
TASKS = ("program", "echo")


def template(group):
    rng = random.Random(f"E000.14/v1/{group}")
    return (
        "".join("K" + d * 4 + "".join(rng.choices(DIGITS, k=5)) for d in rng.sample(DIGITS, 3))
        + rng.choice(DIGITS)
        + "Q"
    )


def inputs(group):
    if group not in range(GROUPS):
        raise ValueError("unknown background")
    return stream("write", group), template(group)


def prompt(row, context, task, size, block):
    if context not in LENGTHS or task not in TASKS or size not in SIZES:
        raise ValueError("unknown condition")
    if task == "echo":
        return row[: context - 2] + "Q"
    return row[: context - 1] + block[: 33 - size]


def grade(task, block, digit, output):
    n = len(output)
    if (
        n not in SIZES
        or task not in TASKS
        or digit not in DIGITS
        or any(x not in ALPHABET for x in output)
    ):
        raise ValueError("invalid trial")
    if task == "echo":
        return {
            "exact": output == digit * n,
            "answer": output[0] == digit,
            "structure": len(set(output)) == 1 and output[0] in DIGITS,
        }
    text = block[: 33 - n] + output
    valid = text[31] == "Q" and text[32] in DIGITS
    for i in (0, 10, 20):
        valid &= text[i] == "K" and text[i + 1 : i + 5] == text[i + 1] * 4
    valid &= all(text[i] in DIGITS for i in range(31) if i not in (0, 10, 20))
    return {"exact": valid and text[-1] == digit, "answer": text[-1] == digit, "structure": valid}
