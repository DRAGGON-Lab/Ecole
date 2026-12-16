"""E000.12/13 artificial register prompts. No external data inputs."""

import random

LENGTHS = (64, 96, 128, 256, 512, 1024, 2048, 4096)
SOURCES = ("cue", "write")
GROUPS = 8
DIGITS = "0123"


def stream(source, group):
    """Return four streams without the final Q, ordered by the correct digit."""
    if source not in SOURCES or group not in range(GROUPS):
        raise ValueError("unknown retrieval condition")
    rng = random.Random(f"E000.12/v1/{group}")
    noise = "".join(rng.choices(DIGITS, k=max(LENGTHS)))
    fixed, second, third = rng.sample(DIGITS, 3)
    rows = []
    for target in DIGITS:
        cue, cmd, candidate = (target, "K", fixed) if source == "cue" else (fixed, "R", target)
        prefix = cue * 4 + "Q" + cue + noise[:25]
        prefix += cmd + candidate * 4 + noise[25:30] + "K" + second * 4 + noise[30:35]
        rows.append((prefix + "K" + third * 4 + noise[35:])[: max(LENGTHS) - 1])
    return rows


def generation_prompts():
    """Counterfactual final commands with a known earlier register value."""
    prompts = []
    for group in range(8):
        rng = random.Random(f"E000.13/v1/{group}")
        noise = "".join(rng.choices(DIGITS, k=35))
        cue = str(group % 4)
        candidate = str((int(cue) + 1) % 4)
        distractors = rng.sample(DIGITS.replace(candidate, ""), 2)
        base = cue * 4 + "Q" + cue + noise[:25]
        base += "K" + distractors[0] * 4 + noise[25:30] + "K" + distractors[1] * 4 + noise[30:]
        for command in "KR":
            prompts.append(base + command + candidate)
    return prompts


def grade(prompt, completion):
    """Score the generated string without requiring any particular random filler."""
    if len(prompt) != 53 or len(completion) != 11 or prompt[-2] not in "KR":
        raise ValueError("unexpected generation length or command")
    answer = prompt[0] if prompt[-2] == "K" else prompt[-1]
    copies = completion[:3] == prompt[-1] * 3
    syntax = (
        all(x in DIGITS for x in completion[:9])
        and completion[9] == "Q"
        and completion[10] in DIGITS
    )
    return {
        "copies": copies,
        "format": syntax,
        "answer": completion[-1] == answer,
        "valid": bool(copies and syntax and completion[-1] == answer),
    }
