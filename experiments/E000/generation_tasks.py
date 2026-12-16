"""E000.13 prompts and deterministic grading of freely generated symbols."""

if __package__:
    from .context_tasks import DIGITS, generation_prompts, grade
else:
    from context_tasks import DIGITS, generation_prompts, grade

ALPHABET = DIGITS + "QKR"
TEMPERATURES = (0.0, 1.0)


def tasks():
    pairs = generation_prompts()
    return {"cue": list(DIGITS), "finish": pairs, "program": [p[:31] for p in pairs[::2]]}


def assess(task, prompt, text):
    if any(c not in ALPHABET for c in text):
        raise ValueError("invalid generated symbol")
    if task == "cue":
        if len(prompt) != 1 or len(text) != 5:
            raise ValueError("wrong cue size")
        return {"valid": text == prompt * 3 + "Q" + prompt}
    if task == "finish":
        return grade(prompt, text)
    if task != "program" or len(prompt) != 31 or len(text) != 33:
        raise ValueError("wrong program size")
    # Training permits one command in the last slot or three commands.
    starts = (20,) if all(x in DIGITS for x in text[:20]) else (0, 10, 20)
    value = prompt[0]
    syntax = text[31] == "Q" and text[32] in DIGITS
    candidates = []
    for pos in starts:
        op, digit = text[pos : pos + 2]
        candidates.append(digit)
        syntax &= op in "KR" and digit in DIGITS and text[pos + 1 : pos + 5] == digit * 4
        if op == "R":
            value = digit
    syntax &= all(text[i] in DIGITS for i in range(31) if i not in starts)
    return {
        "format": syntax,
        "distinct": syntax and len(set(candidates)) == len(starts),
        "valid": syntax and text[-1] == value,
    }
