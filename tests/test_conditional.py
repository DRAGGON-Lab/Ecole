import pytest

from experiments.E000.conditional_tasks import (
    DIGITS,
    GROUPS,
    LENGTHS,
    SIZES,
    TASKS,
    grade,
    inputs,
    prompt,
)


def test_matched_conditioning():
    for group in range(GROUPS):
        rows, block = inputs(group)
        assert len(block) == 32 and block.endswith("Q")
        for digit, row in zip(DIGITS, rows, strict=True):
            assert row[31:36] == "R" + digit * 4
            assert row[:32] + row[36:] == rows[0][:32] + rows[0][36:]
        for end in LENGTHS:
            for n in SIZES:
                for task in TASKS:
                    prompts = [prompt(r, end, task, n, block) for r in rows]
                    assert all(
                        len(p) + 1 == (end if task == "echo" else end + 33 - n) for p in prompts
                    )
                    if end >= 128:
                        assert len({p[-64:] for p in prompts}) == 1
                    for digit in DIGITS:
                        target = digit * n if task == "echo" else (block + digit)[-n:]
                        assert grade(task, block, digit, target)["exact"]
                        assert not grade(task, block, str((int(digit) + 1) % 4), target)["exact"]


def test_no_credit_for_overwrites_or_malformed_answers():
    _, block = inputs(0)
    valid = (block + "2")[-32:]
    for incorrect in (valid.replace("K", "R", 1), valid[:-2] + "12", "Q" + valid[1:]):
        result = grade("program", block, "2", incorrect)
        assert result["answer"] and not result["exact"]
    assert not grade("echo", block, "2", "2" * 7 + "1")["exact"]
    with pytest.raises(ValueError):
        grade("echo", block, "2", "2" * 7)


def test_audit_and_summary():
    from experiments.E000.conditional_report import summarize, verify

    reference = {("window", 0, n): [0] * 4 for n in LENGTHS}
    records = [
        {
            "mode": "window",
            "context": n,
            "task": task,
            "size": size,
            "outputs": ["0" * size] * 4,
            "digits": [0] * 4,
            "seconds": 0.01,
        }
        for n in LENGTHS
        for task in TASKS
        for size in SIZES
    ]
    rows = list(verify(records, "full", 0, reference))
    assert len(rows) == 192
    assert not any(r["multiple"] for r in rows)
    records[0]["outputs"] = [("0" * 6 + "Q" + d) for d in DIGITS]
    assert sum(r["multiple"] for r in verify(records, "full", 0, reference)) == 4
    summary = list(summarize(rows))
    assert all(r["exact"] == (0.25 if r["task"] == "echo" else 0) for r in summary)
    assert all(r["distinct"] == 1 and r["batch_ms"] == 10 for r in summary)
    with pytest.raises(ValueError, match="incomplete"):
        list(verify(records[:-1], "full", 0, reference))
    records[-1]["digits"] = [1] * 4
    with pytest.raises(ValueError, match="retrieval"):
        list(verify(records, "full", 0, reference))
    records[-1]["outputs"][1] = "1" * 32
    with pytest.raises(ValueError, match="prefixes"):
        list(verify(records, "full", 0, reference))
    records[-3]["outputs"][1] = "1" * 8
    with pytest.raises(ValueError, match="hidden"):
        list(verify(records, "full", 0, reference))
