from collections import Counter

import pytest

from experiments.E000.context_tasks import DIGITS, GROUPS, LENGTHS, SOURCES, stream
from experiments.E000.generation_tasks import assess, tasks


def test_visibility_and_query_isolation():
    for source in SOURCES:
        for group in range(GROUPS):
            rows = stream(source, group)
            assert rows == stream(source, group)
            assert {len(r) for r in rows} == {4095}
            for digit, row in zip(DIGITS, rows, strict=True):
                assert row[row.rfind("R") + 1] == digit
                assert row.count("Q") == 1 and row[4] == "Q"
            for length in LENGTHS:
                prompts = [r[: length - 2] + "Q" for r in rows]
                assert len(set(prompts)) == 4
                if length >= 128 or (length == 96 and source == "cue"):
                    assert len({p[-64:] for p in prompts}) == 1
                if length >= 96 or source == "cue":
                    assert len({p[-32:] for p in prompts}) == 1


def test_generated_program_scoring():
    prompts = tasks()
    assert len(set(prompts["program"])) == 8
    for prompt in prompts["cue"]:
        assert assess("cue", prompt, prompt * 3 + "Q" + prompt)["valid"]
    for prompt in prompts["finish"]:
        answer = prompt[0] if prompt[-2] == "K" else prompt[-1]
        good = prompt[-1] * 3 + "001122Q" + answer
        assert assess("finish", prompt, good)["valid"]
        assert not assess("finish", prompt, "Q" + good[1:])["valid"]
    assert Counter(p[-2] for p in prompts["finish"]) == {"K": 8, "R": 8}
    prompt = prompts["program"][0]
    text = "R111100000K222200000K3333000000Q1"
    assert assess("program", prompt, text)["valid"]
    assert not assess("program", prompt, text[:-1] + "0")["valid"]
    assert not assess("program", prompt, text.replace("1111", "1112"))["format"]
    assert assess("program", prompt, "0" * 20 + "R3333000000Q3")["valid"]
    with pytest.raises(ValueError):
        assess("program", prompt, "short")


def test_report_controls():
    from experiments.E000 import context_report as report

    row = {"mode": "window", "length": 128, "predictions": [1] * 4, "correct": 1, "bits": 2}
    report.verify(row)
    with pytest.raises(ValueError, match="count"):
        report.verify({**row, "correct": 2})
    with pytest.raises(ValueError, match="symmetry"):
        report.verify({**row, "predictions": [0, 1, 2, 3], "correct": 4})
    records = [
        {
            "seed": seed,
            "source": source,
            "mode": mode,
            "length": n,
            "accuracy": 0.25,
            "bits": 2.5,
            "distinct": 1,
        }
        for seed in report.SEEDS
        for source in SOURCES
        for mode in report.MODES
        for n in LENGTHS
    ]
    assert len(list(report.summarize(records))) == 48
    html = report.dashboard(records, [])
    assert html.count("<tbody") == 12 and "4096" in html


def test_grading_failures():
    prompt = tasks()["finish"][0]
    filler = "012301"
    suffix = prompt[-1] * 3 + filler + "Q" + prompt[0]
    assert assess("finish", prompt, suffix)["valid"]
    assert not assess("finish", prompt, suffix[:-1] + prompt[-1])["valid"]
    assert not assess("finish", prompt, "R" + suffix[1:])["valid"]
    with pytest.raises(ValueError):
        assess("finish", prompt, suffix[:-1] + "X")
