from collections import Counter, defaultdict

import pytest

from experiments.E000 import selective as task


def test_register():
    rows, hashes = task.partitions("selective", task.BUDGETS["pilot"], 64)
    assert hashes == task.partitions("selective", task.BUDGETS["pilot"], 64)[1]
    for split, records in rows.items():
        answers = defaultdict(Counter)
        for row in records:
            assert len(row) == 64 and row[62] == "Q"
            ops = "".join(c for c in row if c in "KR")
            last_write = row.rfind("R")
            assert row[-1] == row[last_write + 1]
            answers[ops][row[-1]] += 1
        assert len(answers) == 10
        assert all(
            counts == Counter(dict.fromkeys("0123", len(records) // 40))
            for counts in answers.values()
        )
        if split != "train":
            for i in range(0, len(records), 8):
                for j in (0, 1):
                    quartet = records[i + j : i + 8 : 2]
                    assert len({r[31:-1] for r in quartet}) == 1
                    assert {r[0] for r in quartet} == set("0123")


def test_shortcuts_and_oracle():
    rows = task.examples("validation", 320)
    for index, expected in [(0, 0.4), (52, 0.55), (-1, 1)]:
        result = task.diagnostics(rows, [int(r[index]) for r in rows])
        assert sum(result["programs"].values()) / 10 == expected
        assert sum(x["n"] for x in result["pairs"].values()) == 144
        assert sum(x["both"] for x in result["pairs"].values()) == (144 if index == -1 else 0)
    with pytest.raises(ValueError, match="unpaired"):
        task.diagnostics(rows[::-1], [1] * len(rows))
    with pytest.raises(ValueError, match="40-row"):
        task.examples("train", 41)
    with pytest.raises(ValueError, match="64"):
        task.partitions("selective", task.BUDGETS["smoke"], 128)


def test_validation_dashboard(tmp_path, monkeypatch):
    from experiments.E000 import selective_report as report

    rows = task.examples("validation", 40)
    scores = task.diagnostics(rows, [r[-1] for r in rows])
    scores.update(final=1, final_bits=0)
    events = [{"epoch": 1, "normal": scores, "reset": scores}]
    spec = dict.fromkeys(("stage", "scale", "length", "horizon", "hashes", "code", "torch", "atcg"))
    spec.update(task="selective", seed=17, budget={"epochs": 1}, optimizer={"device": "cpu"})

    def read(folder):
        return {**spec, "model": folder.name.split("-")[-1]}, events, 0, {"epoch": 1}

    monkeypatch.setattr(report, "read_run", read)
    for name in ("short", "full", "mac"):
        folder = tmp_path / f"pilot-selective-{name}"
        folder.mkdir()
        (folder / "run.json").touch()
        if name != "mac":
            with pytest.raises(ValueError, match="require short"):
                report.collect(tmp_path)
    html = report.render(*report.collect(tmp_path))
    assert 'data-seed="17"' in html and "100.0%" in html
    events.clear()
    with pytest.raises(ValueError, match="incomplete"):
        report.collect(tmp_path)


def test_supervision_report(monkeypatch, tmp_path):
    import hashlib
    import json

    from experiments.E000 import supervision

    rows = task.examples("validation", 320)
    scores = task.diagnostics(rows, [r[-1] for r in rows])
    scores.update(final=1, final_bits=0)
    change = False

    def read(folder):
        weight = int(folder.parent.name[1:])
        _, _, _, model, _, _, seed, _ = folder.name.split("-")
        spec = {
            "model": model,
            "task": "selective",
            "seed": int(seed),
            "answer_weight": weight,
            "optimizer": {},
            "hashes": {"train": "changed" if change and weight == 8 else "same"},
        }
        identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        events = [
            {"epoch": i, "targets": i * 81920, "normal": scores, "reset": scores}
            for i in range(1, 5)
        ]
        return dict(spec, identity=identity, ecole="local"), events, 0, {"epoch": 4, "step": 640}

    monkeypatch.setattr(supervision, "read_run", read)
    records = supervision.collect(tmp_path)
    assert len(records) == 144
    assert all(r["both"] == 1 for r in records)
    assert 'data-key="4-Mean"' in supervision.dashboard(records)
    change = True
    with pytest.raises(ValueError, match="settings changed"):
        supervision.collect(tmp_path)
