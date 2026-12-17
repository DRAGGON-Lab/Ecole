from collections import Counter

import pytest

from experiments.E000 import selective
from experiments.E000 import transfer_tasks as tasks


def commands(row):
    return [(i, c, row[i + 1]) for i, c in enumerate(row) if c in "KR"]


def test_fresh_balanced_probes():
    probes = tasks.suite()
    assert probes == tasks.suite()
    known = {
        r[:-1]
        for split, n in (("train", 1280), ("validation", 320))
        for r in selective.examples(split, n)
    }
    for case, rows in probes.items():
        assert len(rows) == 2 ** len(tasks.LAYOUTS[case]) * 16
        assert not known.intersection(r[:-1] for r in rows)
        assert Counter(r[-1] for r in rows) == Counter(dict.fromkeys("0123", len(rows) // 4))
        programs = Counter()
        for row in rows:
            ops = commands(row)
            programs["".join(c for _, c, _ in ops)] += 1
            assert row[62] == "Q" and len(row) == 64
            assert all(row[i + 1 : i + 5] == d * 4 for i, _, d in ops)
            assert row[-1] == row[row.rfind("R") + 1]
        assert len(programs) == 2 ** len(tasks.LAYOUTS[case])
        assert set(programs.values()) == {16}
        oracle = tasks.score(rows, [int(r[-1]) for r in rows])
        assert oracle["paired"] == 1 and oracle["n"] == len(rows) // 2 - 4
        assert tasks.score(rows, [int(r[0]) for r in rows])["both"] == 0
        assert tasks.score(rows, [int(commands(r)[-1][-1]) for r in rows])["both"] == 0
        with pytest.raises(ValueError, match="paired"):
            tasks.score(rows[::-1], [0] * len(rows))


def test_layout_matching():
    probes = tasks.suite()
    for i, control in enumerate(probes["control"]):
        ops = commands(control)
        for case in ("delay", "jitter"):
            alt = probes[case][i]
            assert control[:6] == alt[:6] and control[-1] == alt[-1]
            assert [x[1:] for x in commands(alt)] == [x[1:] for x in ops]
            for (p, _, _), (q, _, _) in zip(ops, commands(alt), strict=True):
                assert q - p == -20 if case == "delay" else 1 <= q - p <= 5
        repeat = commands(probes["repeat"][i])
        assert repeat[0] == ops[0] and repeat[2] == ops[2]
        assert repeat[1][2] == repeat[0][2] != repeat[2][2]


def test_report_recomputes_scores():
    from experiments.E000 import transfer_report

    records = []
    for case, rows in tasks.suite().items():
        predictions = [int(row[-1]) for row in rows]
        scores = tasks.score(rows, predictions)
        saved = {**scores, "bits": 0, "predictions": predictions}
        transfer_report.verify(rows, saved)
        counts = transfer_report.program_counts(rows, predictions)
        assert sum(v["total"] for v in counts.values()) == len(rows)
        assert all(v["correct"] == 16 for v in counts.values())
        with pytest.raises(ValueError, match="mismatch"):
            transfer_report.verify(rows, {**saved, "both": 0})
        for mode in transfer_report.MODES:
            for epoch in transfer_report.MILESTONES:
                for seed in transfer_report.SEEDS:
                    records.append(
                        {
                            "mode": mode,
                            "case": case,
                            "seed": seed,
                            "epoch": epoch,
                            **scores,
                            "bits": 0,
                        }
                    )
    html = transfer_report.dashboard(records)
    assert html.count("<tbody") == 12
    assert "60 / 60 / 60 of 60" in html
