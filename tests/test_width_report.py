import pytest

from experiments.E000.width_report import contrasts


def test_paired_gaps():
    rows = [
        {
            "study": study,
            "model": model,
            "seed": seed,
            "targets": 1310720,
            "both_correct": 0,
            "validation_accuracy": 0.5 if model == "full" else (0.25 if study == "E000.10" else 1),
        }
        for study in ("E000.10", "E000.15")
        for model in ("mac", "full")
        for seed in (73, 17, 42)
    ]
    assert contrasts(rows)["accuracy_gaps"]["validation"]["mean_change"] == 0.75
    for bad in (rows[:-1], rows + rows[:1], [*rows[1:], {**rows[0], "targets": 5120}]):
        with pytest.raises(ValueError):
            contrasts(bad)
    rows[0]["probes"] = [{"mode": "mac", "task": "write", "context": 128, "accuracy": 0.5}]
    with pytest.raises(ValueError, match="inconsistent"):
        contrasts(rows)
