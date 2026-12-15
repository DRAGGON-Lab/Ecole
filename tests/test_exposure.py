import hashlib
import json

import pytest

from experiments.E000 import exposure, exposure_report


def test_parent_checks(tmp_path):
    spec = {
        "code": [exposure.PILOT_DRIVER, "tasks", "selective"],
        "answer_weight": 32,
        "length": 64,
        "budget": {"train": 8},
        "optimizer": {"global_batch_size": 8},
    }
    manifest = {**spec, "ecole": "revision", "identity": exposure.fingerprint(spec)}
    (tmp_path / "run.json").write_text(json.dumps(manifest))
    events = []
    for i in range(1, 5):
        events.extend(
            [{"kind": "train", "step": i}, {"kind": "validation", "epoch": i, "targets": i * 512}]
        )
    data = "".join(json.dumps(e) + "\n" for e in events).encode()
    log = tmp_path / "metrics.jsonl"
    log.write_bytes(data + b"uncommitted")
    path = tmp_path / "step-4-4.pt"
    path.write_bytes(b"fixture")
    entry = {
        "file": path.name,
        "step": 4,
        "epoch": 4,
        "offset": len(data),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (tmp_path / "checkpoints.json").write_text(json.dumps([entry]))
    expected = {**spec, "code": ["new-driver", "tasks", "selective"]}
    lineage, _, prefix = exposure.parent_data(tmp_path, expected)
    assert prefix == data
    exposure.verify_prefix(log, lineage)
    with pytest.raises(ValueError, match="incompatible"):
        exposure.parent_data(tmp_path, {**expected, "answer_weight": 8})
    log.write_bytes(data.replace(b"train", b"xxxxx"))
    with pytest.raises(ValueError, match="prefix"):
        exposure.verify_prefix(log, lineage)
    with pytest.raises(ValueError, match="metrics"):
        exposure.parent_data(tmp_path, expected)
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="damaged"):
        exposure.parent_data(tmp_path, expected)


def test_exposure_dashboard(monkeypatch, tmp_path):
    def audit(folder, source):
        _, _, _, model, _, _, seed, _ = folder.name.split("-")
        scores = {
            "final": 1,
            "final_bits": 0,
            "programs": dict.fromkeys(exposure_report.PROGRAMS, 1),
            "pairs": {"all": {"n": 144, "both": 144}},
        }
        return {"seed": int(seed), "model": model, "optimizer": {"seed": int(seed)}}, [
            {"epoch": i, "targets": i * 81920, "seconds": i, "normal": scores, "reset": scores}
            for i in range(1, 17)
        ]

    monkeypatch.setattr(exposure_report, "audit", audit)
    rows = exposure_report.collect(tmp_path)
    assert len(rows) == 144
    html = exposure_report.dashboard(rows)
    assert "1,310,720" in html and "144 / 144 / 144" in html
