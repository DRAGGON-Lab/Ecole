"""End-to-end launcher, resumption, summaries and export boundary."""

import csv
import io
import json
import zipfile

import width_run as runner


def test_launcher_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "TIMINGS", tmp_path / "speed.json")
    runner.TIMINGS.write_text("{}")
    full = runner.folder(tmp_path, True, "full", 17)
    mac = runner.folder(tmp_path, True, "mac", 17)
    runner.launch(tmp_path, True, 2)
    assert runner.status(full) == ("resume", 2)
    assert runner.status(mac) == ("start", 0)
    runner.launch(tmp_path, True, None)
    assert runner.status(mac) == runner.status(full) == ("complete", 10)
    before = (tmp_path / "results.json").read_bytes()
    monkeypatch.setattr(runner.bench, "train", lambda *_: raise_unexpected())
    monkeypatch.setattr(runner.width, "trials", lambda *_: raise_unexpected())
    runner.launch(tmp_path, True, None)
    with zipfile.ZipFile(tmp_path / "analysis.zip") as z:
        assert z.testzip() is None
        assert not any(name.endswith(".pt") for name in z.namelist())
        assert "device_benchmark.json" in z.namelist()
        assert z.read("results.json") == before
        assert json.loads(z.read("comparison.json")) == {"smoke_only": True}
        records = list(csv.DictReader(io.StringIO(z.read("epochs.csv").decode())))
        assert len(records) == 4
        assert [int(r["targets"]) for r in records] == [2560, 5120] * 2
        assert [len(row["probes"]) for row in json.loads(before)] == [16, 32]


def raise_unexpected():
    raise AssertionError("reran a completed step or probe")


def test_full_stops_after_pause(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runner.width, "archive", lambda *_: None)
    monkeypatch.setattr(runner, "historical_probes", dict)

    def pause(root, smoke, arm, seed, step):
        calls.append((arm, seed))
        return False

    monkeypatch.setattr(runner, "train_pair_member", pause)
    runner.launch(tmp_path, False, None)
    assert calls == [("full", 17)]
    assert not (tmp_path / "analysis.zip").exists()
