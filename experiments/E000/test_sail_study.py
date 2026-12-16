"""CPU acceptance checks for the closed 4SAIL comparison."""

import json

import pytest
import sail_study as study
import torch
from sail4.corpus import build


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return build(tmp_path_factory.mktemp("sail"), "small", "linear")[0]


@pytest.fixture(autouse=True)
def source(monkeypatch, release):
    study.bench.ready("cpu")
    monkeypatch.setattr(study, "SOURCE", release)


@pytest.mark.parametrize("width,mac,control", [(2, 251200, 251712), (4, 334144, 334656)])
def test_matched_full_documents(width, mac, control):
    rows, validation = study.documents("S03", False)
    counts, _ = study.matched(rows, width, 17)
    assert counts == {"mac": mac, "transformer64": control, "transformer256": control}
    assert sum(map(len, rows)) == 262144
    assert sum(map(len, validation)) == 32768
    assert len({study.schedule(study.batches(validation, n)) for n in (32, 64, 256)}) == 1


def test_reject_unmatched(monkeypatch):
    rows, _ = study.documents("S02", True)
    original = study.make

    def wrong(arm, width, seed):
        return original(arm, 2 if arm == "mac" else width, seed)

    monkeypatch.setattr(study, "make", wrong)
    with pytest.raises(ValueError, match="unmatched"):
        study.matched(rows, 4, 17)


def test_recurrent_resume_and_pairing(tmp_path, monkeypatch):
    study.preflight()

    def run(root, stop=lambda: False):
        return study.group(tmp_path / root, "S03", 4, 17, True, stop)

    def snapshot(root):
        path = tmp_path / root / "S03-4x-17/mac"
        return torch.load(path / study.intact(path)["file"], map_location="cpu", weights_only=True)

    direct = run("direct")
    assert set(direct["mac_advantage_bits"]) == {"transformer64", "transformer256"}
    for arm in direct["results"].values():
        assert arm["targets"] == 808
        assert arm["validation"]["token_count"] == 273
    assert direct["results"]["mac"]["reset"]["token_count"] == 273
    original = study.bench.step
    paused = False

    def pause(trainer, batch):
        nonlocal paused
        result = original(trainer, batch)
        paused = trainer.model.config.is_stateful
        return result

    with monkeypatch.context() as m:
        m.setattr(study.bench, "step", pause)
        assert run("resume", lambda: paused) is None
    partial = snapshot("resume")
    assert partial["experiment_state"]["global_batch_index"] == 1
    assert len(partial["stream_state"]["streams"]) == 2
    resumed = run("resume")
    assert direct["mac_advantage_bits"] == resumed["mac_advantage_bits"]
    expected = snapshot("direct")

    def check():
        actual = snapshot("resume")
        for key in (
            "training_state",
            "optimizer_state",
            "model_state",
            "torch_rng_state",
            "stream_state",
        ):
            torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
        assert actual["experiment_state"]["epochs"] == expected["experiment_state"]["epochs"]

    check()
    path = tmp_path / "resume/S03-4x-17/mac"
    (path / study.intact(path)["file"]).write_bytes(b"broken")
    run("resume")
    check()
    manifest = path / "run.json"
    spec = json.loads(manifest.read_text())
    spec["spec"]["width"] = 2
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="incompatible"):
        run("resume")


def test_epoch_boundaries_and_reuse(tmp_path):
    train, val = study.documents("S01", True)
    spec = {
        "width": 2,
        "seed": 17,
        "epochs": 2,
        "counts": study.matched(train, 2, 17)[0],
        "targets": 808,
        "validation_targets": 273,
        "oracle_bits": 2,
    }

    def run():
        return study.run_arm(tmp_path, "mac", spec, train, val, lambda: False, 0)

    result = run()
    assert result["targets"] == 1616
    assert result == run()
    assert {e["epoch"] for e in study.history_for(tmp_path) if e["boundary"]} == {0, 1, 2}
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert [s["n"] for s in metrics["steps"]] == [512, 296, 512, 296]
    assert [s["validation"]["token_count"] for s in metrics["epochs"]] == [273, 273]


def test_no_unpaired_arm(monkeypatch):
    monkeypatch.delitem(study.SEGMENTS, "transformer256")
    with pytest.raises(ValueError, match="required"):
        study.matched(["ABCD"], 2, 17)
