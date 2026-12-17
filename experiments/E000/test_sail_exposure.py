"""Synthetic CPU checks for E000.16e inheritance, recovery and paired reporting."""

import json

import pytest
import sail_exposure as extension
import sail_study as base
import torch
from sail4.corpus import build
from sail_report import paired_rows


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    return build(tmp_path_factory.mktemp("sail"), "small", "linear")[0]


@pytest.fixture(autouse=True)
def source(monkeypatch, release):
    base.bench.ready("cpu")
    monkeypatch.setattr(base, "SOURCE", release)


def snapshot(folder):
    return torch.load(folder / base.intact(folder)["file"], weights_only=True, map_location="cpu")


def assert_equivalent(first, second):
    for key in (
        "training_state",
        "model_state",
        "optimizer_state",
        "torch_rng_state",
        "stream_state",
    ):
        torch.testing.assert_close(first[key], second[key], atol=0, rtol=0)
    for key in ("epoch", "global_batch_index", "python_rng"):
        assert first["experiment_state"][key] == second["experiment_state"][key]


def test_extension_and_recovery(tmp_path, monkeypatch):
    parents = tmp_path / "parents"
    root = tmp_path / "extension"
    for _, width, seed in extension.matrix(True):
        base.group(parents, "S03", width, seed, True, lambda: False)
    original = {p: base.bench.digest(p) for p in parents.rglob("*") if p.is_file()}

    def run(prepare=False, stop=lambda: False):
        return extension.execute(root, parents, True, prepare, stop)

    assert run(prepare=True)
    key = "S03-2x-17"
    for arm in base.SEGMENTS:
        before = snapshot(parents / key / arm)
        after = snapshot(root / key / arm)
        assert_equivalent(before, after)
        assert before["experiment_state"]["epochs"] == after["experiment_state"]["epochs"]
        assert (
            before["experiment_state"]["dataset_fingerprint"]
            != after["experiment_state"]["dataset_fingerprint"]
        )
    mac = root / key / "mac"
    paused = False
    step = base.bench.step

    def interrupt(trainer, batch):
        nonlocal paused
        row = step(trainer, batch)
        paused = trainer.model.config.is_stateful
        return row

    with monkeypatch.context() as patch:
        patch.setattr(base.bench, "step", interrupt)
        assert not run(stop=lambda: paused)
    partial = snapshot(mac)
    assert partial["experiment_state"]["global_batch_index"] == 1
    assert partial["training_state"]["step"] == 3
    assert len(partial["stream_state"]["streams"]) == 2
    assert run()
    rows = list(paired_rows(root / "analysis.zip"))
    assert len(rows) == 6
    assert all(r["training_targets"] == 808 * r["epoch"] for r in rows)
    assert all(bool(r["reset"]) == (r["epoch"] in (1, 3)) for r in rows)

    train, val = base.documents("S03", True)
    spec = json.loads((root / key / "comparison.json").read_text())["protocol"]
    for arm in base.SEGMENTS:
        direct = tmp_path / "direct" / arm
        expected = base.run_arm(direct, arm, spec, train, val, lambda: False, 300)
        resumed = snapshot(root / key / arm)
        assert_equivalent(snapshot(direct), resumed)
        assert resumed["experiment_state"]["epochs"][-1]["validation"] == expected["validation"]

    final = snapshot(mac)
    (mac / base.intact(mac)["file"]).write_bytes(b"damaged")
    assert run()
    assert_equivalent(final, snapshot(mac))
    assert original == {p: base.bench.digest(p) for p in parents.rglob("*") if p.is_file()}


def test_reject_incompatible_or_damaged_parent(tmp_path):
    key, width, seed = next(extension.matrix(True))
    group = base.group(tmp_path, "S03", width, seed, True, lambda: False)
    train, val = base.documents("S03", True)
    source = tmp_path / key

    def plan():
        return extension.protocol(source, train, val, width, seed, True)

    spec = plan()
    mac = source / "mac"
    (mac / base.intact(mac)["file"]).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="invalid final parent"):
        extension.initialize(mac, tmp_path / "child", "mac", spec, train)
    assert not (tmp_path / "child").exists()
    group["protocol"]["release"] = "wrong"
    base.bench.atomic(source / "comparison.json", group)
    with pytest.raises(ValueError, match="incompatible parent comparison"):
        plan()


def test_full_matrix():
    assert set(extension.matrix(False)) == {
        (f"S03-{width}x-{seed}", width, seed) for width in (2, 4) for seed in (17, 42, 73)
    }
