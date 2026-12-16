"""Synthetic E000.15 protocol, archive compatibility and deterministic continuation."""

import json

import bench
import pytest
import torch
from compatibility import CONTINUATION, compatible
from exposure import fingerprint
from exposure_report import audit
from width import archive, evaluate_groups


@pytest.mark.parametrize(
    "option",
    [
        ["--stage", "study"],
        ["--model", "short"],
        ["--task", "recall"],
        ["--device", "mps"],
        ["--answer-weight", "8"],
        ["--exposure"],
        ["--horizon", "1"],
        ["--scale", "nano"],
    ],
)
def test_protocol(option):
    with pytest.raises(SystemExit):
        bench.parse(["start", "--width", "--model", "mac", *option])


def test_historical_resume():
    spec = {
        "code": [
            bench.digest(bench.HERE / "bench.py"),
            "tasks",
            "selective",
            bench.digest(bench.HERE / "exposure.py"),
        ],
        "study": "E000.10",
        "seed": 17,
    }
    old = {
        **spec,
        "code": [
            CONTINUATION,
            "tasks",
            "selective",
            "581781c0cd7d996e69bfc7c1c1f7ca0e7715ecf3e906bf7d5685ecd8a3e74f65",
        ],
    }
    recorded = fingerprint(old)
    assert compatible(spec, recorded)
    assert not compatible({**spec, "study": "E000.15"}, recorded)
    assert not compatible({**spec, "seed": 42}, recorded)


@pytest.mark.parametrize("arm", ["full", "mac"])
def test_width_resume(tmp_path, arm):
    def run(key, action="start", pause=0):
        args = bench.parse(
            [
                action,
                "--width",
                "--model",
                arm,
                "--root",
                str(tmp_path / key),
                "--pause-at",
                str(pause),
            ]
        )
        bench.train(args)
        return next(args.root.iterdir())

    direct = run("direct")
    cut = run("cut", pause=2)
    with pytest.raises(FileExistsError):
        run("cut")
    with pytest.raises(ValueError, match="incomplete"):
        audit(cut, width=True, smoke=True)
    run("cut", "resume")

    def read(folder):
        return torch.load(folder / "step-10-2.pt", map_location="cpu", weights_only=True)

    a, b = read(direct), read(cut)
    for key in (
        "model_state",
        "optimizer_state",
        "training_state",
        "torch_rng_state",
        "stream_state",
    ):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    spec, events = audit(cut, width=True, smoke=True)
    assert spec["params"] == (334336 if arm == "mac" else 334848)
    assert events[-1]["targets"] == 5120

    def metrics(folder):
        return [
            {k: v for k, v in json.loads(line).items() if k != "seconds"}
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]

    assert metrics(direct) == metrics(cut)
    model, meta, _ = archive(tmp_path / "cut", arm, 17, True, True)
    if arm == "full":
        out = tmp_path / "probes"
        results = evaluate_groups(model, meta, out, True)
        assert len(results) == 16
        assert evaluate_groups(model, meta, out, True) == results
        with pytest.raises(ValueError, match="incompatible probe"):
            evaluate_groups(model, {**meta, "checkpoint": "other"}, out, True)
    path = cut / "run.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "study": "E000.10"}))
    with pytest.raises(ValueError, match="incompatible"):
        run("cut", "resume")
