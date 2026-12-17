import json

import bench
import pytest
import torch
from tasks import Budget


def checkpoint(root):
    folder = next(root.iterdir())
    head = json.loads((folder / "checkpoints.json").read_text())[0]
    return torch.load(folder / head["file"], map_location="cpu", weights_only=True)


@pytest.mark.parametrize("name", ["mac", "short"])
def test_restart(name, tmp_path, monkeypatch):
    monkeypatch.setitem(bench.BUDGETS, "smoke", Budget(8, 8, 8, 2, "nano"))

    def run(key, action="start", pause=0):
        root = tmp_path / key
        args = bench.parse(
            [
                action,
                "--model",
                name,
                "--root",
                str(root),
                "--horizon",
                "1",
                "--pause-at",
                str(pause),
            ]
        )
        bench.train(args)
        return checkpoint(root)

    ref = run("ref")
    cut = run("cut", pause=1)
    assert len(cut["stream_state"]["streams"]) == 8
    if name == "mac":
        block = next(iter(cut["stream_state"]["streams"].values()))["blocks"][0]
        assert block["surprise"] and block["fast_weights"]
    with pytest.raises(FileExistsError):
        run("cut")
    folder = next((tmp_path / "cut").iterdir())
    with pytest.raises(ValueError, match="final epoch"):
        run("cut", "test")
    run("cut", "resume", 3)
    head = json.loads((folder / "checkpoints.json").read_text())[0]
    (folder / head["file"]).write_bytes(b"broken")
    run("cut", "resume", 3)
    end = run("cut", "resume")
    for k in [
        "training_state",
        "model_state",
        "optimizer_state",
        "stream_state",
        "torch_rng_state",
    ]:
        torch.testing.assert_close(ref[k], end[k], atol=0, rtol=0)

    def metrics(key):
        p = next((tmp_path / key).iterdir()) / "metrics.jsonl"
        return [
            {k: v for k, v in json.loads(l).items() if k != "seconds"}
            for l in p.read_text().splitlines()
        ]

    assert metrics("cut") == metrics("ref")
    assert end["training_state"] == {"step": 4, "tokens_seen": 1024}
    run("cut", "test")
    with pytest.raises(FileExistsError):
        run("cut", "test")


def test_identity_and_report(tmp_path, monkeypatch):
    from report import report

    monkeypatch.setitem(bench.BUDGETS, "smoke", Budget(8, 8, 8, 1, "nano"))
    args = bench.parse(["start", "--root", str(tmp_path)])
    bench.train(args)
    report(tmp_path)
    assert "25.0%" in (tmp_path / "report.html").read_text()
    folder = next(tmp_path.glob("smoke-*"))
    manifest = folder / "run.json"
    obj = json.loads(manifest.read_text())
    obj["identity"] = "bad"
    manifest.write_text(json.dumps(obj))
    args.action = "resume"
    with pytest.raises(ValueError, match="incompatible"):
        bench.train(args)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_memory_resume(tmp_path, monkeypatch):
    monkeypatch.setitem(bench.BUDGETS, "smoke", Budget(8, 8, 8, 1, "nano"))

    def run(key, action, pause):
        root = tmp_path / key
        args = bench.parse(
            [
                action,
                "--device",
                "mps",
                "--model",
                "mac",
                "--horizon",
                "1",
                "--root",
                str(root),
                "--pause-at",
                str(pause),
            ]
        )
        bench.train(args)
        return checkpoint(root)

    ref = run("base", "start", 0)
    run("pause", "start", 1)
    end = run("pause", "resume", 0)
    max_error = max(
        (v - end["model_state"][k]).abs().max().item() for k, v in ref["model_state"].items()
    )
    print("MPS maximum absolute weight difference", max_error)
    for key in ("model_state", "optimizer_state"):
        torch.testing.assert_close(ref[key], end[key], atol=1e-5, rtol=1e-4)
    assert ref["training_state"] == end["training_state"]


def test_memory_probe(tmp_path, monkeypatch):
    import memory_probe
    from tasks import examples

    monkeypatch.setitem(bench.BUDGETS, "smoke", Budget(8, 8, 8, 1, "nano"))
    bench.train(bench.parse(["start", "--model", "mac", "--root", str(tmp_path)]))
    folder = next(tmp_path.iterdir())
    memory_probe.run(folder)
    data = json.loads((folder / "memory_probe.json").read_text())
    assert len(data["quartets"]) == 2
    assert data["summary"]["reset"]["original"] == 0.25
    for group in data["quartets"]:
        assert group["whole"]["donor"] == group["carry"]["original"]
    bad = examples("recall", "validation", 4)
    bad[0] = bad[0][:32] + "Q" + bad[0][33:]
    with pytest.raises(ValueError, match="identical"):
        memory_probe.quartet(None, bad)
    assert not (folder / "test.json").exists()


def test_retention_matches_independent_forward(monkeypatch):
    import random

    import retention
    from tasks import examples

    bench.ready("cpu")
    model = bench.make("mac", "nano", 64, "cpu", 17).model.eval()
    rows = examples("recall", "validation", 4)
    monkeypatch.setattr(retention, "LENGTHS", (64, 128))
    result = retention.probe(model, rows, 0)
    assert result["reset"]["accuracy"] == 0.25
    rng = random.Random("E000-retention-v1/0")
    extra = "".join(rng.choices("0123", k=64))
    midpoint = retention.probe(model, rows, 0, midpoint=True)
    assert midpoint["extra_sha256"] == result["extra_sha256"]
    result["lengths"].update(midpoint["lengths"])
    for length in (64, 96, 128):
        # BOS occupies the first input position. Insert after 31 original symbols.
        records = [r[:31] + extra[: length - 64] + r[31:] for r in rows]
        ids = torch.tensor([bench.TOK.encode(r, add_bos=True) for r in records])
        states = None
        for j in range(0, length, 32):
            out = model.forward_segment(ids[:, j : j + 32], states)
            states = tuple(s.detach() for s in out.states)
        assert result["lengths"][length] == retention.score(out.logits[:, -1].detach())


def test_forgetting_interventions(tmp_path, monkeypatch):
    import forgetting
    import retention

    monkeypatch.setitem(bench.BUDGETS, "smoke", Budget(8, 8, 8, 1, "nano"))
    bench.train(bench.parse(["start", "--model", "mac", "--root", str(tmp_path)]))
    folder = next(tmp_path.iterdir())
    retention.run(folder, midpoint=True)
    forgetting.run(folder)
    data = json.loads((folder / "forgetting.json").read_text())
    assert data["summary"]["reset"]["accuracy"] == 0.25
    assert data["summary"]["adaptive"]["gain"] == 0
    prior = json.loads((folder / "midpoint.json").read_text())["quartets"][0]
    with pytest.raises(ValueError, match="different distractors"):
        forgetting.check_reference(data["quartets"][0], {**prior, "extra_sha256": "bad"})
    assert not (folder / "test.json").exists()


def test_swap_fast_preserves_other_components():
    from forgetting import swap_fast
    from memory_probe import FIELDS

    model = bench.make("mac", "nano", 64, "cpu", 17).model.eval()
    a, b = model.initial_state(), model.initial_state()
    (swapped,) = swap_fast((a,), (b,))
    for old, donor, new in zip(a.blocks, b.blocks, swapped.blocks, strict=True):
        assert new.fast_weights is donor.fast_weights
        assert new.surprise is old.surprise
        for name in FIELDS["history"]:
            assert getattr(new, name) is getattr(old, name)


def test_write_trace_matches_reference():
    import dynamics
    import forgetting
    from tasks import examples

    bench.ready("cpu")
    trainer = bench.make("mac", "nano", 64, "cpu", 17)
    model = trainer.model.eval()
    rows = examples("recall", "validation", 4)
    prior = forgetting.intervene(model, rows, 0)
    trace = dynamics.measure(model, rows, 0, prior, (0, 1, 32))
    assert trace["curve"][32] == prior["scores"]["post_fast_only"]
    assert trace["cases"]["adaptive"] == prior["scores"]["adaptive"]
    assert trace["curve"][0]["accuracy"] == bench.evaluate(trainer, rows * 2)["final"]
    for block, steps in zip(model.blocks, trace["layers"], strict=True):
        assert "_write" not in vars(block.mac.memory)
        assert len(steps) == 32
        for step in steps:
            assert all(0 <= step[k] <= 1 for k in ("alpha", "eta", "theta"))
            assert -1 <= step["cosine"] <= 1
            assert step["norm"] > 0 and step["update"] > 0


def test_single_gate_interventions():
    import gates
    from retention import advance

    bench.ready("cpu")
    model = bench.make("mac", "nano", 64, "cpu", 17).model.eval()
    tokens = torch.arange(32).remainder(4)[None, :]
    before, _ = advance(model, tokens, None)
    baseline, _ = advance(model, tokens, before)
    # With theta=0 the old momentum is multiplied by the eta gates at every write.
    layer = model.blocks[0].mac.memory
    observed = []
    with layer.gates.register_forward_hook(lambda m, args, out: observed.append(out)):
        no_grad = gates.middle_state(model, tokens, before, "no_new_gradient")
    initial = before[0].blocks[0]
    current = no_grad[0].blocks[0]
    assert len(observed) == 1
    for name, start in initial.surprise.items():
        expected = start * observed[0].eta[name].prod(0)
        torch.testing.assert_close(expected, current.surprise[name], rtol=1e-5, atol=1e-9)
    assert any(not torch.equal(w, current.fast_weights[k]) for k, w in initial.fast_weights.items())
    held = gates.middle_state(model, tokens, before, "freeze")[0].blocks[0]
    torch.testing.assert_close(initial.fast_weights, held.fast_weights, atol=0, rtol=0)
    torch.testing.assert_close(initial.surprise, held.surprise, atol=0, rtol=0)
    for name in ("alpha", "eta", "theta"):
        modified = gates.disable(observed[0], name)
        for other in ("alpha", "eta", "theta"):
            if name == other:
                assert all(torch.count_nonzero(v) == 0 for v in getattr(modified, other).values())
            else:
                assert getattr(modified, other) is getattr(observed[0], other)
    # Hooks have been removed and did not mutate the incoming state.
    again, _ = advance(model, tokens, before)
    for a, b in zip(baseline[0].blocks, again[0].blocks, strict=True):
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)


def test_gate_run(tmp_path, monkeypatch):
    import gate_report
    import gates

    monkeypatch.setitem(bench.BUDGETS, "smoke", Budget(8, 8, 8, 1, "nano"))
    bench.train(bench.parse(["start", "--model", "mac", "--root", str(tmp_path)]))
    folder = next(tmp_path.iterdir())
    gates.run(folder)
    result = json.loads((folder / "gates.json").read_text())
    assert len(result["quartets"]) == 2
    assert len(result["summary"]) == 8
    assert result["summary"]["adaptive"]["gain_se"] == 0
    gate_report.report([folder], tmp_path / "gates.html")
    assert "Seed 17" in (tmp_path / "gates.html").read_text()
    with pytest.raises(ValueError, match="Duplicate training seed"):
        gate_report.compare([folder, folder])
    assert not (folder / "test.json").exists()


def test_step_length_matching_and_cleanup():
    import momentum
    from retention import advance

    bench.ready("cpu")
    model = bench.make("mac", "nano", 64, "cpu", 17).model.eval()
    x = torch.arange(32).remainder(4)[None, :]
    initial, _ = advance(model, x, None)
    plain, _ = advance(model, x, initial)
    measured, sizes = momentum.intervene(model, x, initial, 1.0)
    for a, b in zip(plain[0].blocks, measured[0].blocks, strict=True):
        torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
    _, matched = momentum.intervene(model, x, initial, 0.0, sizes)
    for actual, target in zip(matched, sizes, strict=True):
        assert len(actual) == 32
        assert actual == pytest.approx(target, rel=1e-4, abs=1e-7)
    with pytest.raises(IndexError):
        momentum.intervene(model, x, initial, 0.0, [[], []])
    assert all("_write" not in vars(b.mac.memory) for b in model.blocks)


def test_competing_cues():
    import momentum

    for i in range(3):
        noise, sha, _ = momentum.challenge("noise", i)
        competing, second_sha, new = momentum.challenge("competing", i)
        assert sha == second_sha
        assert torch.equal(noise[:, 6:], competing[:, 6:])
        assert sorted(new.tolist()) == list(range(4))
        assert new.ne(torch.arange(4)).all()
        for row, digit in zip(competing, new.tolist(), strict=True):
            assert row[:6].tolist() == bench.TOK.encode(str(digit) * 4 + "Q" + str(digit))


def test_selective_resume(tmp_path):
    def run(root, action, pause=0):
        bench.train(
            bench.parse(
                [
                    action,
                    "--task",
                    "selective",
                    "--root",
                    str(tmp_path / root),
                    "--pause-at",
                    str(pause),
                ]
            )
        )
        return next((tmp_path / root).iterdir())

    direct = run("direct", "start")
    run("cut", "start", 2)
    resumed = run("cut", "resume")

    def scores(folder):
        events = (json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines())
        return [e["normal"] for e in events if e["kind"] == "validation"]

    assert scores(direct) == scores(resumed)
    assert scores(direct)[-1]["programs"]["KKK"] == 0.25
    assert not (resumed / "test.json").exists()


def test_legacy_driver():
    import hashlib

    import compatibility

    spec = {"task": "recall", "code": [compatibility.BEFORE, "tasks"], "seed": 17}
    recorded = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    spec["code"][0] = bench.digest(bench.HERE / "bench.py")
    assert compatibility.compatible(spec, recorded)
    assert not compatibility.compatible({**spec, "seed": 42}, recorded)
    assert not compatibility.compatible({**spec, "code": ["unknown", "tasks"]}, recorded)


def test_weighted_mac_resume(tmp_path):
    import inspect

    if (
        "final_target_weight"
        not in inspect.signature(bench.OrderedComparisonTrainer.train_global_batch).parameters
    ):
        pytest.skip("E000.9 requires the ATCG-FM weighting branch")

    def run(key, action, pause=0, weight=32):
        args = bench.parse(
            [
                action,
                "--task",
                "selective",
                "--model",
                "mac",
                "--answer-weight",
                str(weight),
                "--root",
                str(tmp_path / key),
                "--pause-at",
                str(pause),
            ]
        )
        bench.train(args)
        return checkpoint(args.root)

    direct = run("direct", "start")
    run("cut", "start", 2)
    (tmp_path / "cut" / "w32").rename(tmp_path / "cut" / "w8")
    with pytest.raises(ValueError, match="incompatible"):
        run("cut", "resume", weight=8)
    (tmp_path / "cut" / "w8").rename(tmp_path / "cut" / "w32")
    resumed = run("cut", "resume")
    assert resumed["training_state"] == {"step": 10, "tokens_seen": 5120}
    for field in ("model_state", "optimizer_state", "stream_state", "torch_rng_state"):
        torch.testing.assert_close(direct[field], resumed[field], atol=0, rtol=0)


def test_answer_weight_constraints():
    for options in ([], ["--task", "selective", "--horizon", "1"]):
        with pytest.raises(SystemExit):
            bench.parse(["start", "--answer-weight", "8", *options])


@pytest.mark.parametrize("model", ["full", "mac"])
def test_exposure_fork(tmp_path, monkeypatch, model):
    import inspect

    import selective

    if (
        "final_target_weight"
        not in inspect.signature(bench.OrderedComparisonTrainer.train_global_batch).parameters
    ):
        pytest.skip("weighting branch required")

    def run(key, action="start", pause=0):
        options = (
            ["--exposure", "--source", str(tmp_path / "parent")]
            if key == "child"
            else ["--stage", "pilot", "--task", "selective", "--answer-weight", "32"]
        )
        args = bench.parse(
            [
                action,
                "--model",
                model,
                "--root",
                str(tmp_path / key),
                "--pause-at",
                str(pause),
                *options,
            ]
        )
        bench.train(args)
        return next(args.root.iterdir())

    monkeypatch.setitem(selective.BUDGETS, "pilot", Budget(40, 40, 40, 16, "nano"))
    direct = run("reference")
    monkeypatch.setitem(selective.BUDGETS, "pilot", Budget(40, 40, 40, 4, "nano"))
    parent = run("parent")
    before = {f.name: bench.digest(f) for f in parent.iterdir()}
    child = run("child", pause=21)
    assert (
        (child / "metrics.jsonl").read_bytes().startswith((parent / "metrics.jsonl").read_bytes())
    )
    with pytest.raises(FileExistsError):
        run("child")
    assert before == {f.name: bench.digest(f) for f in parent.iterdir()}
    parent.rename(tmp_path / "archived")
    run("child", "resume", pause=43)
    latest = json.loads((child / "checkpoints.json").read_text())[0]
    (child / latest["file"]).write_bytes(b"bad")
    run("child", "resume")
    assert {x["step"] for x in json.loads((child / "checkpoints.json").read_text())} == {
        20,
        40,
        75,
        80,
    }
    a = checkpoint(direct.parent)
    b = checkpoint(child.parent)
    for key in (
        "training_state",
        "model_state",
        "optimizer_state",
        "torch_rng_state",
        "stream_state",
    ):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)

    def events(folder):
        return [
            {k: v for k, v in json.loads(line).items() if k != "seconds"}
            for line in (folder / "metrics.jsonl").read_text().splitlines()
        ]

    assert events(direct) == events(child)
    assert not (child / "test.json").exists()


@pytest.mark.parametrize(
    "flag,value",
    [("--answer-weight", "8"), ("--stage", "smoke"), ("--horizon", "1"), ("--task", "recall")],
)
def test_exposure_protocol(flag, value):
    with pytest.raises(SystemExit):
        bench.parse(["start", "--exposure", "--model", "mac", flag, value])


@pytest.mark.parametrize("name", ["full", "mac"])
def test_frozen_transfer(name):
    import transfer
    import transfer_tasks

    bench.ready("cpu")
    model = bench.make(name, "nano", 64, "cpu", 17, transfer.TOKENIZER).model.eval()
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows = transfer_tasks.examples("control")[:8]
    scores = transfer.evaluate(model, rows)
    assert scores == transfer.evaluate(model, rows)
    assert all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(before, model.state_dict(), rtol=0, atol=0)
    if name == "mac":
        assert scores["reset"]["keep"] == 0.25
    else:
        ids = torch.tensor([transfer.TOKENIZER.encode(r[:-1], add_bos=True) for r in rows])
        logits = model.forward_segment(ids, None).logits[:, -1]
        assert scores["full"]["predictions"] == logits[:, :4].argmax(-1).tolist()


@pytest.mark.parametrize("name", ["full", "mac"])
def test_context_branches_and_generation(name):
    import math

    from context_tasks import stream
    from generate_digits import complete
    from long_context import TOKENIZER, probe

    bench.ready("cpu")
    model = bench.make(name, "nano", 64, "cpu", 17, TOKENIZER).model.eval()
    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows = stream("write", 0)
    results = probe(model, rows, (64, 96, 128))
    last = probe(model, rows, (128,))
    for key, val in last.items():
        assert results[key] == val
    mode = "mac" if name == "mac" else "window"
    from atcg.runtime import StatefulInferencePolicy, forward_independent_sequences

    for length in (64, 128):
        inputs = torch.tensor(
            [TOKENIZER.encode(row[: length - 2] + "Q", add_bos=True) for row in rows]
        )
        direct = forward_independent_sequences(
            model,
            inputs if name == "mac" else inputs[:, -64:],
            pad_id=TOKENIZER.pad_id,
            stateful_policy=StatefulInferencePolicy(memory_mode="adaptive"),
        )
        logits = direct.logits[:, -1]
        assert results[mode, length]["predictions"] == logits[:, :4].argmax(-1).tolist()
        bits = -logits.log_softmax(-1).diagonal().double().mean().item() / math.log(2)
        assert results[mode, length]["bits"] == pytest.approx(bits)
    sample = complete(model, "2", 1.0, 13001)
    assert len(sample) == 5 and sample == complete(model, "2", 1.0, 13001)
    torch.testing.assert_close(initial, model.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("name", ["full", "mac"])
def test_conditional_decode(name):
    from atcg.runtime import StatefulInferencePolicy, forward_independent_sequences
    from conditional import TOKENIZER, choose, evaluate
    from conditional_tasks import inputs, prompt

    bench.ready("cpu")
    model = bench.make(name, "nano", 64, "cpu", 17, TOKENIZER).model.eval()
    rows, block = inputs(0)
    records = evaluate(model, rows, block, lengths=(64,))
    mode = "mac" if name == "mac" else "window"
    for trial in records:
        if trial["mode"] != mode:
            continue
        size = trial["size"]
        prompts = [prompt(row, 64, trial["task"], size, block) for row in rows]
        for pos in (0, size - 1):
            tokens = torch.tensor(
                [
                    TOKENIZER.encode(p + text[:pos], add_bos=True)
                    for p, text in zip(prompts, trial["outputs"], strict=True)
                ]
            )
            direct = forward_independent_sequences(
                model,
                tokens if name == "mac" else tokens[:, -64:],
                pad_id=TOKENIZER.pad_id,
                stateful_policy=StatefulInferencePolicy(memory_mode="adaptive"),
            )
            expected = choose(direct.logits[:, -1]).tolist()
            assert expected == [TOKENIZER.encode(text[pos])[0] for text in trial["outputs"]]
    assert all(p.grad is None for p in model.parameters())
