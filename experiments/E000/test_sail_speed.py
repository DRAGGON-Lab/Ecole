"""Short CPU-only optimizer and recovery checks on generated 4SAIL v1 examples."""

import pytest
import sail_memory
import sail_speed as speed
import sail_study as base
import torch
from atcg.runtime import OrderedComparisonTrainer, restore_ordered_trainer, save_checkpoint
from sail4.languages import sample


def make(variant):
    base.bench.ready("cpu")
    original = base.make("mac", 4, 17)
    if variant == "mac":
        return original
    return OrderedComparisonTrainer(
        sail_memory.candidate(original.model, variant),
        pad_id=base.TOK.pad_id,
        segment_length=32,
        config=original.config,
    )


def batches(split):
    docs = [sample("S03", "linear", split, i)[:size] for i, size in enumerate((321, 306))]
    return base.bench.dataset(docs, 32, 2, base.TOK)


def same(a, b):
    assert a.state == b.state
    torch.testing.assert_close(a.model.state_dict(), b.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(a.optimizer.state_dict(), b.optimizer.state_dict(), rtol=0, atol=0)


@pytest.mark.parametrize("variant", speed.VARIANTS)
def test_partial_epoch_resume(variant, tmp_path):
    ordered = list(batches("train").iter_batches(2))
    a = make(variant)
    a.train_global_batch(ordered[0])
    assert a.state_store.active_streams
    path = tmp_path / "smoke.pt"
    identity = base.fingerprint(["E000.16f", variant])
    save_checkpoint(
        path,
        model=a.model,
        optimizer=a.optimizer,
        training_state=a.state,
        stream_state=a.state_store.state_dict(),
        experiment_state={"global_batch_index": 1, "dataset_fingerprint": identity},
    )
    b = make(variant)
    assert restore_ordered_trainer(str(path), b, dataset_fingerprint=identity) == 1
    same(a, b)
    for batch in ordered[1:]:
        assert a.train_global_batch(batch).loss == b.train_global_batch(batch).loss
    assert a.state.tokens_seen == 627 and not a.state_store.active_streams
    same(a, b)
    assert base.score(a, batches("validation")) == base.score(b, batches("validation"))
    if variant == "direct":
        reference = make("mac")
        for batch in ordered:
            reference.train_global_batch(batch)
        same(reference, a)
        assert base.score(reference, batches("validation")) == base.score(a, batches("validation"))


def test_speed_report():
    output = speed.run(2, 1)
    assert output["optimizer_steps"] == 0 and output["device"] == "cpu"
    results = output["results"]
    assert set(results) == set(base.SEGMENTS) | set(speed.VARIANTS)
    assert all(r["symbols_per_second"] > 0 for r in results.values())
    assert results["chunk16"]["comparison"]["relative_to"] == "partial1"
    assert results["partial1"]["comparison"]["max_abs"]["logits"] > 0


def test_tiny_updates():
    results = speed.optimizer_smoke(2)
    assert set(results) == set(base.SEGMENTS) | {"direct", "batched"}
    assert results["direct"]["parameter_max_abs"] == 0
    assert results["batched"]["parameter_max_abs"] < 3e-5
    assert results["batched"]["validation_bits_per_symbol"] == pytest.approx(
        results["mac"]["validation_bits_per_symbol"], abs=3e-5, rel=0
    )
