"""E000.10 continuation contract for the synthetic E000.9 pilots."""

import hashlib
import json

MILESTONES = (4, 8, 16)
PILOT_DRIVER = "81c31276a65e649626484c4603f8eb553b580a154baf35e49653f8eb9946fd72"


CONTINUATION_DRIVER = "5b225dd6f611630e22068d39bebeb353d10114708a022b67045284ed44ea3009"


def fingerprint(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def parent_data(folder, expected):
    """Accept the reviewed original driver or a fresh four-epoch replication."""
    manifest = json.loads((folder / "run.json").read_text())
    identity = manifest.pop("identity")
    manifest.pop("ecole")
    drivers = (expected["code"][0], PILOT_DRIVER, CONTINUATION_DRIVER)
    if fingerprint(manifest) != identity or identity not in {
        fingerprint({**expected, "code": [driver, *expected["code"][1:]]}) for driver in drivers
    }:
        raise ValueError("incompatible E000.9 parent")
    entry = json.loads((folder / "checkpoints.json").read_text())[0]
    steps = expected["budget"]["train"] * 4 // expected["optimizer"]["global_batch_size"]
    targets = expected["budget"]["train"] * 4 * expected["length"]
    path = folder / f"step-{steps}-4.pt"
    if (entry["epoch"], entry["step"], entry["file"]) != (4, steps, path.name):
        raise ValueError("require completed epoch four")
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        raise ValueError("damaged parent checkpoint")
    with (folder / "metrics.jsonl").open("rb") as f:
        metrics = f.read(entry["offset"])
    events = [json.loads(line) for line in metrics.splitlines()]
    if (
        len(metrics) != entry["offset"]
        or not metrics.endswith(b"\n")
        or [e["step"] for e in events if e["kind"] == "train"] != list(range(1, steps + 1))
        or [e["epoch"] for e in events if e["kind"] == "validation"] != [1, 2, 3, 4]
        or events[-1]["kind"] != "validation"
        or events[-1]["targets"] != targets
    ):
        raise ValueError("incomplete parent metrics")
    lineage = {
        "identity": identity,
        "checkpoint": entry["sha256"],
        "metrics": hashlib.sha256(metrics).hexdigest(),
        "offset": len(metrics),
    }
    return lineage, path, metrics


def inherit(folder, expected, trainer, destination):
    from atcg.runtime import load_checkpoint, restore_ordered_trainer

    lineage, path, metrics = parent_data(folder, expected)
    state = dict(load_checkpoint(path).experiment_state)
    cursor = restore_ordered_trainer(str(path), trainer, dataset_fingerprint=lineage["identity"])
    targets = expected["budget"]["train"] * 4 * expected["length"]
    if (
        state["epoch"] != 4
        or cursor != 0
        or trainer.state_store.active_streams
        or state["offset"] != len(metrics)
        or trainer.state.tokens_seen != targets
        or trainer.state.step * trainer.config.global_batch_size * expected["length"] != targets
        or state["seconds"] != json.loads(metrics.splitlines()[-1])["seconds"]
    ):
        raise ValueError("invalid epoch-four state")
    destination.write_bytes(metrics)
    return lineage, state


def verify_prefix(log, lineage):
    with log.open("rb") as f:
        prefix = f.read(lineage["offset"])
    if hashlib.sha256(prefix).hexdigest() != lineage["metrics"]:
        raise ValueError("parent metric prefix changed")


def retain(entry, previous, history, steps_per_epoch):
    retained = [entry]
    if previous and previous["file"] != entry["file"]:
        retained.append(previous)
    for item in history:
        if (
            item["epoch"] in MILESTONES
            and item["step"] == steps_per_epoch * item["epoch"]
            and item["step"] < entry["step"]
            and item not in retained
        ):
            retained.append(item)
    return retained
