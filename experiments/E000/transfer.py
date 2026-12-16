"""Evaluate E000.10 milestones on fresh digit probes without updating parameters."""

import argparse
import json
import math
from pathlib import Path

import atcg.models
import torch
from atcg.runtime import load_model_checkpoint
from atcg.sequence import FixedAlphabetTokenizer
from bench import BATCH, atomic, digest, ready, revision
from exposure import MILESTONES
from exposure_report import SEEDS, audit
from selective import ALPHABET, examples
from transfer_tasks import fingerprint, score, suite

HERE = Path(__file__).resolve().parent
TOKENIZER = FixedAlphabetTokenizer(alphabet=ALPHABET)


def evaluate(model, rows):
    """Only the recurrent state travels between the two MAC segments."""
    mac = model.config.is_stateful
    outputs = {"mac": [], "reset": []} if mac else {"full": []}
    for i in range(0, len(rows), BATCH):
        ids = torch.tensor([TOKENIZER.encode(r[:-1], add_bos=True) for r in rows[i : i + BATCH]])
        if ids.shape[1] != 64:
            raise ValueError("expected 64 inputs")
        with torch.set_grad_enabled(mac):
            if mac:
                first = model.forward_segment(ids[:, :32], None)
                state = tuple(x.detach() for x in first.states)
                for mode, initial in (("mac", state), ("reset", None)):
                    output = model.forward_segment(ids[:, 32:], initial)
                    outputs[mode].append(output.logits[:, -1].detach())
            else:
                with torch.no_grad():
                    outputs["full"].append(model.forward_segment(ids, None).logits[:, -1].detach())
    targets = torch.tensor([int(r[-1]) for r in rows])
    results = {}
    for mode, batches in outputs.items():
        logits = torch.cat(batches)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite answer logits")
        predictions = logits[:, :4].argmax(-1).tolist()
        nll = -logits.log_softmax(-1).gather(1, targets[:, None]).double().mean().item()
        results[mode] = {
            **score(rows, predictions),
            "bits": nll / math.log(2),
            "predictions": predictions,
        }
    return results


def run(root, out, seed):
    ready("cpu")
    tasks = suite()
    prior = {
        r[:-1] for split, n in [("train", 1280), ("validation", 320)] for r in examples(split, n)
    }
    if any(row[:-1] in prior for rows in tasks.values() for row in rows):
        raise ValueError("probe overlaps training or validation")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("full", "mac"):
        folder = root / "w32" / f"pilot-micro-selective-{name}-L64-H2-{seed}-cpu"
        spec, _ = audit(folder)
        if (spec["model"], spec["seed"], spec["atcg"], spec["torch"]) != (
            name,
            seed,
            revision(Path(atcg.models.__file__).parent),
            str(torch.__version__),
        ):
            raise ValueError("checkpoint environment mismatch")
        identity = json.loads((folder / "run.json").read_text())["identity"]
        for epoch in reversed(MILESTONES):
            path = folder / f"step-{160 * epoch}-{epoch}.pt"
            metadata = {
                "study": "E000.11",
                "seed": seed,
                "epoch": epoch,
                "model": name,
                "parent": identity,
                "checkpoint": digest(path),
                "code": [digest(HERE / f) for f in ("transfer.py", "transfer_tasks.py")],
                "hashes": {k: fingerprint(rows) for k, rows in tasks.items()},
            }
            target = out / f"{name}-{seed}-{epoch}.json"
            if target.exists():
                if json.loads(target.read_text())["metadata"] != metadata:
                    raise ValueError(f"conflicting output {target}")
                continue
            model, loaded = load_model_checkpoint(path)
            if (
                loaded.experiment_state["dataset_fingerprint"] != identity
                or loaded.experiment_state["epoch"] != epoch
                or loaded.training_state.step != 160 * epoch
                or model.training
                or model.config.is_stateful != (name == "mac")
            ):
                raise ValueError("wrong checkpoint")
            initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
            results = {case: evaluate(model, rows) for case, rows in tasks.items()}
            torch.testing.assert_close(initial, model.state_dict(), atol=0, rtol=0)
            if digest(path) != metadata["checkpoint"]:
                raise ValueError("source checkpoint changed")
            atomic(target, {"metadata": metadata, "results": results})
            print(name, seed, epoch, {k: v[name]["both"] for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/E00010"))
    parser.add_argument("--out", type=Path, default=Path("runs/E00011"))
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    for seed in SEEDS if args.seed is None else (args.seed,):
        run(args.root, args.out, seed)
