"""E000.12 frozen retrieval beyond the training window, including visibility controls."""

import argparse
import json
import math
from pathlib import Path

import atcg.models
import torch
from atcg.runtime import load_model_checkpoint
from bench import atomic, digest, ready, revision
from context_tasks import GROUPS, LENGTHS, SOURCES, stream
from exposure import fingerprint
from exposure_report import SEEDS, audit
from retention import advance
from transfer import TOKENIZER

HERE = Path(__file__).resolve().parent


def load(root, name, seed):
    folder = root / "w32" / f"pilot-micro-selective-{name}-L64-H2-{seed}-cpu"
    spec, _ = audit(folder)
    if (spec["model"], spec["seed"], spec["atcg"], spec["torch"]) != (
        name,
        seed,
        revision(Path(atcg.models.__file__).parent),
        str(torch.__version__),
    ):
        raise ValueError("wrong environment or checkpoint")
    path = folder / "step-2560-16.pt"
    identity = json.loads((folder / "run.json").read_text())["identity"]
    model, loaded = load_model_checkpoint(path)
    if (
        loaded.experiment_state["dataset_fingerprint"] != identity
        or loaded.training_state.step != 2560
        or model.training
        or model.config.is_stateful != (name == "mac")
    ):
        raise ValueError("expected frozen epoch-16 model")
    return (
        model,
        path,
        {"seed": seed, "model": name, "parent": identity, "checkpoint": digest(path)},
    )


def measure(logits):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite retrieval logits")
    labels = torch.arange(4).repeat(len(logits) // 4)
    guesses = logits[:, :4].argmax(-1)
    loss = -logits.log_softmax(-1).gather(1, labels[:, None]).double() / math.log(2)
    return {
        "predictions": guesses.tolist(),
        "correct": int(guesses.eq(labels).sum()),
        "bits": loss.mean().item(),
    }


def probe(model, rows, lengths=LENGTHS):
    ids = torch.tensor([TOKENIZER.encode(row, add_bos=True) for row in rows])
    if ids.shape[1] < max(lengths) or min(lengths) < 64 or any(n % 32 for n in lengths):
        raise ValueError("expected complete segments")
    result = {}
    state = None
    mac = model.config.is_stateful
    with torch.set_grad_enabled(mac):
        for end in range(32, max(lengths) + 1, 32):
            if end in lengths:
                width = 32 if mac else 64
                query = ids[:, end - width : end].clone()
                query[:, -1] = TOKENIZER.encode("Q")[0]
                # Branch from the pre-query state. Only unqueried chunks feed later probes.
                for mode, initial in (
                    (("mac", state), ("reset", None)) if mac else (("window", None),)
                ):
                    _, logits = advance(model, query, initial)
                    stats = measure(logits)
                    hidden = (mode == "window" and end >= 128) or (mode == "reset" and end >= 96)
                    if hidden and stats["correct"] != len(rows) // 4:
                        raise ValueError("hidden cue control failed")
                    result[mode, end] = stats
            if mac and end < max(lengths):
                state, _ = advance(model, ids[:, end - 32 : end], state)
    return result


def run(root, out, seed):
    ready("cpu")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("full", "mac"):
        model, path, metadata = load(root, name, seed)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        metadata.update(
            study="E000.12",
            code=[
                digest(HERE / f)
                for f in ("long_context.py", "context_tasks.py", "retention.py", "transfer.py")
            ],
        )
        for source in SOURCES:
            for group in range(GROUPS):
                rows = stream(source, group)
                meta = {**metadata, "source": source, "group": group, "inputs": fingerprint(rows)}
                target = out / f"{name}-{seed}-{source}-{group}.json"
                if target.exists():
                    if json.loads(target.read_text())["metadata"] != meta:
                        raise ValueError("conflicting output")
                    continue
                results = [
                    {"mode": mode, "length": length, **stats}
                    for (mode, length), stats in probe(model, rows).items()
                ]
                torch.testing.assert_close(before, model.state_dict(), atol=0, rtol=0)
                if digest(path) != meta["checkpoint"]:
                    raise ValueError("checkpoint changed")
                atomic(target, {"metadata": meta, "results": results})
                print(name, seed, source, group, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--root", type=Path, default=Path("runs/E00010"))
    p.add_argument("--out", type=Path, default=Path("runs/E00012"))
    args = p.parse_args()
    for seed in SEEDS if args.seed is None else (args.seed,):
        run(args.root, args.out, seed)
