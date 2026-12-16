"""E000.14 CPU evaluation. Only completed segments are committed to MAC state."""

import argparse
import json
import time
from pathlib import Path

import torch
from bench import atomic, digest, ready
from conditional_tasks import ALPHABET, GROUPS, LENGTHS, SIZES, inputs
from exposure import fingerprint
from exposure_report import SEEDS
from long_context import HERE, TOKENIZER, load
from retention import advance

IDS = TOKENIZER.encode(ALPHABET)


def last(model, ids, state):
    if not model.config.is_stateful:
        return model.forward_segment(ids[:, -64:], None).logits[:, -1].detach()
    count = ids.shape[1]
    if not 1 <= count <= 32:
        raise ValueError("expected a single partial segment")
    padded = torch.full((len(ids), 32), TOKENIZER.pad_id, dtype=torch.long)
    padded[:, :count] = ids
    out = model.forward_segment(padded, state, valid_mask=padded.ne(TOKENIZER.pad_id))
    return out.logits[:, count - 1].detach()


def choose(logits):
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite next-token logits")
    return torch.tensor(IDS)[logits[:, IDS].argmax(-1)]


def rollout(model, ids, state, count, first=None):
    """Feed back only model tokens. MAC replays the growing partial segment."""
    generated = []
    timing = {}
    start = time.perf_counter()
    for i in range(count):
        token = first if i == 0 and first is not None else choose(last(model, ids, state))
        generated.append(token)
        ids = torch.cat((ids, token[:, None]), dim=1)
        if i + 1 in SIZES:
            timing[i + 1] = time.perf_counter() - start
    return [
        "".join(ALPHABET[IDS.index(x)] for x in row)
        for row in torch.stack(generated, dim=1).tolist()
    ], timing


def evaluate(model, rows, block, lengths=LENGTHS):
    ids = torch.tensor([TOKENIZER.encode(row, add_bos=True) for row in rows])
    suffix = torch.tensor(TOKENIZER.encode(block)).repeat(len(rows), 1)
    mac = model.config.is_stateful
    state = None
    records = []
    with torch.set_grad_enabled(mac):
        for end in range(32, max(lengths) + 1, 32):
            window = ids[:, end - 32 : end] if mac else ids[:, max(0, end - 64) : end]
            previous = state
            if mac:
                state, _ = advance(model, window, previous)
            if end not in lengths:
                continue
            for mode in ("mac", "reset") if mac else ("window",):
                start = time.perf_counter()
                query = window.clone()
                query[:, -1] = TOKENIZER.encode("Q")[0]
                carry, logits = advance(model, query, previous if mode == "mac" else None)
                first = choose(logits)
                retrieval = logits[:, :4].argmax(-1).tolist()
                elapsed = time.perf_counter() - start
                echo, times = rollout(
                    model,
                    query[:, :0] if mac else query,
                    carry if mode == "mac" else None,
                    32,
                    first,
                )
                for n in SIZES:
                    records.append(
                        {
                            "mode": mode,
                            "context": end,
                            "task": "echo",
                            "size": n,
                            "outputs": [s[:n] for s in echo],
                            "digits": retrieval,
                            "seconds": elapsed + times[n],
                        }
                    )
                    partial = suffix[:, : 33 - n]
                    initial = partial if mac else torch.cat((window, partial), dim=1)
                    outputs, timing = rollout(model, initial, state if mode == "mac" else None, n)
                    records.append(
                        {
                            "mode": mode,
                            "context": end,
                            "task": "program",
                            "size": n,
                            "outputs": outputs,
                            "seconds": timing[n],
                        }
                    )
    return records


def run(root, out, seed):
    ready("cpu")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("full", "mac"):
        model, path, base = load(root, name, seed)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        code = [
            digest(HERE / f)
            for f in (
                "conditional.py",
                "conditional_tasks.py",
                "context_tasks.py",
                "generation_tasks.py",
                "long_context.py",
                "retention.py",
                "transfer.py",
            )
        ]
        for group in range(GROUPS):
            rows, block = inputs(group)
            meta = {
                **base,
                "study": "E000.14",
                "code": code,
                "group": group,
                "inputs": fingerprint([rows, block]),
            }
            dest = out / f"{name}-{seed}-{group}.json"
            if dest.exists():
                if json.loads(dest.read_text())["metadata"] != meta:
                    raise ValueError("incompatible output")
                continue
            results = evaluate(model, rows, block)
            torch.testing.assert_close(before, model.state_dict(), rtol=0, atol=0)
            if digest(path) != base["checkpoint"]:
                raise ValueError("checkpoint changed")
            atomic(dest, {"metadata": meta, "results": results})
            print(name, seed, group, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--root", type=Path, default=Path("runs/E00010"))
    p.add_argument("--out", type=Path, default=Path("runs/E00014"))
    args = p.parse_args()
    for seed in SEEDS if args.seed is None else (args.seed,):
        run(args.root, args.out, seed)
