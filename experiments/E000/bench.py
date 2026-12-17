"""Standalone E000 driver. Run with the locked ATCG-FM interpreter."""

import argparse
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import random
import signal
import statistics
import subprocess
import time
from pathlib import Path

import atcg.models
import torch
from atcg.models import GenomicLanguageModel, attention_tiny, titans_mac_tiny
from atcg.runtime import (
    OrderedComparisonConfig,
    OrderedComparisonTrainer,
    load_checkpoint,
    restore_ordered_trainer,
    save_checkpoint,
)
from atcg.sequence import FixedAlphabetTokenizer, OrderedCausalStreamDataset, SequenceRecord
from tasks import BUDGETS, MODELS, SIZES, TASKS, partitions

HERE = Path(__file__).resolve().parent
TOK = FixedAlphabetTokenizer(alphabet="0123Q")
BATCH = 8


def revision(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def make(name, scale, length, device, seed, tokenizer=TOK, *, width=False):
    random.seed(seed)
    torch.manual_seed(seed)
    d, a, m = SIZES[scale]
    if width:
        if scale != "micro" or name not in ("mac", "full"):
            raise ValueError("invalid width arm")
        a = 784
    mac = name == "mac"
    segment = length if name == "full" else 32
    shared = {"vocab_size": tokenizer.vocab_size, "d_model": d, "n_heads": 4, "n_layers": 2}
    cfg = (
        titans_mac_tiny(**shared, segment_length=segment, memory_expansion_factor=4 if width else 2)
        if mac
        else attention_tiny(**shared, max_seq_len=segment)
    )
    cfg = dataclasses.replace(
        cfg,
        blocks=tuple(dataclasses.replace(b, mlp_hidden_size=m if mac else a) for b in cfg.blocks),
    )
    model = GenomicLanguageModel(cfg).to(device)
    opt = OrderedComparisonConfig(
        global_batch_size=BATCH,
        microbatch_size=2 if mac else BATCH,
        device=device,
        precision="float32",
        seed=seed,
    )
    return OrderedComparisonTrainer(
        model, pad_id=tokenizer.pad_id, segment_length=segment, config=opt
    )


def dataset(rows, segment, horizon, tokenizer=TOK):
    return OrderedCausalStreamDataset(
        [SequenceRecord(str(i), r) for i, r in enumerate(rows)],
        tokenizer,
        segment_length=segment,
        gradient_horizon=horizon,
        include_bos=True,
        include_eos=False,
    )


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def ready(device):
    if device == "mps":
        if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("Require native MPS with CPU fallback disabled")
    else:
        torch.set_num_threads(1)


def step(t, batch, answer_weight=None):
    device = t.config.device
    sync(device)
    start = time.perf_counter()
    if answer_weight is None:
        row = t.train_global_batch(batch)
    else:
        row = t.train_global_batch(batch, final_target_weight=answer_weight)
    sync(device)
    elapsed = time.perf_counter() - start
    if not all(map(math.isfinite, [row.loss, row.gradient_norm])):
        raise FloatingPointError("nonfinite global step")
    return {
        "step": row.step,
        "targets": row.tokens_seen,
        "n": row.tokens,
        "loss": row.loss,
        "grad": row.gradient_norm,
        "seconds": elapsed,
        "lr": t.optimizer.param_groups[0]["lr"],
        "mps_bytes": torch.mps.current_allocated_memory() if device == "mps" else None,
    }


def evaluate(t, rows, reset=False, tokenizer=TOK):
    model = t.model.eval()
    L = t.segment_length
    scores = []
    predictions = []
    for start in range(0, len(rows), BATCH):
        ids = torch.tensor(
            [tokenizer.encode(x, add_bos=True) for x in rows[start : start + BATCH]],
            device=t.device,
        )
        states = None
        logits = []
        with torch.set_grad_enabled(model.config.is_stateful):
            for j in range(0, ids.shape[1] - 1, L):
                out = model.forward_segment(ids[:, j : j + L], None if reset else states)
                states = tuple(x.detach() for x in out.states)
                logits.append(out.logits.detach())
        y = ids[:, 1:]
        z = torch.cat(logits, dim=1)
        nll = -z.log_softmax(-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        correct = z[:, :, :4].argmax(-1).eq(y)
        if tokenizer is not TOK:
            predictions.extend(z[:, -1, :4].argmax(-1).tolist())
        scores.append(
            torch.stack([correct[:, 5], correct[:, -1], nll[:, -1], nll.mean(1)], dim=1).cpu()
        )
    x = torch.cat(scores).double()
    local, final, loss, mean = x.mean(0).tolist()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite validation")
    if predictions:
        import selective

        return dict(
            local=local,
            final=final,
            final_bits=loss / math.log(2),
            bits=mean / math.log(2),
            **selective.diagnostics(rows, predictions),
        )
    groups = x[:, 1].reshape(-1, 4).mean(1).tolist()
    return {
        "local": local,
        "final": final,
        "final_bits": loss / math.log(2),
        "bits": mean / math.log(2),
        "quartet_se": statistics.stdev(groups) / math.sqrt(len(groups)),
        "groups": groups,
    }


def probe(device):
    for name in MODELS:
        t = make(name, "micro", 64, device, 17)
        rows = partitions("recall", BUDGETS["smoke"], 64)[0]["train"]
        batches = dataset(rows, t.segment_length, 2).iter_batches(BATCH)
        times = []
        for i in range(4):
            result = step(t, next(batches))
            if i:
                times.append(result["seconds"])
        rate = result["n"] / statistics.mean(times)
        print(
            json.dumps(
                dict(
                    model=name,
                    params=t.model.parameter_count(),
                    state=t.model.recurrent_state_elements(),
                    device=device,
                    targets_per_second=rate,
                    pilot_training_seconds=65536 * 4 / rate,
                    **result,
                )
            ),
            flush=True,
        )


def atomic(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    temp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def train(a):
    if a.answer_weight is not None:
        import inspect

        if (
            "final_target_weight"
            not in inspect.signature(OrderedComparisonTrainer.train_global_batch).parameters
        ):
            raise RuntimeError("E000.9 requires the ATCG-FM final-target-weight runtime")
    ready(a.device)
    tokenizer, build, budgets = TOK, partitions, BUDGETS
    sources = ["bench.py", "tasks.py"]
    if a.task == "selective":
        import selective

        tokenizer = FixedAlphabetTokenizer(alphabet=selective.ALPHABET)
        build, budgets = selective.partitions, selective.BUDGETS
        sources.append("selective.py")
    if a.stage not in budgets:
        raise ValueError(f"{a.task} supports {list(budgets)}")
    b = budgets[a.stage]
    if a.width:
        b = dataclasses.replace(b, epochs=16 if a.stage == "pilot" else 2, scale="micro")
    scale = a.scale or b.scale
    rows, hashes = build(a.task, b, a.length)
    t = make(a.model, scale, a.length, a.device, a.seed, tokenizer, width=a.width)
    ds = dataset(rows["train"], t.segment_length, a.horizon, tokenizer)
    spec = {
        "version": 1,
        "stage": a.stage,
        "budget": dataclasses.asdict(b),
        "model": a.model,
        "task": a.task,
        "seed": a.seed,
        "length": a.length,
        "horizon": a.horizon,
        "scale": scale,
        "hashes": hashes,
        "optimizer": dataclasses.asdict(t.config),
        "params": t.model.parameter_count(),
        "state": t.model.recurrent_state_elements(),
        "model_config": t.model.config.to_dict(),
        "torch": str(torch.__version__),
        "code": [digest(HERE / f) for f in sources],
        "atcg": revision(Path(atcg.models.__file__).parent),
    }
    if a.answer_weight is not None:
        spec.update(
            answer_weight=a.answer_weight,
            runtime=digest(Path(inspect.getfile(OrderedComparisonTrainer))),
        )
    if a.exposure or a.width:
        import exposure

        spec["code"].append(digest(HERE / "exposure.py"))
    if a.width:
        spec["study"] = "E000.15"
        expected = (334336, 134016) if a.model == "mac" else (334848, 0)
        if (spec["params"], spec["state"]) != expected:
            raise ValueError("width architecture changed")
    if a.exposure:
        parent_spec = {**spec, "code": spec["code"][:-1]}
        b = dataclasses.replace(b, epochs=16)
        spec = {
            **spec,
            "budget": dataclasses.asdict(b),
            "study": "E000.10",
        }
    root = (
        a.root
        / f"{a.stage}-{scale}-{a.task}-{a.model}-L{a.length}-H{a.horizon}-{a.seed}-{a.device}"
    )
    root.mkdir(parents=True, exist_ok=True)
    with (root / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "run.json"
        index = root / "checkpoints.json"
        log = root / "metrics.jsonl"
        state = {
            "epoch": 0,
            "global_batch_index": 0,
            "seconds": 0.0,
            "offset": 0,
        }
        prev = None
        if a.action == "start":
            if any(p.name != "lock" for p in root.iterdir()):
                raise FileExistsError(f"{root} exists. Use resume")
            if a.exposure:
                spec["parent"], state = exposure.inherit(
                    a.source / "w32" / root.name, parent_spec, t, log
                )
                random.setstate(state["python_rng"])
        elif a.exposure:
            spec["parent"] = json.loads(manifest.read_text())["parent"]
        identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        if a.action == "start":
            state["dataset_fingerprint"] = identity
            atomic(manifest, dict(identity=identity, ecole=revision(HERE), **spec))
        else:
            saved = json.loads(manifest.read_text())
            recorded = saved.pop("identity")
            saved.pop("ecole")
            if a.width and saved != spec:
                raise ValueError("incompatible width manifest")
            if recorded != identity:
                from compatibility import compatible

                if not compatible(spec, recorded):
                    raise ValueError("incompatible experiment")
                identity = recorded
            if a.exposure:
                exposure.verify_prefix(log, spec["parent"])
            for item in json.loads(index.read_text()):
                path = root / item["file"]
                if path.exists() and digest(path) == item["sha256"]:
                    prev = item
                    break
                print("Skipping damaged checkpoint", path)
            if prev is None:
                raise ValueError("no intact checkpoint")
            loaded = load_checkpoint(path)
            state = dict(loaded.experiment_state)
            restore_ordered_trainer(str(path), t, dataset_fingerprint=identity)
            random.setstate(state["python_rng"])
            if a.device == "mps":
                torch.mps.set_rng_state(state["mps_rng"])
            if log.stat().st_size < state["offset"]:
                raise ValueError("metrics incomplete")
            if a.action == "test":
                if state["epoch"] != b.epochs:
                    raise ValueError("test requires final epoch")
                if (root / "test.json").exists():
                    raise FileExistsError("test already recorded")
                scores = assess(t, rows["test"], a, tokenizer)
                atomic(root / "test.json", dict(checkpoint=prev, **scores))
                print(root, summary(scores))
                return
            if state["epoch"] == b.epochs:
                raise ValueError("already complete")
        stop = False

        def interrupt(*_):
            nonlocal stop
            if stop:
                raise KeyboardInterrupt
            stop = True

        old = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            with log.open("ab") as f:
                f.truncate(state["offset"])

                def emit(row):
                    f.write((json.dumps(row, allow_nan=False) + "\n").encode())

                def commit():
                    nonlocal prev
                    f.flush()
                    os.fsync(f.fileno())
                    state.update(
                        offset=f.tell(),
                        python_rng=random.getstate(),
                        mps_rng=torch.mps.get_rng_state() if a.device == "mps" else None,
                    )
                    p = root / f"step-{t.state.step}-{state['epoch']}.pt"
                    save_checkpoint(
                        p,
                        model=t.model,
                        optimizer=t.optimizer,
                        training_state=t.state,
                        stream_state=t.state_store.state_dict(),
                        experiment_state=state,
                    )
                    entry = {
                        "file": p.name,
                        "sha256": digest(p),
                        "offset": f.tell(),
                        "step": t.state.step,
                        "epoch": state["epoch"],
                    }
                    if a.exposure or a.width:
                        history = json.loads(index.read_text()) if prev else []
                        keep = exposure.retain(entry, prev, history, b.train // BATCH)
                    else:
                        keep = [entry] + ([prev] if prev and prev["file"] != p.name else [])
                    atomic(index, keep)
                    prev = entry
                    for other in root.glob("step-*.pt"):
                        if other.name not in {x["file"] for x in json.loads(index.read_text())}:
                            other.unlink()
                    return time.monotonic()

                last = commit() if prev is None else time.monotonic()
                for epoch in range(state["epoch"], b.epochs):
                    for i, batch in enumerate(ds.iter_batches(BATCH)):
                        if i < state["global_batch_index"]:
                            continue
                        if len(batch) != BATCH:
                            raise ValueError("unaligned budget")
                        row = step(t, batch, a.answer_weight)
                        state["seconds"] += row["seconds"]
                        state["global_batch_index"] = i + 1
                        emit(dict(kind="train", epoch=epoch + 1, **row))
                        if stop or t.state.step == a.pause_at:
                            commit()
                            print("Paused", root, t.state)
                            return
                        if time.monotonic() - last >= 300:
                            last = commit()
                    if (
                        t.state_store.active_streams
                        or t.state.tokens_seen != (epoch + 1) * b.train * a.length
                    ):
                        raise ValueError("stream boundary or target mismatch")
                    scores = assess(t, rows["validation"], a, tokenizer)
                    state.update(epoch=epoch + 1, global_batch_index=0)
                    emit(
                        dict(
                            kind="validation",
                            epoch=epoch + 1,
                            targets=t.state.tokens_seen,
                            seconds=state["seconds"],
                            **scores,
                        )
                    )
                    last = commit()
                    print(root, epoch + 1, summary(scores), flush=True)
                    if stop:
                        return
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)


def summary(scores):
    return {k: round(v["final"], 4) for k, v in scores.items()}


def assess(t, rows, a, tokenizer=TOK):
    scores = {"normal": evaluate(t, rows, tokenizer=tokenizer)}
    if a.model == "mac":
        scores["reset"] = evaluate(t, rows, True, tokenizer)
    if a.task == "selective" and a.model != "full":
        control = scores.get("reset", scores["normal"])["programs"]
        if any(control[k] != 0.25 for k in ("K", "KKK")):
            raise ValueError("selective chance control failed")
    if (
        a.task == "recall"
        and a.model != "full"
        and scores.get("reset", scores["normal"])["final"] != 0.25
    ):
        raise ValueError("paired chance control failed")
    return scores


def parse(args=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["probe", "start", "resume", "test"])
    p.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    p.add_argument("--model", choices=MODELS, default="short")
    p.add_argument("--stage", choices=BUDGETS)
    p.add_argument("--task", choices=(*TASKS, "selective"))
    p.add_argument("--scale", choices=SIZES)
    p.add_argument("--length", type=int, choices=[64, 128, 256, 512, 1024], default=64)
    p.add_argument("--horizon", type=int, choices=[1, 2], default=2)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--pause-at", type=int)
    p.add_argument("--answer-weight", type=int, choices=(1, 8, 32))
    p.add_argument("--root", type=Path, default=HERE.parents[1] / "runs" / "E000")
    p.add_argument("--width", action="store_true", help="E000.15 synthetic width study")
    p.add_argument("--exposure", action="store_true", help="E000.10 continuation from E000.9")
    p.add_argument("--source", type=Path, default=HERE.parents[1] / "runs" / "E0009")
    parsed = p.parse_args(args)
    if parsed.width:
        if (
            parsed.exposure
            or parsed.action == "probe"
            or parsed.device != "cpu"
            or parsed.model not in ("full", "mac")
            or parsed.seed not in (17, 42, 73)
            or parsed.task not in (None, "selective")
            or parsed.stage not in (None, "smoke", "pilot")
            or parsed.scale not in (None, "micro")
            or parsed.length != 64
            or parsed.horizon != 2
            or parsed.answer_weight not in (None, 32)
        ):
            p.error("E000.15 requires full/mac, selective micro CPU, L64 H2 w32 and seed 17/42/73")
        parsed.task, parsed.answer_weight = "selective", 32
        if parsed.root == p.get_default("root"):
            parsed.root = parsed.root.with_name("E00015")
    parsed.task = parsed.task or ("selective" if parsed.exposure else "recall")
    parsed.stage = parsed.stage or ("pilot" if parsed.exposure else "smoke")
    if parsed.exposure:
        if (
            parsed.stage != "pilot"
            or parsed.task != "selective"
            or parsed.model not in ("full", "mac")
            or parsed.seed not in (17, 42, 73)
            or parsed.device != "cpu"
            or parsed.action not in ("start", "resume")
            or parsed.scale not in (None, "micro")
            or parsed.length != 64
            or parsed.horizon != 2
            or parsed.answer_weight not in (None, 32)
        ):
            p.error("E000.10 requires start/resume, full/mac, pilot CPU and seed 17, 42 or 73")
        parsed.answer_weight = 32
        if parsed.root == p.get_default("root"):
            parsed.root = parsed.root.with_name("E00010")
    if parsed.answer_weight is not None:
        if parsed.task != "selective" or parsed.horizon != 2 or parsed.action == "probe":
            p.error("--answer-weight requires selective training or evaluation with horizon 2")
        if parsed.root == p.get_default("root"):
            parsed.root = parsed.root.with_name("E0009")
        parsed.root /= f"w{parsed.answer_weight}"
    elif parsed.task == "selective" and parsed.root == p.get_default("root"):
        parsed.root = parsed.root.with_name("E0008")
    return parsed


if __name__ == "__main__":
    args = parse()
    if args.action == "probe":
        ready(args.device)
        probe(args.device)
    else:
        train(args)
