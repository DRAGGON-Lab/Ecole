"""E000.16f. Isolated CPU forward/backward timings on generated 4SAIL ABCD symbols."""

import argparse
import inspect
import json
import platform
import resource
import sys
import tempfile
from pathlib import Path
from statistics import median

import atcg.models
import bench
import sail_memory
import sail_study as base
import torch
from atcg.runtime import OrderedComparisonTrainer
from sail4.languages import sample

VARIANTS = ("direct", "batched", "partial1", "chunk16")
ROOT = Path("runs/E00016f")


def fixture(streams):
    docs = [sample("S03", "linear", "train", i)[:256] for i in range(streams)]
    return torch.tensor([base.TOK.encode(d, add_bos=True, add_eos=False) for d in docs])


def compare(name, actual, reference):
    differences = {k: float((actual[k] - ref).abs().max()) for k, ref in reference.items()}
    if name == "direct":
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    elif name == "batched":
        torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-4)
    return differences


def run(streams, repeats):
    bench.ready("cpu")
    for module, expected in base.SOURCES.items():
        if bench.digest(Path(inspect.getfile(module))) != expected:
            raise ValueError("different synbio-torch reference")
    tokens = fixture(streams)
    models = {name: base.make(name, 4, 17).model for name in base.SEGMENTS}
    reference = models["mac"]
    for name in VARIANTS:
        models[name] = sail_memory.candidate(reference, name)
    counts = {name: m.parameter_count() for name, m in models.items()}
    if any(abs(count / counts["mac"] - 1) > 0.05 for count in counts.values()):
        raise ValueError("unmatched budgets")
    errors = {}
    # Warm up once per case, checking every gradient and all final fast-state tensors.
    checked = {}
    for name, model in models.items():
        _, captured = sail_memory.timed_pass(model, tokens, capture=True)
        checked[name] = captured
        if name in VARIANTS:
            baseline = "partial1" if name == "chunk16" else "mac"
            errors[name] = {
                "relative_to": baseline,
                "max_abs": compare(name, captured, checked[baseline]),
            }
    samples = {name: [] for name in models}
    names = list(models)
    for i in range(repeats):
        for name in names if i % 2 == 0 else reversed(names):
            row, _ = sail_memory.timed_pass(models[name], tokens)
            samples[name].append(row)
    results = {}
    for name, rows in samples.items():
        times = {k: median(row[k] for row in rows) for k in rows[0]}
        results[name] = {
            "parameters": counts[name],
            "recurrent_elements_per_stream": models[name].recurrent_state_elements(),
            "loss": float(checked[name]["loss"]),
            "median_ms": times,
            "symbols_per_second": streams * 256000 / times["total_ms"],
            "samples_ms": rows,
            "comparison": errors.get(name),
        }
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "study": "E000.16f",
        "synthetic": "4SAIL v1 S03 linear train prefixes",
        "seed": 17,
        "streams": streams,
        "targets_per_stream": 256,
        "width": 4,
        "input_digest": base.fingerprint(tokens.tolist()),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "dtype": "float32",
        "torch": str(torch.__version__),
        "platform": platform.platform(),
        "warmups": 1,
        "repeats": repeats,
        "order": "alternating forward/reverse",
        "optimizer_steps": 0,
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "ecole": bench.revision(bench.HERE),
        "atcg": bench.revision(Path(atcg.models.__file__).parent),
        "driver_sha256": bench.digest(Path(__file__)),
        "operators_sha256": bench.digest(Path(sail_memory.__file__)),
        "results": results,
    }


def optimizer_smoke(streams):
    """Three updates on fixed prefixes, solely to measure accumulated FP32 differences."""
    from dataclasses import replace

    bench.ready("cpu")
    docs = [sample("S03", "linear", "train", i)[:768] for i in range(streams)]
    val = [sample("S03", "linear", "validation", i)[:129] for i in range(2)]
    results = {}
    for name in (*base.SEGMENTS, "direct", "batched"):
        arm = name if name in base.SEGMENTS else "mac"
        original = base.make(arm, 4, 17)
        model = original.model if name == arm else sail_memory.candidate(original.model, name)
        trainer = OrderedComparisonTrainer(
            model,
            pad_id=base.TOK.pad_id,
            segment_length=original.segment_length,
            config=replace(original.config, global_batch_size=streams, microbatch_size=streams),
        )
        steps = [
            bench.step(trainer, b)
            for b in base.batches(docs, trainer.segment_length).iter_batches(streams)
        ]
        if (
            len(steps) != 3
            or trainer.state.tokens_seen != streams * 768
            or trainer.state_store.active_streams
        ):
            raise ValueError("incorrect smoke exposure")
        measurement = base.score(trainer, base.batches(val, trainer.segment_length))
        results[name] = {
            "steps": steps,
            "validation_bits_per_symbol": measurement["bits_per_token"],
            "median_step_ms": 1000 * median(step["seconds"] for step in steps),
        }
        if name == "mac":
            ref = model.state_dict()
            optimizer = trainer.optimizer.state_dict()
        elif name in ("direct", "batched"):
            results[name]["parameter_max_abs"] = max(
                (p - ref[k]).abs().max().item() for k, p in model.state_dict().items()
            )
            if name == "direct":
                torch.testing.assert_close(ref, model.state_dict(), atol=0, rtol=0)
                torch.testing.assert_close(
                    optimizer, trainer.optimizer.state_dict(), atol=0, rtol=0
                )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streams", type=int, choices=(2, 4), default=2)
    parser.add_argument("--repeats", type=int, choices=range(1, 10), default=3)
    parser.add_argument(
        "--updates",
        action="store_true",
        help="Also run three disposable optimizer steps per matched reference and compatible variant",
    )
    args = parser.parse_args()
    payload = run(args.streams, args.repeats)
    if args.updates:
        payload["optimizer_smoke"] = optimizer_smoke(args.streams)
    ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=ROOT, mode="w", prefix="cpu-", suffix=".json", delete=False
    ) as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print("4SAIL CPU · forward + backward only · median milliseconds")
    print("case             forward backward   total   symbols/s")
    for name, result in payload["results"].items():
        t = result["median_ms"]
        print(
            f"{name:15} {t['forward_ms']:7.2f} {t['backward_ms']:7.2f} {t['total_ms']:8.2f} {result['symbols_per_second']:10.0f}"
        )
    print("partial1 and chunk16 change the memory rule. Compare chunk16 with partial1.")
    if args.updates:
        print(
            "Three-step smoke · median step ms · validation bits/symbol · max weight error vs MAC"
        )
        for name, value in payload["optimizer_smoke"].items():
            print(
                name,
                round(value["median_step_ms"], 2),
                round(value["validation_bits_per_symbol"], 7),
                value.get("parameter_max_abs", ""),
            )
    print(f.name)


if __name__ == "__main__":
    main()
