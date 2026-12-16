"""Read-only CPU probes for the E000.10 architecture and its width counterfactual."""

import argparse
import dataclasses
import inspect
import json
from pathlib import Path

import torch
from bench import OrderedComparisonTrainer, digest, make, ready
from exposure_report import SEEDS
from long_context import load
from synbiotorch.models.titans import mac, memory, state
from transfer import TOKENIZER

SOURCES = {
    mac: "2147ce4360e395c473d90d52224d2842ca473740bb6dd9edf098200b37621393",
    memory: "c2c46e28c4ef89c1a660114b5b89887a619414dc79d17e45bca7bf6e026b7242",
    state: "4759dd0100419cf044f04438495d25a2c072e762dccf60271666790a3dc001d1",
}


def counts(model):
    return [model.parameter_count(), model.recurrent_state_elements()]


def resize(model, **changes):
    blocks = tuple(dataclasses.replace(b, **changes) for b in model.config.blocks)
    return type(model)(dataclasses.replace(model.config, blocks=blocks))


def update_error(mac):
    """Independently evaluate Eq. 3 twice, including nonzero momentum at step two."""
    mem = mac.memory
    state = mac.initial_state()
    x = torch.linspace(-1, 1, 128).reshape(2, 64)
    k, v, _ = mem._project_writes(state, x)
    gates = mem.gates(x)
    actual = mem.update(
        state,
        x,
        valid_mask=torch.ones(2, dtype=torch.bool),
        query_history=state.query_history,
        create_graph=False,
    )
    w, s = state.fast_weights.copy(), state.surprise.copy()
    for i in range(2):
        pred = torch.func.functional_call(mem.memory, w, (k[i],))
        grads = torch.autograd.grad((pred - v[i]).square().sum() / 2, tuple(w.values()))
        for name, grad in zip(w, grads, strict=True):
            s[name] = gates.eta[name][i] * s[name] - gates.theta[name][i] * grad
            w[name] = (1 - gates.alpha[name][i]) * w[name] + s[name]
    return max(
        (expected[key] - observed[key]).detach().abs().max().item()
        for expected, observed in ((w, actual.fast_weights), (s, actual.surprise))
        for key in expected
    )


def probe(model):
    """Use a fixed synthetic input. No optimizer or checkpoint writes."""
    model.eval()
    original = [p.detach().clone() for p in model.parameters()]
    x = torch.tensor([TOKENIZER.encode("0123" * 8)])
    y = x.clone()
    y[:, 16:] = (y[:, 16:] + 1) % 4
    first = model.forward_segment(x, None)
    other = model.forward_segment(y, None)
    prefix = (first.logits[:, :16] - other.logits[:, :16]).detach().abs().max().item()
    key = "in_projection.weight"
    fast = first.states[0].blocks[0].fast_weights[key]
    base = model.blocks[0].mac.memory.memory.in_projection.weight
    delta = (fast - base).detach().abs().max().item()
    errors = [update_error(block.mac) for block in model.blocks]
    if any(not torch.equal(p, q) for p, q in zip(original, model.parameters(), strict=True)):
        raise ValueError("evaluation changed registered parameters")

    # Test graph connectivity separately from detached inference.
    model.train()
    try:
        a = model.forward_segment(x, None)
        block = a.states[0].blocks[0]
        b = model.forward_segment(y, a.states)
        (carry,) = torch.autograd.grad(
            b.logits[0, -1, 0], block.fast_weights[key], retain_graph=True
        )
        (higher,) = torch.autograd.grad(block.surprise[key].square().sum(), base)
    finally:
        model.eval()
    positive = [delta, carry.norm().item(), higher.norm().item()]
    if not all(0 < z < float("inf") for z in positive) or not all(
        0 <= z <= 1e-6 for z in [prefix, *errors]
    ):
        raise ValueError((prefix, errors, positive))
    return {
        "prefix_max_error": prefix,
        "recurrence_max_error": max(errors),
        "fast_max_change": delta,
        "carry_grad_norm": positive[1],
        "surprise_grad_norm": positive[2],
    }


def audit(root=None):
    ready("cpu")
    for module, expected in SOURCES.items():
        if digest(Path(inspect.getfile(module))) != expected:
            raise ValueError(f"source changed since fidelity review: {module.__name__}")
    rows = []
    for seed in SEEDS if root else (17,):
        for name in ("full", "mac"):
            reference = make(name, "micro", 64, "cpu", seed, TOKENIZER).model
            if root:
                model, path, meta = load(root, name, seed)
                spec = json.loads((path.parent / "run.json").read_text())
                if (
                    spec["atcg"] != "dba48467f2840e3e862c94262aee0f282093eb7e"
                    or spec["runtime"] != digest(Path(inspect.getfile(OrderedComparisonTrainer)))
                    or [spec["params"], spec["state"]] != counts(model)
                    or spec["model_config"] != model.config.to_dict()
                ):
                    raise ValueError("runtime or architecture differs from archived manifest")
                if model.config != reference.config:
                    raise ValueError("checkpoint does not match the E000.10 constructor")
            else:
                model, meta = reference, {"model": name, "seed": seed}
            row = dict(**meta, counts=counts(model))
            if name == "mac":
                row.update(probe(model))
                row["expansion4"] = counts(resize(model, memory_expansion_factor=4))
            else:
                row["wider_control"] = counts(resize(model, mlp_hidden_size=784))
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="E000.10 archive. Omit for fresh models.")
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
