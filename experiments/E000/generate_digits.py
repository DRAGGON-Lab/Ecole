"""Free-running E000.13 generation with ATCG-FM's reference decoder."""

import argparse
import json
from pathlib import Path

import torch
from atcg.runtime import StatefulInferencePolicy, forward_independent_sequences, generate
from bench import atomic, digest, ready
from exposure_report import SEEDS
from generation_tasks import ALPHABET, TEMPERATURES, assess, tasks
from long_context import HERE, TOKENIZER, load

IDS = TOKENIZER.encode(ALPHABET)


def complete(model, prompt, temperature, seed):
    # ATCG-FM reserves space for generated tokens inside max_seq_len. The
    # 64th input (including BOS) can still predict one more symbol directly.
    count = 5 if len(prompt) == 1 else 63 - len(prompt)
    result = generate(
        model,
        TOKENIZER,
        prompt,
        max_new_tokens=count,
        temperature=temperature,
        seed=seed,
        memory_mode="adaptive",
        allowed_token_ids=IDS,
    )
    text = TOKENIZER.decode(list(result.generated_token_ids))
    if len(prompt) > 1:
        inputs = torch.tensor([result.token_ids])
        if inputs.shape != (1, 64) or len(text) != count:
            raise ValueError("truncated prefix")
        out = forward_independent_sequences(
            model,
            inputs,
            pad_id=TOKENIZER.pad_id,
            stateful_policy=StatefulInferencePolicy(memory_mode="adaptive"),
        )
        logits = out.logits[0, -1, IDS]
        if not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite final logits")
        text += ALPHABET[int(logits.argmax())]
    return text


def run(root, out, seed):
    ready("cpu")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("full", "mac"):
        model, path, meta = load(root, name, seed)
        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        meta.update(
            study="E000.13",
            code=[
                digest(HERE / f)
                for f in (
                    "generate_digits.py",
                    "generation_tasks.py",
                    "context_tasks.py",
                    "long_context.py",
                    "transfer.py",
                )
            ],
        )
        for task, prompts in tasks().items():
            for temp in TEMPERATURES:
                target = out / f"{name}-{seed}-{task}-{int(temp)}.json"
                metadata = {**meta, "task": task, "temperature": temp}
                if target.exists():
                    if json.loads(target.read_text())["metadata"] != metadata:
                        raise ValueError("conflicting output")
                    continue
                rows = []
                for i, prompt in enumerate(prompts):
                    # Matched K/R prompts get the same sampling randomness.
                    draw = 13000 + (i // 2 if task == "finish" else i)
                    text = complete(model, prompt, temp, draw)
                    rows.append(
                        {
                            "prompt": prompt,
                            "completion": text,
                            "draw": draw,
                            **assess(task, prompt, text),
                        }
                    )
                torch.testing.assert_close(initial, model.state_dict(), atol=0, rtol=0)
                if digest(path) != meta["checkpoint"]:
                    raise ValueError("checkpoint changed")
                atomic(target, {"metadata": metadata, "rows": rows})
                print(name, seed, task, temp, sum(r["valid"] for r in rows), len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--root", type=Path, default=Path("runs/E00010"))
    p.add_argument("--out", type=Path, default=Path("runs/E00013"))
    args = p.parse_args()
    for seed in SEEDS if args.seed is None else (args.seed,):
        run(args.root, args.out, seed)
