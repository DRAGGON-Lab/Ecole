"""Deterministic 4SAIL releases with exact replay and rotation checks."""

import hashlib
import json
import math
import tempfile
from pathlib import Path

from .languages import ALPHABET, DOCS, LANGUAGES, SPEC, length, oracle_bits, sample


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def rotation_key(text):
    """Lexicographically smallest rotation via two competing candidate starts."""
    n = len(text)
    doubled = text + text
    i, j, k = 0, 1, 0
    while i < n and j < n and k < n:
        a, b = doubled[i + k], doubled[j + k]
        if a == b:
            k += 1
            continue
        if a > b:
            i = max(i + k + 1, j + 1)
        else:
            j = max(j + k + 1, i + 1)
        k = 0
    first = min(i, j)
    return doubled[first : first + n]


def mutual_information(counts):
    total = sum(counts)
    left = [sum(counts[i : i + 4]) for i in range(0, 16, 4)]
    right = [sum(counts[i::4]) for i in range(4)]
    return sum(
        c / total * math.log2(c * total / (left[i // 4] * right[i % 4]))
        for i, c in enumerate(counts)
        if c
    )


def describe(rows, language, topology, split, seen):
    oracle = 0.0
    docs = []
    hist = {lag: [0] * 16 for lag in (1, 128)}
    for index, row in enumerate(rows):
        if len(row) != length(split, index):
            raise ValueError("unexpected document length")
        oracle += oracle_bits(language, topology, row)
        key = sha(rotation_key(row).encode())
        if key in seen:
            raise ValueError("duplicate or rotated document")
        seen.add(key)
        docs.append(
            {
                "id": f"{language}-{topology}-{split}-{index:06d}",
                "length": len(row),
                "sha256": sha(row.encode()),
                "rotation_sha256": key,
            }
        )
        raw = row.encode("ascii")
        for lag, counts in hist.items():
            tail = raw[lag:] + (raw[:lag] if topology == "circular" else b"")
            for a, b in zip(raw, tail):
                counts[(a - 65) * 4 + b - 65] += 1
    text = "".join(rows)
    return {
        "documents": docs,
        "symbols": len(text),
        "counts": {c: text.count(c) for c in ALPHABET},
        "oracle_bits_per_symbol": round(oracle / len(text), 8),
        "mutual_information_bits": {
            str(lag): round(mutual_information(counts), 8) for lag, counts in hist.items()
        },
    }


def render(root, scale, topology, *, write):
    sizes = {"train": SPEC["training_documents"][scale], **SPEC["evaluation_documents"]}
    manifest = {"specification": SPEC, "topology": topology, "scale": scale, "files": {}}
    seen = set()
    for language in LANGUAGES:
        for split, count in sizes.items():
            name = f"{language}/{split}.txt"
            path = root / name
            rows = [sample(language, topology, split, i) for i in range(count)]
            content = ("\n".join(rows) + "\n").encode("ascii")
            if write:
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(content)
            if path.read_bytes() != content:
                raise ValueError(f"unexpected content in {name}")
            stats = describe(rows, language, topology, split, seen)
            if stats["symbols"] != DOCS["mean_length"] * count:
                raise ValueError("invalid corpus volume")
            manifest["files"][name] = {"sha256": sha(content), **stats}
    manifest["fingerprint"] = sha(encode(manifest))
    if write:
        (root / "manifest.json").write_bytes(encode(manifest))
    return manifest


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("scale") not in SPEC["training_documents"]
        or manifest.get("topology") not in DOCS["topologies"]
    ):
        raise ValueError("invalid scale or topology")
    expected = render(root, manifest["scale"], manifest["topology"], write=False)
    if manifest != expected:
        raise ValueError("manifest mismatch")
    files = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file()}
    if files != set(expected["files"]) | {"manifest.json"}:
        raise ValueError("unexpected files in release")
    return expected


def build(root, scale, topology):
    if scale not in SPEC["training_documents"] or topology not in DOCS["topologies"]:
        raise ValueError("invalid scale or topology")
    target = root / f"{scale}-{topology}"
    if target.exists():
        raise FileExistsError(f"{target} exists. Use verify.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        manifest = render(stage, scale, topology, write=True)
        stage.rename(target)
    return target, manifest
