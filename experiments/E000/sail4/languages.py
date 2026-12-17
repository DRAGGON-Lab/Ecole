"""Four closed symbolic processes. An increment is an offset modulo four."""

import hashlib
import json
import math
from functools import cache
from pathlib import Path

SPEC = json.loads(Path(__file__).with_name("v1.json").read_text())
ALPHABET = SPEC["alphabet"]
LANGUAGES = SPEC["languages"]
DOCS = SPEC["documents"]


def stream(*parts):
    domain = "/".join(map(str, ("4SAIL", SPEC["version"], DOCS["seed"], *parts)))
    return hashlib.shake_256(domain.encode("ascii"))


def length(split, index):
    """Two antithetic pairs per block. Share the schedule across all conditions."""
    if split not in ("train", "validation", "test") or index < 0:
        raise ValueError("invalid document position")
    block, slot = divmod(index, 4)
    data = stream("length", split, block).digest(4)
    a = 1 + int.from_bytes(data[:2], "little") % DOCS["maximum_deviation"]
    b = 1 + int.from_bytes(data[2:4], "little") % DOCS["maximum_deviation"]
    offsets = [a, -a, b, -b]
    # Order the four slots by a deterministic permutation.
    order = sorted(range(4), key=lambda j: stream("order", split, block, j).digest(8))
    return DOCS["mean_length"] + offsets[order[slot]]


def sample(language, topology, split, index):
    """Generate a document without reading external text or maintaining shared RNG state."""
    if topology not in DOCS["topologies"] or language not in LANGUAGES:
        raise ValueError("unknown 4SAIL process")
    size = length(split, index)
    rule = LANGUAGES[language]
    lag = rule["lag"]
    domain = (topology, language, split, index)
    if not lag:
        return "".join(ALPHABET[x & 3] for x in stream(*domain).digest(size))
    circular = topology == "circular"
    # Each residue class is one independent path, or one orbit of +lag on a ring.
    chains = math.gcd(lag, size) if circular else lag
    result = bytearray(size)
    alphabet = ALPHABET.encode("ascii")
    modes = rule["increments"]
    for start in range(chains):
        steps = size // chains if circular else (size - 1 - start) // lag
        attempt = 0
        while True:
            raw = stream(*domain, start, attempt).digest(steps + 1)
            value = initial = raw[0] & 3
            mode = first_mode = (raw[0] >> 2) % len(modes)
            pos = start
            result[pos] = alphabet[value]
            for b in raw[1:]:
                value = (value + modes[mode][b & 3]) % 4
                if len(modes) > 1 and (b >> 2) % rule["switch_denominator"] == 0:
                    mode = 1 - mode
                pos = (pos + lag) % size
                if pos != start:
                    result[pos] = alphabet[value]
            # Conditioning on every component closing gives a rotation-invariant law.
            if not circular or (value, mode) == (initial, first_mode):
                break
            attempt += 1
    return result.decode("ascii")


def _product(a, b):
    return [
        [sum(x * y for x, y in zip(row, col, strict=True)) for col in zip(*b, strict=True)]
        for row in a
    ]


@cache
def _trace_power(language, n):
    """Normalization of a closed walk of n transitions, including hidden states."""
    spec = LANGUAGES[language]
    modes = spec["increments"]
    flip = 1 / spec["switch_denominator"] if len(modes) > 1 else 0
    states = [(x, m) for m in range(len(modes)) for x in range(4)]
    matrix = [
        [
            sum((x + d) % 4 == y for d in modes[m]) / 4 * (flip if m != k else 1 - flip)
            for y, k in states
        ]
        for x, m in states
    ]
    result = [[int(x == y) for y in states] for x in states]
    while n:
        if n & 1:
            result = _product(result, matrix)
        matrix = _product(matrix, matrix)
        n //= 2
    return sum(row[i] for i, row in enumerate(result))


def _switch_bits(deltas, circular, rule):
    """Marginalize the unobserved switch path, rescaling to prevent underflow."""
    flip = 1 / rule["switch_denominator"]
    keep = 1 - flip
    emissions = [
        [sum(v % 4 == d for v in mode) / 4 for d in range(4)] for mode in rule["increments"]
    ]
    a, b, c, d = 1.0, 0.0, 0.0, 1.0
    bits = 0.0
    for delta in deltas:
        p, q = emissions[0][delta], emissions[1][delta]
        a, b, c, d = (
            a * p * keep + b * q * flip,
            a * p * flip + b * q * keep,
            c * p * keep + d * q * flip,
            c * p * flip + d * q * keep,
        )
        scale = a + b + c + d
        if scale == 0:
            raise ValueError("impossible hidden sequence")
        bits -= math.log2(scale)
        a, b, c, d = a / scale, b / scale, c / scale, d / scale
    return bits - math.log2(a + d if circular else (a + b + c + d) / 8)


def oracle_bits(language, topology, doc):
    """Total surprisal of an observed ordered string under the document law."""
    if not doc or set(doc) - set(ALPHABET) or topology not in DOCS["topologies"]:
        raise ValueError("invalid 4SAIL document")
    rule = LANGUAGES[language]
    n = len(doc)
    lag = rule["lag"]
    if not lag:
        return 2 * n
    circular = topology == "circular"
    edges = n if circular else max(0, n - lag)
    deltas = [(ord(doc[(i + lag) % n]) - ord(doc[i])) % 4 for i in range(edges)]
    if len(rule["increments"]) > 1:
        bits = _switch_bits(deltas, circular, rule)
    else:
        counts = rule["increments"][0]
        weights = [counts.count(i) / 4 for i in range(4)]
        if any(weights[d] == 0 for d in deltas):
            raise ValueError("forbidden transition")
        bits = sum(-math.log2(w) * deltas.count(i) for i, w in enumerate(weights) if w)
        if not circular:
            bits += 2 * min(n, lag)
    if circular:
        chains = math.gcd(n, lag)
        bits += chains * math.log2(_trace_power(language, n // chains))
    return bits
