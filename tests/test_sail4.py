import itertools
import json
import math

import pytest

from experiments.E000.sail4.corpus import build, describe, rotation_key, verify
from experiments.E000.sail4.languages import (
    ALPHABET,
    LANGUAGES,
    length,
    oracle_bits,
    sample,
)


@pytest.mark.parametrize("topology", ["linear", "circular"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_normalized_document_law(language, topology):
    # A short ring stresses the trace normalization, including multiple lag orbits.
    for n in (1, 3, 4, 5):
        total = 0.0
        for letters in itertools.product(ALPHABET, repeat=n):
            try:
                bits = oracle_bits(language, topology, "".join(letters))
            except ValueError as exc:
                assert "forbidden" in str(exc)
                continue
            total += 2 ** (-bits)
        assert total == pytest.approx(1, abs=1e-10)


def test_semantics():
    assert oracle_bits("S01", "linear", "ABCD") == 8
    assert oracle_bits("S02", "linear", "AAB") == 5
    assert oracle_bits("S03", "linear", "A" * 129) == 257
    assert oracle_bits("S04", "linear", "AB") == 5
    with pytest.raises(ValueError, match="forbidden"):
        oracle_bits("S02", "circular", "AB")
    with pytest.raises(ValueError, match="invalid"):
        oracle_bits("S04", "linear", "X")
    for split in ("train", "validation", "test"):
        sizes = [length(split, i) for i in range(256)]
        assert min(sizes) >= 3584 and max(sizes) <= 4608
        assert len(set(sizes)) > 128
        for i in range(0, 256, 4):
            assert sum(sizes[i : i + 4]) == 4 * 4096


@pytest.mark.parametrize("language", LANGUAGES)
def test_circular_likelihood_and_rotation(language):
    text = sample(language, "circular", "train", 0)
    expected = oracle_bits(language, "circular", text)
    seen = set()
    describe([text], language, "circular", "train", seen)
    for i in (1, 127, 3211):
        other = text[i:] + text[:i]
        assert math.isclose(oracle_bits(language, "circular", other), expected)
        with pytest.raises(ValueError, match="rotated"):
            describe([other], language, "circular", "train", seen)
    for letters in itertools.product("AB", repeat=7):
        row = "".join(letters)
        assert rotation_key(row) == min(row[i:] + row[:i] for i in range(len(row)))


def test_releases(tmp_path):
    path, a = build(tmp_path, "nano", "linear")
    assert verify(path) == a
    with pytest.raises(FileExistsError):
        build(tmp_path, "nano", "linear")
    _, b = build(tmp_path, "micro", "linear")
    for key, item in a["files"].items():
        other = b["files"][key]
        if key.endswith("/train.txt"):
            assert item["documents"] == other["documents"][:4]
        else:
            assert item == other
    stats = [b["files"][f"{code}/train.txt"] for code in LANGUAGES]
    for item, oracle, near, far in zip(
        stats, (2, 1.5, 1.516, 1.573), (0, 0.5, 0, 0.25), (0, 0, 0.5, 0), strict=True
    ):
        assert item["oracle_bits_per_symbol"] == pytest.approx(oracle, abs=0.02)
        for lag, mi in (("1", near), ("128", far)):
            assert item["mutual_information_bits"][lag] == pytest.approx(mi, abs=0.02)
    (path / "manifest.json").write_text(json.dumps({**a, "fingerprint": "bad"}))
    with pytest.raises(ValueError, match="manifest"):
        verify(path)
    (path / "S02/train.txt").write_text("ABCD")
    with pytest.raises(ValueError, match="content"):
        verify(path)
