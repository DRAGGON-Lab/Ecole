"""Permit only the inspected pre-selective driver for unchanged legacy tasks."""

import hashlib
import json

BEFORE = "64fa939efb26374b4a481dcbccea9f7e6f80ae6fc2b1e9c451272bc352e62ef2"
AFTER = "78777a420830ea2d786231a5541113204cfc517d3ef45ace76a01930079d2d6c"


def compatible(spec, recorded):
    if spec["task"] not in ("random", "local", "recall") or spec["code"][0] != AFTER:
        return False
    original = {**spec, "code": [BEFORE, *spec["code"][1:]]}
    return hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == recorded
