"""Allow only reviewed earlier driver digests for unchanged runs."""

import hashlib
import json

BEFORE = "64fa939efb26374b4a481dcbccea9f7e6f80ae6fc2b1e9c451272bc352e62ef2"
SELECTIVE = "78777a420830ea2d786231a5541113204cfc517d3ef45ace76a01930079d2d6c"

PILOT = "81c31276a65e649626484c4603f8eb553b580a154baf35e49653f8eb9946fd72"
AFTER = "5b225dd6f611630e22068d39bebeb353d10114708a022b67045284ed44ea3009"


def compatible(spec, recorded):
    if "study" in spec or spec["code"][0] != AFTER:
        return False
    allowed = [PILOT]
    if "answer_weight" not in spec:
        allowed.append(SELECTIVE)
    if spec["task"] in ("random", "local", "recall"):
        allowed.append(BEFORE)
    for driver in allowed:
        original = {**spec, "code": [driver, *spec["code"][1:]]}
        if hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == recorded:
            return True
    return False
