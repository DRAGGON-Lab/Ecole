"""Allow only reviewed earlier driver digests for unchanged runs."""

import hashlib
import json

BEFORE = "64fa939efb26374b4a481dcbccea9f7e6f80ae6fc2b1e9c451272bc352e62ef2"
SELECTIVE = "78777a420830ea2d786231a5541113204cfc517d3ef45ace76a01930079d2d6c"

PILOT = "81c31276a65e649626484c4603f8eb553b580a154baf35e49653f8eb9946fd72"
CONTINUATION = "5b225dd6f611630e22068d39bebeb353d10114708a022b67045284ed44ea3009"


AFTER = "7305d80e913e0504bb49cc23b93fc37e0ae197b9fc8d1cc7074f237b44eba762"


def compatible(spec, recorded):
    if spec["code"][0] != AFTER:
        return False
    if "study" in spec:
        if spec["study"] != "E000.10" or spec["code"][-1] != (
            "d9e75ba9457951e363a90ac36f6297a9faf82c6774cd66959c4c9958466415ab"
        ):
            return False
        previous = [
            CONTINUATION,
            *spec["code"][1:-1],
            "581781c0cd7d996e69bfc7c1c1f7ca0e7715ecf3e906bf7d5685ecd8a3e74f65",
        ]
        original = {**spec, "code": previous}
        return hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == recorded
    allowed = [PILOT, CONTINUATION]
    if "answer_weight" not in spec:
        allowed.append(SELECTIVE)
    if spec["task"] in ("random", "local", "recall"):
        allowed.append(BEFORE)
    for driver in allowed:
        original = {**spec, "code": [driver, *spec["code"][1:]]}
        if hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == recorded:
            return True
    return False
