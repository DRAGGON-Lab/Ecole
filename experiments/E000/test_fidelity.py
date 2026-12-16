"""Pin the historical variant, independently of any future paper-aligned preset."""

import torch
from fidelity import audit
from synbiotorch.models.titans.mac import mac_attention_mask


def test_historical_architecture():
    full, mac = audit()
    assert full["counts"] == [251904, 0]
    assert mac["counts"] == [251392, 67968]
    assert mac["expansion4"] == [334336, 134016]
    assert full["wider_control"] == [334848, 0]
    assert mac["prefix_max_error"] <= 1e-6
    assert mac["recurrence_max_error"] <= 1e-6


def test_visible_attention_edges():
    mask = mac_attention_mask(4, 32)
    for i, blocked in enumerate(mask[36:]):
        allowed = torch.where(~blocked)[0].tolist()
        assert allowed == [*range(4), *range(4, 5 + i), *range(36, 37 + i)]
