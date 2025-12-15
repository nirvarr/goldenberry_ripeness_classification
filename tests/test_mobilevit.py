from __future__ import annotations

import torch

from goldenberry.models.mobilevit_module import MobileViTModule


def test_mobilevit_forward_pass() -> None:
    module = MobileViTModule(backbone="mobilevit_s", num_classes=2, pretrained=False)
    dummy = torch.randn(2, 3, 64, 64)
    logits = module(dummy)
    assert logits.shape == (2, 2)
