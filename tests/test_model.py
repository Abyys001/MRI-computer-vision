"""Tests for U-Net model."""

import torch

from src.model import UNet2D


def test_unet_forward_shape():
    model = UNet2D(in_channels=1, num_classes=4, base_channels=32)
    x = torch.randn(2, 1, 128, 128)
    out = model(x)
    assert out.shape == (2, 4, 128, 128)
