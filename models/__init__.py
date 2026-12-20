"""Model construction utilities for DualSTUNet-Fuse."""

from .unet3d import build_unet3d

__all__ = ["build_model"]


def build_model(cfg):
    """Build the segmentation model from its configuration."""
    name = cfg["name"].lower()

    if name == "unet3d":
        return build_unet3d(cfg)

    raise ValueError(f"Unknown model name: {cfg['name']}")
