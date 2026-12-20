"""Hybrid DualPath + AMR-UX / MedNeXt / MSCA residual enhancer (Innovation-1).

Keeps DualPath as the primary path and stacks:
  - anisotropic multi-receptive UX blocks (3D UX-Net lineage) — archive-compatible
  - optional SegNeXt MSCA + MedNeXt GRN residual (MICCAI 2023) with zero-init scale
so warm-start DualPath / archived HDUX Dice is preserved.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .amrux3d import MultiReceptiveUXBlock3D
from .msca3d import MSCABlock3D
from .mednext3d import MedNeXtBlock3D


class ZeroInitResidual(nn.Module):
    def __init__(self, module: nn.Module, scale_init: float = 0.0):
        super().__init__()
        self.module = module
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Skip module when scale≈0 so randomly-init MSCA/MedNeXt cannot produce
        # Inf/NaN that would pollute x via (0 * Inf) = NaN.
        if float(self.scale.detach()) == 0.0:
            return x
        return x + self.scale * self.module(x)


class HDUXStage3D(nn.Module):
    """DualPath primary + UX residual (+ optional MSCA/MedNeXt residual)."""

    def __init__(
        self,
        dual_path: nn.Module,
        channels: int,
        num_blocks: int = 1,
        exp_r: int = 2,
        scale_init: float = 0.05,
        use_msca: bool = True,
    ):
        super().__init__()
        self.dual = dual_path
        self.ux = ZeroInitResidual(
            nn.Sequential(
                *[MultiReceptiveUXBlock3D(channels, exp_r=exp_r) for _ in range(num_blocks)]
            ),
            scale_init=scale_init,
        )
        # Separate zero-init residual keeps archived UX weights identity-safe at load.
        self.msca = (
            ZeroInitResidual(
                nn.Sequential(
                    MSCABlock3D(channels, exp_r=2),
                    MedNeXtBlock3D(channels, exp_r=2),
                ),
                scale_init=0.0,
            )
            if use_msca
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ux(self.dual(x))
        if self.msca is not None:
            h = self.msca(h)
        return h


class HDUXBottleneck3D(nn.Module):
    def __init__(
        self,
        base: nn.Module,
        channels: int,
        num_blocks: int = 2,
        exp_r: int = 2,
        scale_init: float = 0.05,
        use_msca: bool = True,
    ):
        super().__init__()
        self.base = base
        self.ux = ZeroInitResidual(
            nn.Sequential(
                *[MultiReceptiveUXBlock3D(channels, exp_r=exp_r) for _ in range(num_blocks)]
            ),
            scale_init=scale_init,
        )
        self.msca = (
            ZeroInitResidual(
                nn.Sequential(
                    MSCABlock3D(channels, exp_r=2),
                    MedNeXtBlock3D(channels, exp_r=2),
                ),
                scale_init=0.0,
            )
            if use_msca
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ux(self.base(x))
        if self.msca is not None:
            h = self.msca(h)
        return h
