"""3D Multi-Scale Convolutional Attention (MSCA) — SegNeXt / MedNeXt residual.

References:
  Guo et al., SegNeXt: Rethinking Convolutional Attention Design for Semantic
    Segmentation, NeurIPS 2022 (MSCA block).
  Roy et al., MedNeXt, MICCAI 2023 (GRN inverted bottleneck companion).

Stages wrap a DualPath encoder as an identity-friendly residual so warm-start
from the baseline DualPath checkpoint preserves ~baseline Dice at init.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .mednext3d import MedNeXtBlock3D


class StripConv3D(nn.Module):
    """Factorized multi-scale strip depthwise convs (3D SegNeXt MSCA)."""

    def __init__(self, channels: int, scales: tuple[int, ...] = (7, 11, 21)):
        super().__init__()
        self.branches = nn.ModuleList()
        for k in scales:
            kz = 3 if k >= 7 else 1
            self.branches.append(
                nn.Sequential(
                    nn.Conv3d(
                        channels,
                        channels,
                        kernel_size=(k, 1, 1),
                        padding=(k // 2, 0, 0),
                        groups=channels,
                        bias=False,
                    ),
                    nn.Conv3d(
                        channels,
                        channels,
                        kernel_size=(1, k, 1),
                        padding=(0, k // 2, 0),
                        groups=channels,
                        bias=False,
                    ),
                    nn.Conv3d(
                        channels,
                        channels,
                        kernel_size=(1, 1, kz),
                        padding=(0, 0, kz // 2),
                        groups=channels,
                        bias=False,
                    ),
                )
            )
        self.pw = nn.Conv3d(channels, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = 0.0
        for branch in self.branches:
            attn = attn + branch(x)
        return x * torch.sigmoid(self.pw(attn))


class MSCABlock3D(nn.Module):
    def __init__(self, channels: int, exp_r: int = 2):
        super().__init__()
        hidden = max(channels * exp_r, channels + 8)
        self.norm1 = nn.InstanceNorm3d(channels)
        self.msca = StripConv3D(channels)
        self.norm2 = nn.InstanceNorm3d(channels)
        self.ffn = nn.Sequential(
            nn.Conv3d(channels, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv3d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.msca(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class ResidualMSCAStage3D(nn.Module):
    """dual(x) + scale * refine(dual(x)); scale≈0 => DualPath identity at init."""

    def __init__(
        self,
        dual: nn.Module,
        channels: int,
        num_msca: int = 2,
        use_mednext: bool = True,
        scale_init: float = 0.02,
    ):
        super().__init__()
        self.dual = dual
        blocks: list[nn.Module] = [MSCABlock3D(channels) for _ in range(num_msca)]
        if use_mednext:
            blocks.append(MedNeXtBlock3D(channels, exp_r=2))
        self.refine = nn.Sequential(*blocks)
        init = max(min(float(scale_init), 0.99), 1e-4)
        logit = torch.log(torch.tensor(init / (1.0 - init)))
        self.scale = nn.Parameter(logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dual(x)
        # Constrain residual gain so warm DualPath cannot be destroyed.
        s = torch.sigmoid(self.scale)  # (0,1)
        return h + s * self.refine(h)


class ResidualMSCABottleneck3D(nn.Module):
    def __init__(self, base: nn.Module, channels: int, num_blocks: int = 2, scale_init: float = 0.02):
        super().__init__()
        self.base = base
        self.refine = nn.Sequential(
            *[MSCABlock3D(channels, exp_r=2) for _ in range(num_blocks)],
            MedNeXtBlock3D(channels, exp_r=2),
        )
        # Store inverse-sigmoid of desired init so sigmoid(scale) ≈ scale_init.
        init = max(min(float(scale_init), 0.99), 1e-4)
        logit = torch.log(torch.tensor(init / (1.0 - init)))
        self.scale = nn.Parameter(logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.base(x)
        s = torch.sigmoid(self.scale)
        return h + s * self.refine(h)


# Back-compat aliases
HybridMSCAStage3D = ResidualMSCAStage3D
MSCABottleneck3D = ResidualMSCABottleneck3D
