"""MedNeXt-style 3D blocks (MICCAI 2023) with anisotropic kernels for thin-slice MRI.

Reference: Roy et al., MedNeXt, MICCAI 2023 (https://github.com/MIC-DKFZ/MedNeXt).

For LA MRI (~610x610x54, sparse FG ~0.7%, spacing ~0.71x0.71x2.15), we use
anisotropic DW kernels (large in-plane, thin through-plane) and a hybrid
residual path so capacity stays within ~1.5x of the dual-path baseline UNet.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class AnisotropicDWConv3D(nn.Module):
    """Factorized anisotropic depthwise: large in-plane, thin through-plane."""

    def __init__(self, channels: int, kernel_xy: int = 7, kernel_z: int = 3):
        super().__init__()
        # LA volumes are (X,Y,Z) with thin Z last in MONAI tensors (C,X,Y,Z),
        # so Conv3d (D,H,W) ~= (X,Y,Z): large kernels on first two dims.
        self.dw_xy = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kernel_xy, kernel_xy, 1),
            padding=(kernel_xy // 2, kernel_xy // 2, 0),
            groups=channels,
            bias=False,
        )
        self.dw_z = nn.Conv3d(
            channels,
            channels,
            kernel_size=(1, 1, kernel_z),
            padding=(0, 0, kernel_z // 2),
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw_z(self.dw_xy(x))


class MedNeXtBlock3D(nn.Module):
    """Inverted-bottleneck MedNeXt block with GRN."""

    def __init__(
        self,
        channels: int,
        exp_r: int = 4,
        kernel_xy: int = 7,
        kernel_z: int = 3,
        do_res: bool = True,
    ):
        super().__init__()
        self.do_res = do_res
        hidden = channels * exp_r
        self.dw = AnisotropicDWConv3D(channels, kernel_xy=kernel_xy, kernel_z=kernel_z)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=channels)
        self.expand = nn.Conv3d(channels, hidden, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.grn_gamma = nn.Parameter(torch.zeros(1, hidden, 1, 1, 1))
        self.grn_beta = nn.Parameter(torch.zeros(1, hidden, 1, 1, 1))
        self.compress = nn.Conv3d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(self.dw(x))
        h = self.act(self.expand(h))
        gx = torch.norm(h, p=2, dim=(-3, -2, -1), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        h = self.grn_gamma * (h * nx) + self.grn_beta + h
        h = self.compress(h)
        return x + h if self.do_res else h


class LocalResidualConv3D(nn.Module):
    """Dense residual 3x3 path to retain baseline-grade local capacity."""

    def __init__(self, in_ch: int, out_ch: int, num_units: int = 2):
        super().__init__()
        units = []
        ch = in_ch
        for _ in range(num_units):
            units.append(
                nn.Sequential(
                    nn.Conv3d(ch, out_ch, 3, padding=1, bias=False),
                    nn.InstanceNorm3d(out_ch),
                    nn.GELU(),
                    nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
                    nn.InstanceNorm3d(out_ch),
                )
            )
            ch = out_ch
        self.units = nn.ModuleList(units)
        self.act = nn.GELU()
        self.skip = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        h = x
        for i, unit in enumerate(self.units):
            out = unit(h)
            if i == 0:
                out = out + identity
            else:
                out = out + h
            h = self.act(out)
        return h


class HybridMedNeXtStage3D(nn.Module):
    """Local residual CNN + MedNeXt global branch + gated fusion."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_blocks: int = 2,
        exp_r: int = 4,
        num_local_units: int = 2,
    ):
        super().__init__()
        self.local = LocalResidualConv3D(in_ch, out_ch, num_units=num_local_units)
        self.mednext = nn.Sequential(
            *[MedNeXtBlock3D(out_ch, exp_r=exp_r) for _ in range(num_blocks)]
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_ch * 2, out_ch, 1, bias=False),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch * 2, 1, bias=False),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        global_feat = self.mednext(local)
        g = self.gate(torch.cat([local, global_feat], dim=1))
        g1, g2 = g.chunk(2, dim=1)
        return self.refine(local * g1 + global_feat * g2)


class MedNeXtBottleneck3D(nn.Module):
    def __init__(self, channels: int, num_blocks: int = 3, exp_r: int = 4):
        super().__init__()
        self.local = LocalResidualConv3D(channels, channels, num_units=2)
        self.blocks = nn.Sequential(
            *[MedNeXtBlock3D(channels, exp_r=exp_r) for _ in range(num_blocks)]
        )
        self.mixer = nn.Sequential(
            nn.Conv3d(channels * 2, channels, 1, bias=False),
            nn.InstanceNorm3d(channels),
            nn.GELU(),
            nn.Conv3d(channels, channels, 3, padding=1, bias=False),
            nn.InstanceNorm3d(channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        global_feat = self.blocks(local)
        return self.mixer(torch.cat([local, global_feat], dim=1))
