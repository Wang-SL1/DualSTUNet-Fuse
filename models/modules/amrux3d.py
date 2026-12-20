"""Anisotropic Multi-Receptive UX-NeXt encoder (AMR-UX).

Innovation-1 building blocks for sparse, thin-slice LA MRI.

References:
  - 3D UX-Net (MICCAI / MedIA lineage): large-kernel depthwise ConvNet
    modernizing hierarchical transformers for volumetric segmentation.
  - EfficientMedNeXt (MICCAI 2025): multi-receptive dilated convolutions.
  - ConvNeXt V2: Global Response Normalization (GRN).

Design for Dataset123_LA (often ~0.625x0.625x2.5 mm, FG ~0.5-1%):
  factorized anisotropic large kernels (wide in-plane, thin through-plane)
  + parallel dilated multi-receptive branches + local residual pathway
  + gated fusion so capacity stays near the dual-path baseline.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GRN3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=(-3, -2, -1), keepdim=True)
        nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class AnisoDW3D(nn.Module):
    """Factorized anisotropic depthwise convolution."""

    def __init__(
        self,
        channels: int,
        kernel_xy: int = 7,
        kernel_z: int = 3,
        dilation: int = 1,
    ):
        super().__init__()
        pad_xy = dilation * (kernel_xy // 2)
        pad_z = dilation * (kernel_z // 2)
        self.dw_xy = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kernel_xy, kernel_xy, 1),
            padding=(pad_xy, pad_xy, 0),
            dilation=(dilation, dilation, 1),
            groups=channels,
            bias=False,
        )
        self.dw_z = nn.Conv3d(
            channels,
            channels,
            kernel_size=(1, 1, kernel_z),
            padding=(0, 0, pad_z),
            dilation=(1, 1, dilation),
            groups=channels,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dw_z(self.dw_xy(x))


class MultiReceptiveUXBlock3D(nn.Module):
    """UX-style inverted block with multi-receptive anisotropic DW branches."""

    def __init__(self, channels: int, exp_r: int = 2):
        super().__init__()
        hidden = max(channels * exp_r, channels)
        self.norm1 = nn.InstanceNorm3d(channels)
        self.branches = nn.ModuleList(
            [
                AnisoDW3D(channels, kernel_xy=3, kernel_z=3, dilation=1),
                AnisoDW3D(channels, kernel_xy=5, kernel_z=3, dilation=1),
                AnisoDW3D(channels, kernel_xy=3, kernel_z=3, dilation=2),
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(channels * 3, channels, kernel_size=1, bias=False),
            nn.InstanceNorm3d(channels),
            nn.GELU(),
        )
        self.pw1 = nn.Conv3d(channels, hidden, kernel_size=1, bias=False)
        self.act = nn.GELU()
        self.grn = GRN3D(hidden)
        self.pw2 = nn.Conv3d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        scales = [branch(h) for branch in self.branches]
        h = self.fuse(torch.cat(scales, dim=1))
        h = self.act(self.pw1(h))
        h = self.grn(h)
        return x + self.pw2(h)


class LocalResidualConv3D(nn.Module):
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
            out = out + (identity if i == 0 else h)
            h = self.act(out)
        return h


class AMRUXStage3D(nn.Module):
    """Local residual + AMR-UX global branch + channel/spatial gated fusion."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_blocks: int = 2,
        exp_r: int = 2,
        num_local_units: int = 2,
    ):
        super().__init__()
        self.local = LocalResidualConv3D(in_ch, out_ch, num_units=num_local_units)
        self.ux = nn.Sequential(
            *[MultiReceptiveUXBlock3D(out_ch, exp_r=exp_r) for _ in range(num_blocks)]
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_ch * 2, out_ch // 2 if out_ch >= 2 else out_ch, 1, bias=False),
            nn.GELU(),
            nn.Conv3d(out_ch // 2 if out_ch >= 2 else out_ch, out_ch * 2, 1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv3d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid(),
        )
        self.refine = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local = self.local(x)
        global_feat = self.ux(local)
        cg = self.gate(torch.cat([local, global_feat], dim=1))
        c1, c2 = cg.chunk(2, dim=1)
        fused = local * c1 + global_feat * c2
        avg = torch.mean(fused, dim=1, keepdim=True)
        mx, _ = torch.max(fused, dim=1, keepdim=True)
        fused = fused * self.spatial_gate(torch.cat([avg, mx], dim=1))
        return self.refine(fused)


class AMRUXBottleneck3D(nn.Module):
    def __init__(self, channels: int, num_blocks: int = 3, exp_r: int = 2):
        super().__init__()
        self.local = LocalResidualConv3D(channels, channels, num_units=2)
        self.blocks = nn.Sequential(
            *[MultiReceptiveUXBlock3D(channels, exp_r=exp_r) for _ in range(num_blocks)]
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
