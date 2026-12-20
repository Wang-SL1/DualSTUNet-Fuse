"""3D encoder-decoder architecture for left atrial segmentation.

The task-specific branch uses DualPath encoding with optional
HDUX residual enhancement at intermediate and deep stages.

DualSTUNet-Fuse combines this branch with STU-Net-S through
adaptive probability-level fusion.

Additional architecture options are retained for compatibility
with earlier experimental configurations.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules.hdux3d import HDUXBottleneck3D, HDUXStage3D


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_res_units: int = 2, norm: str = "INSTANCE"):
        super().__init__()
        norm_layer = nn.InstanceNorm3d if norm.upper() == "INSTANCE" else nn.BatchNorm3d
        layers: list[nn.Module] = []
        ch = in_ch
        for _ in range(num_res_units):
            layers.extend(
                [
                    nn.Conv3d(ch, out_ch, kernel_size=3, padding=1, bias=False),
                    norm_layer(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    norm_layer(out_ch),
                    nn.ReLU(inplace=True),
                ]
            )
            ch = out_ch
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DualPathEncoderStage(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, num_res_units: int, norm: str):
        super().__init__()
        self.conv_path = ConvBlock3D(in_ch, out_ch, num_res_units=num_res_units, norm=norm)
        self.global_path = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(out_ch, out_ch, 1, bias=False),
            nn.GroupNorm(1, out_ch),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Conv3d(out_ch * 2, out_ch, 1, bias=False),
            nn.InstanceNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_feat = self.conv_path(x)
        g = self.global_path(local_feat)
        global_feat = local_feat + g.expand_as(local_feat)
        return self.fusion(torch.cat([local_feat, global_feat], dim=1))


class UpBlock3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, norm: str = "INSTANCE"):
        super().__init__()
        norm_layer = nn.InstanceNorm3d if norm.upper() == "INSTANCE" else nn.BatchNorm3d
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv3d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            norm_layer(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-3:] != skip.shape[-3:]:
            x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ImprovedUNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        channels: list[int] | tuple[int, ...] = (16, 32, 64, 128, 256),
        num_res_units: int = 2,
        norm: str = "INSTANCE",
        use_amrux_encoder: bool = False,
        use_pretrained_fusion: bool = False,
        aux_backbone: str = "swin",
        mednet_path: str | Path | None = None,
        swin_path: str | Path | None = None,
        freeze_aux: bool = True,
        amrux_lite: bool = False,
        amrux_scale_init: float = 0.05,
        use_msca_extra: bool = False,
        use_emcad_decoder: bool = False,
        use_cascade_refine: bool = False,
        cascade_mid: int = 20,
        deep_supervision: bool = False,
        bcsa_pyramid_levels: int = 3,
        roi_size: int = 96,
        swin_half_res: bool = True,
        use_dual_head_mix: bool = False,
        use_dynunet_mix: bool = False,
        dynunet_ckpt: str | Path | None = None,
    ):
        super().__init__()
        ch = list(channels)
        self.use_amrux_encoder = use_amrux_encoder
        self.use_pretrained_fusion = use_pretrained_fusion
        self.use_cascade_refine = use_cascade_refine
        self.use_flip_tta = False
        self.deep_supervision = deep_supervision
        self.out_channels = out_channels
        self.aux_backbone = aux_backbone
        use_dual_head_mix = bool(use_dual_head_mix)
        self.use_dynunet_mix = bool(use_dynunet_mix)

        # Load optional components only when explicitly enabled.
        if use_emcad_decoder:
            from .modules.emcad3d import EMCADBottleneckRefine3D, EMCADDecoderStage3D

        if use_cascade_refine:
            from .modules.cascade_refine3d import CascadedRefine3D

        if use_pretrained_fusion:
            from .modules.bcsa_fusion3d import BCSAFusion3D

            if aux_backbone.lower() in {"swin", "swinunetr", "swin_small"}:
                from .modules.swin_aux import SwinAuxEncoder3D
            else:
                from .modules.medicalnet_aux import MedicalNetAuxEncoder3D

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, ch[0], kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(ch[0]),
            nn.ReLU(inplace=True),
        )

        encoders: list[nn.Module] = []
        for i in range(len(ch) - 1):
            dual = DualPathEncoderStage(ch[i], ch[i + 1], num_res_units=num_res_units, norm=norm)
            wrap = use_amrux_encoder and ((i >= 3) if amrux_lite else (i >= 1))
            if wrap:
                encoders.append(
                    HDUXStage3D(
                        dual,
                        channels=ch[i + 1],
                        num_blocks=2 if i >= 2 else 1,
                        exp_r=2,
                        scale_init=amrux_scale_init,
                        use_msca=bool(use_msca_extra),
                    )
                )
            else:
                encoders.append(dual)
        self.encoders = nn.ModuleList(encoders)

        base_bot = ConvBlock3D(ch[-1], ch[-1], num_res_units=num_res_units, norm=norm)
        if use_amrux_encoder:
            bot = HDUXBottleneck3D(
                base_bot,
                channels=ch[-1],
                num_blocks=2,
                exp_r=2,
                scale_init=amrux_scale_init,
                use_msca=bool(use_msca_extra),
            )
        else:
            bot = base_bot
        if use_emcad_decoder:
            self.bottleneck = nn.Sequential(bot, EMCADBottleneckRefine3D(ch[-1], expansion_factor=2))
        else:
            self.bottleneck = bot

        self.aux_half_res = False
        if use_pretrained_fusion:
            if aux_backbone.lower() in {"swin", "swinunetr", "swin_small"}:
                path = swin_path or "pretrained/swin_small/pytorch_model.bin"
                # SwinUNETR requires spatial dims ÷ 32. Half-res 48 is invalid,
                # so construct at 64 (padded) when swin_half_res else full roi.
                swin_roi = 64 if swin_half_res else int(roi_size)
                self.aux_encoder = SwinAuxEncoder3D(
                    pretrained_path=path,
                    freeze_backbone=freeze_aux,
                    out_channels=ch,
                    feature_size=24,
                    roi_size=swin_roi,
                    # checkpointing hurts throughput on small 64^3 half-res crops
                    use_checkpoint=False,
                )
                # Use half-resolution features for the optional auxiliary branch.
                self.aux_half_res = bool(swin_half_res)
            else:
                path = mednet_path or "pretrained/resnet_10_23dataset.pth"
                self.aux_encoder = MedicalNetAuxEncoder3D(
                    pretrained_path=path,
                    freeze_backbone=freeze_aux,
                    out_channels=ch,
                )
                self.aux_half_res = True
            self.backbone = self.aux_encoder
            self.fusion = BCSAFusion3D(ch, heavy=True, pyramid_levels=bcsa_pyramid_levels)
        else:
            self.aux_encoder = None
            self.backbone = None
            self.fusion = None

        # legacy alias used by older train scripts / logs
        self.mednet = self.aux_encoder

        self.decoders = nn.ModuleList()
        rev = list(reversed(ch))
        for i in range(len(rev) - 1):
            if use_emcad_decoder and i < 2:
                self.decoders.append(
                    EMCADDecoderStage3D(rev[i], rev[i + 1], rev[i + 1], expansion_factor=2)
                )
            else:
                self.decoders.append(UpBlock3D(rev[i], rev[i + 1], rev[i + 1], norm=norm))

        self.head = nn.Conv3d(ch[0], out_channels, kernel_size=1)
        # Dual-head mix: second deep-to-logits path (UNETR++/MoE-style) for Full.
        self.dual_head_mix = bool(use_dual_head_mix)
        if self.dual_head_mix:
            # Progressive 2× upsample ×4 from bottleneck (robust to non-96 crops).
            self.head_b = nn.Sequential(
                nn.Conv3d(ch[-1], ch[2], 1, bias=False),
                nn.InstanceNorm3d(ch[2]),
                nn.GELU(),
                nn.ConvTranspose3d(ch[2], ch[1], 2, stride=2),
                nn.InstanceNorm3d(ch[1]),
                nn.GELU(),
                nn.ConvTranspose3d(ch[1], ch[0], 2, stride=2),
                nn.InstanceNorm3d(ch[0]),
                nn.GELU(),
                nn.ConvTranspose3d(ch[0], ch[0], 2, stride=2),
                nn.GELU(),
                nn.ConvTranspose3d(ch[0], out_channels, 2, stride=2),
            )
            self.head_gate = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Conv3d(ch[0], ch[0] // 4, 1),
                nn.GELU(),
                nn.Conv3d(ch[0] // 4, 1, 1),
                nn.Sigmoid(),
            )
            # Identity start: primary head only; residual alt head learns from zero.
            nn.init.zeros_(self.head_b[-1].weight)
            if self.head_b[-1].bias is not None:
                nn.init.zeros_(self.head_b[-1].bias)
            nn.init.constant_(self.head_gate[-2].bias, 4.0)
        else:
            self.head_b = None
            self.head_gate = None
        self.refine = (
            CascadedRefine3D(in_img=in_channels, n_class=out_channels, mid=cascade_mid)
            if use_cascade_refine
            else None
        )
        self.dynunet = None
        self.dyn_alpha = None
        if self.use_dynunet_mix:
            from .dynunet import build_dynunet

            self.dynunet = build_dynunet(
                {
                    "in_channels": in_channels,
                    "out_channels": out_channels,
                    "deep_supervision": False,
                    "res_block": True,
                }
            )
            if dynunet_ckpt and Path(dynunet_ckpt).is_file():
                sd = torch.load(str(dynunet_ckpt), map_location="cpu")
                miss, unexp = self.dynunet.load_state_dict(sd, strict=False)
                print(
                    f"[DynUNetMix] loaded {Path(dynunet_ckpt).name}: "
                    f"miss={len(miss)} unexp={len(unexp)}",
                    flush=True,
                )
            for p in self.dynunet.parameters():
                p.requires_grad = False
            # residual mix gain in (0, 0.35); start near 0.08
            init = 0.08 / 0.35
            logit = torch.log(torch.tensor(init / (1.0 - init)))
            self.dyn_alpha = nn.Parameter(logit)
        if self.deep_supervision:
            self.aux_heads = nn.ModuleList(
                [nn.Conv3d(rev[i + 1], out_channels, kernel_size=1) for i in range(min(3, len(self.decoders)))]
            )
        else:
            self.aux_heads = nn.ModuleList()

    def _forward_single(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor | list[torch.Tensor]]:
        aux_feats = None
        if self.aux_encoder is not None:
            x_aux = F.avg_pool3d(x, kernel_size=2, stride=2) if self.aux_half_res else x
            aux_feats = self.aux_encoder(x_aux)

        skips: list[torch.Tensor] = []
        h = self.stem(x)
        skips.append(h)
        for enc in self.encoders:
            h = F.max_pool3d(h, kernel_size=2, stride=2)
            h = enc(h)
            skips.append(h)
        skips[-1] = self.bottleneck(skips[-1])

        feats = self.fusion(skips, aux_feats) if self.fusion is not None else skips
        h = feats[-1]
        decoder_feats: list[torch.Tensor] = []
        for dec, skip in zip(self.decoders, reversed(feats[:-1])):
            h = dec(h, skip)
            decoder_feats.append(h)

        main = self.head(h)
        if self.dual_head_mix and self.head_b is not None:
            deep = feats[-1]
            alt = self.head_b(deep)
            if alt.shape[-3:] != main.shape[-3:]:
                alt = F.interpolate(alt, size=main.shape[-3:], mode="trilinear", align_corners=False)
            g = self.head_gate(h)
            main = g * main + (1.0 - g) * alt
        coarse = main
        if self.refine is not None:
            main = self.refine(x, main)
        if self.dynunet is not None and self.dyn_alpha is not None:
            with torch.set_grad_enabled(self.training and self.dyn_alpha.requires_grad):
                # DynUNet may see the same crop; keep frozen, mix logits only.
                dyn_logits = self.dynunet(x)
                if dyn_logits.shape[-3:] != main.shape[-3:]:
                    dyn_logits = F.interpolate(
                        dyn_logits, size=main.shape[-3:], mode="trilinear", align_corners=False
                    )
            alpha = torch.sigmoid(self.dyn_alpha) * 0.35
            main = (1.0 - alpha) * main + alpha * dyn_logits

        if self.training and self.deep_supervision and self.aux_heads:
            aux_outs: list[torch.Tensor] = [coarse]
            feats_d = decoder_feats[:-1] if len(decoder_feats) > 1 else decoder_feats
            for head, feat in zip(self.aux_heads, feats_d[-len(self.aux_heads) :]):
                aux = head(feat)
                if aux.shape[-3:] != main.shape[-3:]:
                    aux = F.interpolate(aux, size=main.shape[-3:], mode="trilinear", align_corners=False)
                aux_outs.append(aux)
            return {"main": main, "aux": aux_outs}
        return main

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor | list[torch.Tensor]]:
        if (not self.training) and self.use_flip_tta:
            outs = []
            for dims in ((), (2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)):
                xin = torch.flip(x, dims=dims) if dims else x
                y = self._forward_single(xin)
                y = y["main"] if isinstance(y, dict) else y
                if dims:
                    y = torch.flip(y, dims=dims)
                outs.append(y)
            return torch.mean(torch.stack(outs, dim=0), dim=0)
        return self._forward_single(x)


def build_transunet3d(cfg: dict):
    use_amrux = bool(cfg.get("use_amrux_encoder", False))
    # Configuration switches for pretrained model branches.
    #   use_stunet_fusion  -> STU-Net TotalSegmentator pretrained (primary path)
    #   use_swin_fusion / use_mednet_fusion -> legacy DualPath aux fusion
    use_stunet = bool(cfg.get("use_stunet_fusion", False) or cfg.get("use_stunet_primary", False))
    use_fusion = bool(cfg.get("use_swin_fusion", False) or cfg.get("use_mednet_fusion", False))

    if use_stunet and not use_amrux:
        # Construct the standalone STU-Net branch.
        from .stunet_la import build_stunet_la

        return build_stunet_la(cfg)

    if use_stunet and use_amrux:
        # Combine DualPath-HDUX and STU-Net via gated probability fusion.
        from .stunet_la import DualSTUNetFuse3D, build_stunet_la

        dual_cfg = dict(cfg)
        dual_cfg["use_stunet_fusion"] = False
        dual_cfg["use_stunet_primary"] = False
        # Dual tower keeps optional MedNet/Swin off unless explicitly set
        dual = build_transunet3d(dual_cfg)
        stu = build_stunet_la(cfg)
        return DualSTUNetFuse3D(
            dual=dual,
            stunet=stu,
            init_stu_weight=float(cfg.get("stu_init_weight", 0.45)),
            freeze_stu=bool(cfg.get("freeze_stunet", False)),
            use_cascade_refine=bool(cfg.get("use_cascade_refine", False)),
            cascade_mid=int(cfg.get("cascade_mid", 32)),
        )

    if use_fusion and bool(cfg.get("mednet_primary", False)):
        from .modules.mednet50_unet import MedNet50UNet3D

        return MedNet50UNet3D(
            in_channels=cfg["in_channels"],
            out_channels=cfg["out_channels"],
            channels=cfg.get("channels", [16, 32, 64, 128, 256]),
            mednet_path=cfg.get("mednet_path", "pretrained/resnet_50_23dataset.pth"),
            freeze_early=bool(cfg.get("freeze_mednet", True)),
            use_amrux=use_amrux,
            use_emcad=bool(cfg.get("use_emcad_decoder", True)),
            deep_supervision=bool(cfg.get("deep_supervision", True)),
        )

    aux_backbone = str(cfg.get("aux_backbone", "swin")).lower()
    if cfg.get("use_mednet_fusion") and not cfg.get("use_swin_fusion"):
        # Pure legacy ablation that requested MedicalNet.
        if "aux_backbone" not in cfg:
            aux_backbone = "mednet"

    # Configure HDUX enhancement at intermediate and deep stages.
    amrux_lite = bool(cfg.get("amrux_lite", False))
    use_emcad = bool(cfg.get("use_emcad_decoder", False))
    use_cascade = bool(cfg.get("use_cascade_refine", False))

    model = ImprovedUNet3D(
        in_channels=cfg["in_channels"],
        out_channels=cfg["out_channels"],
        channels=cfg.get("channels", [16, 32, 64, 128, 256]),
        num_res_units=cfg.get("num_res_units", 2),
        norm=cfg.get("norm", "INSTANCE"),
        use_amrux_encoder=use_amrux,
        use_pretrained_fusion=use_fusion,
        aux_backbone=aux_backbone,
        mednet_path=cfg.get("mednet_path", "pretrained/resnet_10_23dataset.pth"),
        swin_path=cfg.get("swin_path", "pretrained/swin_small/pytorch_model.bin"),
        freeze_aux=bool(cfg.get("freeze_mednet", cfg.get("freeze_aux", True))),
        amrux_lite=amrux_lite,
        amrux_scale_init=float(cfg.get("amrux_scale_init", 0.05)),
        use_msca_extra=bool(cfg.get("use_msca_encoder", False) or cfg.get("use_msca_extra", False)),
        use_emcad_decoder=use_emcad,
        use_cascade_refine=use_cascade,
        cascade_mid=int(cfg.get("cascade_mid", 20)),
        deep_supervision=bool(cfg.get("deep_supervision", False)),
        bcsa_pyramid_levels=int(cfg.get("bcsa_pyramid_levels", 3)),
        roi_size=int(cfg.get("roi_size", 96)),
        swin_half_res=bool(cfg.get("swin_half_res", True)),
        use_dual_head_mix=bool(cfg.get("use_dual_head_mix", False)),
        use_dynunet_mix=bool(cfg.get("use_dynunet_mix", False)),
        dynunet_ckpt=cfg.get("dynunet_ckpt"),
    )
    model.use_flip_tta = bool(cfg.get("use_flip_tta", False))
    return model
