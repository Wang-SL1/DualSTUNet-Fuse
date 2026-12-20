"""STU-Net adaptation and adaptive fusion for left atrial segmentation.

This module provides a binary segmentation interface for STU-Net
and supports probability-level fusion with the task-specific branch.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def _extract_state_dict(blob) -> dict:
    if not isinstance(blob, dict):
        return blob
    for k in ("network_weights", "state_dict", "model_state_dict", "model"):
        if k in blob and isinstance(blob[k], dict):
            blob = blob[k]
            break
    if any(str(k).startswith("module.") for k in blob):
        blob = {k.replace("module.", "", 1): v for k, v in blob.items()}
    return blob


# TotalSegmentator v2 indices used for binary LA head warm-start.
_TS_HEART = 51
_TS_PULM_VEIN = 53
_TS_LAA = 61  # atrial_appendage_left


def _transfer_binary_seg_heads(model: nn.Module, sd_105: dict) -> int:
    """Init 2-class heads from TotalSeg heart / PV / LAA channels."""
    n = 0
    for i in range(5):
        wk, bk = f"seg_outputs.{i}.weight", f"seg_outputs.{i}.bias"
        if wk not in sd_105 or bk not in sd_105:
            continue
        w105, b105 = sd_105[wk], sd_105[bk]
        if w105.ndim != 5 or w105.shape[0] < 62:
            continue
        fg_w = 0.55 * w105[_TS_HEART] + 0.25 * w105[_TS_PULM_VEIN] + 0.20 * w105[_TS_LAA]
        fg_b = 0.55 * b105[_TS_HEART] + 0.25 * b105[_TS_PULM_VEIN] + 0.20 * b105[_TS_LAA]
        mask = torch.ones(w105.shape[0], dtype=torch.bool, device=w105.device)
        mask[[_TS_HEART, _TS_PULM_VEIN, _TS_LAA]] = False
        bg_w = w105[mask].mean(dim=0)
        bg_b = b105[mask].mean()
        with torch.no_grad():
            model.seg_outputs[i].weight[0].copy_(bg_w)
            model.seg_outputs[i].weight[1].copy_(fg_w)
            model.seg_outputs[i].bias[0].copy_(bg_b)
            model.seg_outputs[i].bias[1].copy_(fg_b)
        n += 1
    return n


def _load_stunet(
    variant: str = "S",
    num_classes: int = 2,
    ckpt: str | Path | None = None,
    transfer_organ_head: bool = True,
):
    import medim

    v = str(variant).upper()
    if v in {"L", "LARGE", "STU-NET-L"}:
        name = "STU-Net-L"
    elif v in {"B", "BASE", "STU-NET-B"}:
        name = "STU-Net-B"
    else:
        name = "STU-Net-S"
    model = medim.create_model(name, num_classes=num_classes)
    if ckpt and Path(ckpt).is_file():
        raw = torch.load(str(ckpt), map_location="cpu")
        sd = _extract_state_dict(raw)
        tgt = model.state_dict()
        filtered = {
            k: v
            for k, v in sd.items()
            if k in tgt and tuple(tgt[k].shape) == tuple(v.shape)
        }
        miss_shapes = [k for k in sd if k in tgt and k not in filtered]
        missing, unexpected = model.load_state_dict(filtered, strict=False)
        n_xfer = 0
        if transfer_organ_head and num_classes == 2 and miss_shapes:
            try:
                n_xfer = _transfer_binary_seg_heads(model, sd)
            except Exception as e:  # noqa: BLE001
                print(f"[STUNet] organ-head transfer failed: {e}", flush=True)
        print(
            f"[STUNet] loaded {Path(ckpt).name}: matched={len(filtered)} "
            f"skip_shape={len(miss_shapes)} missing={len(missing)} unexpected={len(unexpected)} "
            f"organ_heads={n_xfer}",
            flush=True,
        )
    return model


class STUNetLA(nn.Module):
    """Binary LA segmentation head on STU-Net-S/B."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        variant: str = "S",
        stunet_path: str | Path | None = "pretrained/stunet/small_ep4k.model",
        stunet_finetune_ckpt: str | Path | None = None,
        freeze_encoder: bool = False,
        deep_supervision: bool = True,
        transfer_organ_head: bool = True,
    ):
        super().__init__()
        assert in_channels == 1, "STUNet LA wrapper expects 1-channel MRI"
        self.out_channels = out_channels
        self.deep_supervision = deep_supervision
        self.backbone = _load_stunet(
            variant=variant,
            num_classes=out_channels,
            ckpt=stunet_path,
            transfer_organ_head=transfer_organ_head and not bool(stunet_finetune_ckpt),
        )
        # Optional: overwrite with our LA-finetuned checkpoint (STUNetLA or DualSTU fuse).
        if stunet_finetune_ckpt and Path(stunet_finetune_ckpt).is_file():
            raw = torch.load(str(stunet_finetune_ckpt), map_location="cpu")
            sd = _extract_state_dict(raw)
            # Accept keys under backbone.* or stunet.backbone.*
            remapped = {}
            for k, v in sd.items():
                nk = k
                if nk.startswith("stunet.backbone."):
                    nk = nk[len("stunet.") :]
                if nk.startswith("backbone."):
                    remapped[nk[len("backbone.") :]] = v
                elif not nk.startswith(("dual.", "gate.", "stu_alpha")):
                    # bare STUNet state
                    remapped[nk] = v
            tgt = self.backbone.state_dict()
            filtered = {
                k: v
                for k, v in remapped.items()
                if k in tgt and tuple(tgt[k].shape) == tuple(v.shape)
            }
            miss, unexp = self.backbone.load_state_dict(filtered, strict=False)
            print(
                f"[STUNet] finetune-load {Path(stunet_finetune_ckpt).name}: "
                f"matched={len(filtered)} missing={len(miss)} unexpected={len(unexp)}",
                flush=True,
            )
        if freeze_encoder:
            for name, p in self.backbone.named_parameters():
                if "seg_outputs" not in name:
                    p.requires_grad = False

    def forward(self, x: torch.Tensor):
        y = self.backbone(x)
        if isinstance(y, (tuple, list)):
            main = y[0]
            if self.deep_supervision and self.training:
                aux = []
                for t in y[1:4]:
                    if t.shape[-3:] != main.shape[-3:]:
                        t = F.interpolate(t, size=main.shape[-3:], mode="trilinear", align_corners=False)
                    aux.append(t)
                return {"main": main, "aux": aux}
            return main
        return y


class DualSTUNetFuse3D(nn.Module):
    """Dual-branch network for left atrial segmentation.

    Combines task-specific and pretrained segmentation probabilities
    using a learnable global coefficient and a spatial gating module.
    """

    def __init__(
        self,
        dual: nn.Module,
        stunet: STUNetLA,
        init_stu_weight: float = 0.35,
        freeze_stu: bool = False,
        use_cascade_refine: bool = False,
        cascade_mid: int = 32,
    ):
        super().__init__()
        self.dual = dual
        self.stunet = stunet
        if freeze_stu:
            for p in self.stunet.parameters():
                p.requires_grad = False
        # spatial gate from concatenated softmax probs — start near-open (favor mix)
        self.gate = nn.Sequential(
            nn.Conv3d(4, 8, 3, padding=1, bias=False),
            nn.InstanceNorm3d(8),
            nn.GELU(),
            nn.Conv3d(8, 1, 1),
            nn.Sigmoid(),
        )
        # Initialize the learnable global STU-Net mixing coefficient.
        init = float(max(1e-3, min(0.95, init_stu_weight)))
        logit = torch.log(torch.tensor(init / (1.0 - init)))
        self.stu_alpha = nn.Parameter(logit)
        # Initialize the spatial gate near its open state.
        nn.init.constant_(self.gate[-2].bias, 2.0)
        # FG logit bias (identity init): calibrate recall on small atria without
        # disturbing the warm softmix path.
        self.fg_bias = nn.Parameter(torch.zeros(1))
        self.refine = None
        if use_cascade_refine:
            from .modules.cascade_refine3d import CascadedRefine3D

            self.refine = CascadedRefine3D(in_img=1, n_class=2, mid=int(cascade_mid))

    def _as_main(self, out) -> torch.Tensor:
        if isinstance(out, dict):
            return out["main"]
        if isinstance(out, (tuple, list)):
            return out[0]
        return out

    def forward(self, x: torch.Tensor):
        dual_out = self.dual(x)
        stu_out = self.stunet(x)
        d = self._as_main(dual_out)
        s = self._as_main(stu_out)
        if s.shape[-3:] != d.shape[-3:]:
            s = F.interpolate(s, size=d.shape[-3:], mode="trilinear", align_corners=False)
        pd = torch.softmax(d, dim=1)
        ps = torch.softmax(s, dim=1)
        g = self.gate(torch.cat([pd, ps], dim=1))
        alpha = torch.sigmoid(self.stu_alpha)
        w = (alpha * g).clamp(0.0, 0.95)
        mix = (1.0 - w) * pd + w * ps
        main = torch.log(mix.clamp_min(1e-6))
        # Additive FG bias applied after softmix (broadcast over spatial dims).
        main = main.clone()
        main[:, 1:2] = main[:, 1:2] + self.fg_bias.view(1, 1, 1, 1, 1)
        if self.refine is not None:
            main = self.refine(x, main)
        if self.training and isinstance(dual_out, dict) and "aux" in dual_out:
            return {"main": main, "aux": dual_out["aux"], "coarse": d}
        if self.training and isinstance(stu_out, dict) and "aux" in stu_out:
            return {"main": main, "aux": stu_out["aux"], "coarse": d}
        return main


def build_stunet_la(cfg: dict) -> nn.Module:
    variant = str(cfg.get("stunet_variant", "S")).upper()
    if variant in {"L", "LARGE"}:
        default_ckpt = "pretrained/stunet/large_ep4k.model"
    elif variant in {"B", "BASE"}:
        default_ckpt = "pretrained/stunet/base_ep4k.model"
    else:
        default_ckpt = "pretrained/stunet/small_ep4k.model"
    return STUNetLA(
        in_channels=cfg.get("in_channels", 1),
        out_channels=cfg.get("out_channels", 2),
        variant=variant,
        stunet_path=cfg.get("stunet_path", default_ckpt),
        stunet_finetune_ckpt=cfg.get("stunet_finetune_ckpt"),
        freeze_encoder=bool(cfg.get("freeze_stunet", False)),
        deep_supervision=bool(cfg.get("deep_supervision", True)),
        transfer_organ_head=bool(cfg.get("transfer_organ_head", True)),
    )
