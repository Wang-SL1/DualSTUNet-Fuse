#!/usr/bin/env python3
"""Single-checkpoint Dice / HD95 / IoU / Precision / Recall (4-GPU launcher)."""
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml
from monai.data import CacheDataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import (
    ConfusionMatrixMetric,
    DiceMetric,
    HausdorffDistanceMetric,
    MeanIoU,
)
from monai.transforms import (
    AsDiscrete,
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
    ScaleIntensityRangePercentilesd,
)
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models import build_model  # noqa: E402


def read_split(path: Path):
    return [x.strip() for x in path.read_text().splitlines() if x.strip()]


def make_files(ids, root: Path):
    return [
        {
            "image": str(root / "imagesTr" / f"{c}_0000.nii.gz"),
            "label": str(root / "labelsTr" / f"{c}.nii.gz"),
            "case_id": c,
        }
        for c in ids
    ]


def as_logits(o):
    if isinstance(o, dict):
        return o["main"]
    if isinstance(o, (list, tuple)):
        return o[0]
    return o


def keep_cc(mask: torch.Tensor) -> torch.Tensor:
    fg = mask[1].detach().cpu().numpy().astype(np.uint8)
    lab, n = ndi.label(fg)
    if n <= 1:
        return mask
    counts = np.bincount(lab.ravel())
    counts[0] = 0
    keep = lab == int(counts.argmax())
    out = mask.clone()
    out[1] = torch.from_numpy(keep.astype(np.float32))
    out[0] = 1.0 - out[1]
    return out


def build_loader(cfg: dict) -> DataLoader:
    mode = str(cfg.get("data", {}).get("intensity_mode", "baseline")).lower()
    if mode in {"mednet", "percentiles", "pct"}:
        intensity = [
            ScaleIntensityRangePercentilesd(
                keys=["image"],
                lower=0.5,
                upper=99.5,
                b_min=0.0,
                b_max=1.0,
                clip=True,
                channel_wise=True,
            ),
            NormalizeIntensityd(keys=["image"], nonzero=False, channel_wise=True),
        ]
    else:
        intensity = [NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True)]
    tf = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            *intensity,
            Lambdad(keys=["label"], func=lambda x: (x > 0).astype("uint8")),
            CropForegroundd(keys=["image", "label"], source_key="image"),
            EnsureTyped(keys=["image", "label"]),
        ]
    )
    files = make_files(read_split(ROOT / cfg["data"]["val_split"]), ROOT / cfg["data"]["data_root"])
    return DataLoader(CacheDataset(files, tf, 1.0, 0), batch_size=1, shuffle=False, num_workers=0)


@torch.inference_mode()
def infer(model, x, roi, sw_batch, overlap, tta: bool = False):
    def predict(t):
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=t.is_cuda):
            return as_logits(model(t))

    flips = ((), (2,), (3,), (4,)) if tta else ((),)
    acc = None
    for dims in flips:
        xin = torch.flip(x, dims=dims) if dims else x
        y = sliding_window_inference(xin, roi, sw_batch, predict, overlap=overlap)
        if dims:
            y = torch.flip(y, dims=dims)
        acc = y.float() if acc is None else acc + y.float()
    return acc / float(len(flips))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--overlap", type=float, default=0.5)
    ap.add_argument("--sw_batch", type=int, default=8)
    ap.add_argument("--tta", action="store_true", help="4-flip TTA")
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    cfg = yaml.safe_load((ROOT / args.config).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mc = deepcopy(cfg["model"])
    for k in ("init_checkpoint", "freeze_warm_body", "freeze_warm_ux_only", "freeze_warm_fuse_only"):
        mc.pop(k, None)
    mc["use_cascade_refine"] = False
    model = build_model(mc).to(device).eval()
    sd = torch.load(ROOT / args.checkpoint, map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    miss, unexp = model.load_state_dict(sd, strict=False)
    print(
        f"[{args.name}] miss={len(miss)} unexp={len(unexp)} device={device} "
        f"tta={args.tta} overlap={args.overlap} sw_batch={args.sw_batch}",
        flush=True,
    )

    loader = build_loader(cfg)
    roi = tuple(cfg["train"]["roi_size"])
    data_root = ROOT / cfg["data"]["data_root"]

    dice_m = DiceMetric(include_background=False, reduction="mean")
    iou_m = MeanIoU(include_background=False, reduction="mean")
    hd_m = HausdorffDistanceMetric(include_background=False, percentile=95, reduction="mean")
    pr_m = ConfusionMatrixMetric(
        include_background=False,
        metric_name=["precision", "recall"],
        reduction="mean_batch",
    )
    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=2)])
    post_label = Compose([AsDiscrete(to_onehot=2)])
    dice_m.reset()
    iou_m.reset()
    hd_m.reset()
    pr_m.reset()

    for b in loader:
        x = b["image"].float().to(device, non_blocking=True)
        y = b["label"].long().cpu()
        cid = b["case_id"][0]
        spacing = tuple(float(s) for s in nib.load(str(data_root / "imagesTr" / f"{cid}_0000.nii.gz")).header.get_zooms()[:3])
        logits = infer(model, x, roi, args.sw_batch, args.overlap, args.tta).cpu()
        pred = keep_cc(post_pred(logits[0])).cpu().unsqueeze(0)
        lab = post_label(y[0]).cpu().unsqueeze(0)
        dice_m(y_pred=pred, y=lab)
        iou_m(y_pred=pred, y=lab)
        hd_m(y_pred=pred, y=lab, spacing=spacing)
        pr_m(y_pred=pred, y=lab)

    pr = pr_m.aggregate()
    # MONAI returns a list/tuple of tensors for multi-metric ConfusionMatrixMetric
    if isinstance(pr, (list, tuple)):
        precision = float(pr[0].mean().item() if pr[0].ndim else pr[0].item())
        recall = float(pr[1].mean().item() if pr[1].ndim else pr[1].item())
    else:
        precision = float(pr[0].item())
        recall = float(pr[1].item())

    row = {
        "name": args.name,
        "checkpoint": args.checkpoint,
        "dice": round(float(dice_m.aggregate().item()), 6),
        "hd95": round(float(hd_m.aggregate().item()), 4),
        "iou": round(float(iou_m.aggregate().item()), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "overlap": args.overlap,
        "tta": bool(args.tta),
        "tta_flips": 4 if args.tta else 0,
        "post_largest_cc": True,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
