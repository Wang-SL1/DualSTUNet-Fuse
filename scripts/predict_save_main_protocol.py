#!/usr/bin/env python3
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

from models import build_model


def read_split(path: Path):
    return [
        x.strip()
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def make_files(ids, root: Path):
    return [
        {
            "image": str(root / "imagesTr" / f"{cid}_0000.nii.gz"),
            "label": str(root / "labelsTr" / f"{cid}.nii.gz"),
            "case_id": cid,
        }
        for cid in ids
    ]


def as_logits(output):
    if isinstance(output, dict):
        return output["main"]
    if isinstance(output, (list, tuple)):
        return output[0]
    return output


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


def build_loader(cfg: dict):
    mode = str(
        cfg.get("data", {}).get("intensity_mode", "baseline")
    ).lower()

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
            NormalizeIntensityd(
                keys=["image"],
                nonzero=False,
                channel_wise=True,
            ),
        ]
    else:
        intensity = [
            NormalizeIntensityd(
                keys=["image"],
                nonzero=True,
                channel_wise=True,
            )
        ]

    transforms = Compose(
        [
            LoadImaged(keys=["image", "label"]),
            EnsureChannelFirstd(keys=["image", "label"]),
            *intensity,
            Lambdad(
                keys=["label"],
                func=lambda x: (x > 0).astype("uint8"),
            ),
            CropForegroundd(
                keys=["image", "label"],
                source_key="image",
            ),
            EnsureTyped(keys=["image", "label"]),
        ]
    )

    data_root = ROOT / cfg["data"]["data_root"]
    split_path = ROOT / cfg["data"]["val_split"]

    files = make_files(read_split(split_path), data_root)

    return DataLoader(
        CacheDataset(files, transforms, cache_rate=1.0, num_workers=0),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )


@torch.inference_mode()
def infer(model, image, roi, sw_batch, overlap, use_amp):
    def predictor(x):
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(x.is_cuda and use_amp),
        ):
            return as_logits(model(x))

    output = sliding_window_inference(
        image,
        roi_size=roi,
        sw_batch_size=sw_batch,
        predictor=predictor,
        overlap=overlap,
    )
    return output.float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--sw_batch", type=int, default=4)
    args = parser.parse_args()

    cfg = yaml.safe_load(
        (ROOT / args.config).read_text(encoding="utf-8")
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_cfg = cfg.get("train", {})
    val_use_amp = bool(
        train_cfg.get("val_use_amp", train_cfg.get("use_amp", True))
    )
    print(f"Inference AMP enabled: {val_use_amp}", flush=True)

    model_cfg = deepcopy(cfg["model"])
    for key in (
        "init_checkpoint",
        "freeze_warm_body",
        "freeze_warm_ux_only",
        "freeze_warm_fuse_only",
    ):
        model_cfg.pop(key, None)

    model_cfg["use_cascade_refine"] = False

    model = build_model(model_cfg).to(device).eval()

    checkpoint = torch.load(
        ROOT / args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    missing, unexpected = model.load_state_dict(
        checkpoint,
        strict=False,
    )

    print(
        f"load_state_dict: miss={len(missing)} "
        f"unexp={len(unexpected)}",
        flush=True,
    )

    loader = build_loader(cfg)
    roi = tuple(cfg["train"]["roi_size"])
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    post_pred = Compose(
        [AsDiscrete(argmax=True, to_onehot=2)]
    )

    saved_cases = []

    for index, batch in enumerate(loader, start=1):
        image_meta = batch["image"]

        affine = image_meta.affine
        if affine.ndim == 3:
            affine = affine[0]
        affine = affine.detach().cpu().numpy()

        image = image_meta.float().to(
            device,
            non_blocking=True,
        )
        case_id = batch["case_id"][0]

        logits = infer(
            model,
            image,
            roi,
            args.sw_batch,
            args.overlap,
            val_use_amp,
        ).cpu()

        prediction = keep_cc(
            post_pred(logits[0])
        )

        mask = (
            prediction[1].numpy() > 0.5
        ).astype(np.uint8)

        save_path = out_dir / f"{case_id}.nii.gz"

        nii = nib.Nifti1Image(mask, affine)
        nii.set_data_dtype(np.uint8)
        nib.save(nii, str(save_path))

        saved_cases.append(case_id)

        print(
            f"[{index:02d}/{len(loader)}] Saved: {save_path}",
            flush=True,
        )

    protocol = {
        "checkpoint": args.checkpoint,
        "cases": len(saved_cases),
        "overlap": args.overlap,
        "sw_batch": args.sw_batch,
        "tta": False,
        "crop_foreground": True,
        "inference_autocast_fp16": bool(torch.cuda.is_available() and val_use_amp),
        "post_largest_cc": True,
        "protocol": "same_as_scripts/eval_metrics_one.py",
    }

    (out_dir.parent / "prediction_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"完成：{len(saved_cases)}例", flush=True)


if __name__ == "__main__":
    main()
