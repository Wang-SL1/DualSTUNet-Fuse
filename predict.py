#!/usr/bin/env python3
"""Run sliding-window prediction for one LA checkpoint."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import yaml
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
    ScaleIntensityRangePercentilesd,
)

from models import build_model


def read_split(path):
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def make_files(case_ids, data_root):
    data_root = Path(data_root)
    return [
        {
            "image": str(data_root / "imagesTr" / f"{cid}_0000.nii.gz"),
            "case_id": cid,
        }
        for cid in case_ids
    ]


def as_logits(o):
    if isinstance(o, dict):
        return o["main"]
    if isinstance(o, (list, tuple)):
        return o[0]
    return o


def build_intensity(cfg: dict):
    mode = str(cfg.get("data", {}).get("intensity_mode", "baseline")).lower()
    if mode in {"mednet", "percentiles", "pct"}:
        return [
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
    return [NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--sw_batch", type=int, default=None)
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    train_cfg = cfg["train"]
    data_root = Path(cfg["data"]["data_root"])
    split_path = args.split or cfg["data"]["val_split"]

    out_dir = Path(args.out_dir or f"outputs_final/{cfg['experiment_name']}/preds")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    case_ids = read_split(split_path)
    files = make_files(case_ids, data_root)

    transforms = Compose(
        [
            LoadImaged(keys=["image"]),
            EnsureChannelFirstd(keys=["image"]),
            *build_intensity(cfg),
            EnsureTyped(keys=["image"]),
        ]
    )

    loader = DataLoader(
        Dataset(files, transform=transforms),
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    mc = deepcopy(cfg["model"])
    for k in (
        "init_checkpoint",
        "freeze_warm_body",
        "freeze_warm_ux_only",
        "freeze_warm_fuse_only",
        "stunet_finetune_ckpt",
    ):
        mc.pop(k, None)
    mc["use_cascade_refine"] = False

    model = build_model(mc).to(device)
    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    miss, unexp = model.load_state_dict(state, strict=False)
    print(f"load_state_dict: miss={len(miss)} unexp={len(unexp)}", flush=True)
    model.eval()

    sw_batch = int(args.sw_batch or train_cfg.get("sw_batch_size", 4))
    roi = tuple(train_cfg["roi_size"])

    def predictor(x):
        return as_logits(model(x))

    print(f"Predict cases: {len(files)}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Output dir: {out_dir}")

    with torch.inference_mode():
        for batch in loader:
            image = batch["image"].float().to(device)
            cid = batch["case_id"][0]

            logits = sliding_window_inference(
                image,
                roi_size=roi,
                sw_batch_size=sw_batch,
                predictor=predictor,
                overlap=args.overlap,
            )

            pred = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)

            ref_img_path = data_root / "imagesTr" / f"{cid}_0000.nii.gz"
            ref_img = nib.load(str(ref_img_path))

            pred_nii = nib.Nifti1Image(pred, ref_img.affine, ref_img.header)
            pred_nii.set_data_dtype(np.uint8)

            save_path = out_dir / f"{cid}.nii.gz"
            nib.save(pred_nii, str(save_path))
            print(f"Saved: {save_path}", flush=True)


if __name__ == "__main__":
    main()
