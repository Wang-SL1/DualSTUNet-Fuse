import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from monai.data import CacheDataset, DataLoader, ThreadDataLoader, decollate_batch
from torch.utils.data import Dataset as TorchDataset
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss, HausdorffDTLoss, TverskyLoss
from monai.metrics import DiceMetric
from monai.transforms import (
    AsDiscrete,
    Compose,
    CropForegroundd,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    NormalizeIntensityd,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandRotate90d,
    RandShiftIntensityd,
    ScaleIntensityRangePercentilesd,
    SpatialPadd,
)
from monai.utils import set_determinism
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from models import build_model


def read_split(path: str | Path) -> list[str]:
    return [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]


def make_files(case_ids: list[str], data_root: str | Path) -> list[dict]:
    data_root = Path(data_root)
    return [
        {
            "image": str(data_root / "imagesTr" / f"{cid}_0000.nii.gz"),
            "label": str(data_root / "labelsTr" / f"{cid}.nii.gz"),
            "case_id": cid,
        }
        for cid in case_ids
    ]


class AugmentedDataset(TorchDataset):
    """Crop first (small tensors), then apply in-place-friendly random aug.

    ``repeats`` expands each case into multiple independent random crops per epoch
    (equivalent to num_crop_samples>1 without returning a list that breaks collate).
    """

    def __init__(
        self,
        base_dataset: TorchDataset,
        crop_transform: Compose,
        aug_transform: Compose,
        repeats: int = 1,
    ) -> None:
        self.base_dataset = base_dataset
        self.crop_transform = crop_transform
        self.aug_transform = aug_transform
        self.repeats = max(int(repeats), 1)

    def __len__(self) -> int:
        return len(self.base_dataset) * self.repeats

    def __getitem__(self, index: int) -> dict:
        base_index = index % len(self.base_dataset)
        item = self.crop_transform(self.base_dataset[base_index])
        # RandCropByPosNegLabeld may return a list when num_samples>1; keep one dict.
        if isinstance(item, list):
            item = item[0]
        return self.aug_transform(item)


def _intensity_transforms(intensity_mode: str) -> list:
    """Match MedicalNet-style robust z-score when using mednet50 encoder."""
    mode = (intensity_mode or "baseline").lower()
    if mode in {"mednet", "mednet50", "robust"}:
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


def build_transforms(
    roi_size: list[int],
    num_crop_samples: int,
    intensity_mode: str = "baseline",
    crop_pos: int = 1,
    crop_neg: int = 1,
    spacing_mode: str = "none",
) -> tuple[Compose, Compose, Compose, Compose]:
    intensity_tf = _intensity_transforms(intensity_mode)
    spacing_tf: list = []
    mode = str(spacing_mode or "none").lower()
    if mode in {"iso1", "isotropic_1", "1mm", "1.0"}:
        # Unify thick-slice (0.625,0.625,2.5) GE-MRI and 1mm volumes.
        from monai.transforms import Spacingd

        spacing_tf = [
            Spacingd(
                keys=["image", "label"],
                pixdim=(1.0, 1.0, 1.0),
                mode=("bilinear", "nearest"),
            )
        ]
    elif mode in {"iso0625", "isotropic_0625", "0.625"}:
        from monai.transforms import Spacingd

        spacing_tf = [
            Spacingd(
                keys=["image", "label"],
                pixdim=(0.625, 0.625, 0.625),
                mode=("bilinear", "nearest"),
            )
        ]

    cache_tf = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        *spacing_tf,
        *intensity_tf,
        Lambdad(keys=["label"], func=lambda x: (x > 0).astype("uint8")),
        SpatialPadd(keys=["image", "label"], spatial_size=tuple(roi_size)),
    ])

    crop_tf = Compose([
        RandCropByPosNegLabeld(
            keys=["image", "label"],
            label_key="label",
            spatial_size=tuple(roi_size),
            pos=int(max(1, crop_pos)),
            neg=int(max(1, crop_neg)),
            # Always 1 sample here; AugmentedDataset.repeats expands epoch length.
            num_samples=1,
            image_key="image",
            image_threshold=0,
        ),
    ])

    aug_tf = Compose([
        RandFlipd(keys=["image", "label"], spatial_axis=0, prob=0.2),
        RandFlipd(keys=["image", "label"], spatial_axis=1, prob=0.2),
        RandFlipd(keys=["image", "label"], spatial_axis=2, prob=0.2),
        RandRotate90d(keys=["image", "label"], prob=0.2, max_k=3),
        RandShiftIntensityd(keys=["image"], offsets=0.10, prob=0.2),
        EnsureTyped(keys=["image", "label"]),
    ])

    val_tf = Compose([
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        *spacing_tf,
        *intensity_tf,
        Lambdad(keys=["label"], func=lambda x: (x > 0).astype("uint8")),
        CropForegroundd(keys=["image", "label"], source_key="image"),
        EnsureTyped(keys=["image", "label"]),
    ])
    return cache_tf, crop_tf, aug_tf, val_tf


def build_train_loader(
    train_files: list[dict],
    cache_tf: Compose,
    crop_tf: Compose,
    aug_tf: Compose,
    train_cfg: dict,
) -> ThreadDataLoader:
    cache_rate = train_cfg.get("cache_rate", 1.0)
    cache_workers = train_cfg.get("cache_num_workers", train_cfg["num_workers"])
    thread_workers = train_cfg.get("thread_workers", train_cfg["num_workers"])

    print(
        f"Building train CacheDataset (cache_rate={cache_rate}, "
        f"cache_workers={cache_workers}) ...",
        flush=True,
    )
    t0 = time.perf_counter()
    train_cache = CacheDataset(
        data=train_files,
        transform=cache_tf,
        cache_rate=cache_rate,
        num_workers=cache_workers,
        copy_cache=True,
    )
    train_ds = AugmentedDataset(
        train_cache,
        crop_tf,
        aug_tf,
        repeats=int(train_cfg.get("num_crop_samples", 1)),
    )
    print(
        f"Train cache ready in {time.perf_counter() - t0:.1f}s "
        f"({len(train_files)} cases, steps/epoch={len(train_ds)})",
        flush=True,
    )

    return ThreadDataLoader(
        train_ds,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=thread_workers,
        use_thread_workers=True,
    )


def build_val_loader(val_files: list[dict], val_tf: Compose, train_cfg: dict) -> DataLoader:
    cache_rate = train_cfg.get("cache_rate", 1.0)
    cache_workers = train_cfg.get("cache_num_workers", train_cfg["num_workers"])

    print(
        f"Building val CacheDataset (cache_rate={cache_rate}, "
        f"cache_workers={cache_workers}) ...",
        flush=True,
    )
    t0 = time.perf_counter()
    val_ds = CacheDataset(
        data=val_files,
        transform=val_tf,
        cache_rate=cache_rate,
        num_workers=cache_workers,
        copy_cache=True,
    )
    print(
        f"Val cache ready in {time.perf_counter() - t0:.1f}s ({len(val_files)} cases)",
        flush=True,
    )
    return DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


def setup_device(train_cfg: dict) -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if train_cfg.get("use_tf32", True):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    return device


def maybe_compile(model: torch.nn.Module, train_cfg: dict) -> torch.nn.Module:
    if not train_cfg.get("use_compile", False):
        return model
    if not hasattr(torch, "compile"):
        print("torch.compile unavailable, skipping.", flush=True)
        return model
    print("Applying torch.compile ...", flush=True)
    return torch.compile(model)


def build_loss_fns(train_cfg: dict):
    dice_ce = DiceCELoss(to_onehot_y=True, softmax=True)
    loss_name = train_cfg.get("loss", "dice_ce")
    tversky = None
    tversky_weight = 0.0
    if loss_name in {"dice_ce_tversky", "tversky_dice_ce", "dice_ce_tversky_hd"}:
        tversky = TverskyLoss(
            to_onehot_y=True,
            softmax=True,
            alpha=train_cfg.get("tversky_alpha", 0.3),
            beta=train_cfg.get("tversky_beta", 0.7),
        )
        tversky_weight = float(train_cfg.get("tversky_weight", 0.3))
    hd = None
    hd_weight = float(train_cfg.get("hd_weight", 0.0))
    if hd_weight > 0 or loss_name.endswith("_hd"):
        hd = HausdorffDTLoss(include_background=False, to_onehot_y=True, softmax=True)
        if hd_weight <= 0:
            hd_weight = 0.1
    return dice_ce, tversky, tversky_weight, hd, hd_weight


def compute_loss(
    outputs: torch.Tensor | dict,
    labels: torch.Tensor,
    dice_ce: DiceCELoss,
    tversky: TverskyLoss | None,
    tversky_weight: float,
    aux_weights: list[float],
    hd=None,
    hd_weight: float = 0.0,
) -> torch.Tensor:
    def _align(target: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        if target.shape[-3:] != out.shape[-3:]:
            target = F.interpolate(
                target.float(),
                size=out.shape[-3:],
                mode="nearest",
            ).long()
        return target

    def _single(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = _align(target, out)
        loss = dice_ce(out, target)
        if tversky is not None:
            loss = (1.0 - tversky_weight) * loss + tversky_weight * tversky(out, target)
        if hd is not None and hd_weight > 0:
            loss = loss + hd_weight * hd(out, target)
        return loss

    if isinstance(outputs, dict):
        loss = _single(outputs["main"], labels)
        for weight, aux in zip(aux_weights, outputs["aux"]):
            loss = loss + weight * _single(aux, labels)
        return loss
    return _single(outputs, labels)


def raw_model(model: torch.nn.Module) -> torch.nn.Module:
    return model._orig_mod if hasattr(model, "_orig_mod") else model


def model_state_dict(model: torch.nn.Module) -> dict:
    return raw_model(model).state_dict()


def model_predictor(model: torch.nn.Module):
    def _predict(x: torch.Tensor) -> torch.Tensor:
        out = model(x)
        return out["main"] if isinstance(out, dict) else out

    return _predict


def build_scheduler(optimizer, train_cfg: dict):
    epochs = train_cfg["epochs"]
    warmup = train_cfg.get("warmup_epochs", 0)
    min_lr = train_cfg.get("min_lr", 1e-6)
    if train_cfg.get("scheduler", "cosine") != "cosine":
        return None
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs - warmup, 1),
        eta_min=min_lr,
    )
    if warmup <= 0:
        return cosine
    warmup_sched = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_sched, cosine],
        milestones=[warmup],
    )


def run_validate_subprocess(
    model: torch.nn.Module,
    cfg: dict,
    ckpt_dir: Path,
    config_path: str,
    device: torch.device,
) -> float:
    tmp_ckpt = ckpt_dir / "_val_tmp.pt"
    torch.save(model_state_dict(model), tmp_ckpt)
    val_device = str(device) if device.type == "cuda" else "cpu"
    print(f"Starting validation subprocess on {val_device} ...", flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parent / "quick_validate.py"),
            "--config",
            config_path,
            "--checkpoint",
            str(tmp_ckpt),
            "--device",
            val_device,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    if proc.stderr:
        print(proc.stderr.strip(), flush=True)
    tmp_ckpt.unlink(missing_ok=True)
    return float(proc.stdout.strip().splitlines()[0])


def keep_largest_cc(mask: torch.Tensor) -> torch.Tensor:
    """Keep largest connected component on foreground channel (one-hot C,D,H,W)."""
    import numpy as np
    from scipy import ndimage as ndi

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


def validate(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    train_cfg: dict,
    dice_metric: DiceMetric,
    post_pred: Compose,
    post_label: Compose,
) -> float:
    model.eval()
    dice_metric.reset()
    t0 = time.perf_counter()
    roi_size = tuple(train_cfg["roi_size"])
    sw_batch_size = train_cfg["sw_batch_size"]
    overlap = train_cfg.get("val_overlap", 0.5)
    post_cc = bool(train_cfg.get("post_largest_cc", False))

    with torch.inference_mode():
        for val_batch in val_loader:
            val_images = val_batch["image"].float().to(device, non_blocking=True)
            val_labels = val_batch["label"].long().to(device, non_blocking=True)

            with autocast(enabled=device.type == "cuda"):
                predict = model_predictor(model)
                n_tta = int(train_cfg.get("val_tta_flips", 0) or 0)
                if n_tta >= 4:
                    # Axis flips on D/H/W (2,3,4); 4 views = id + 3 single-axis flips.
                    outs = []
                    for dims in ((), (2,), (3,), (4,)):
                        xin = torch.flip(val_images, dims=dims) if dims else val_images
                        y = sliding_window_inference(
                            xin,
                            roi_size=roi_size,
                            sw_batch_size=sw_batch_size,
                            predictor=predict,
                            overlap=overlap,
                        )
                        if dims:
                            y = torch.flip(y, dims=dims)
                        outs.append(y)
                    val_outputs = torch.mean(torch.stack(outs, dim=0), dim=0)
                else:
                    val_outputs = sliding_window_inference(
                        val_images,
                        roi_size=roi_size,
                        sw_batch_size=sw_batch_size,
                        predictor=predict,
                        overlap=overlap,
                    )

            thr = train_cfg.get("pred_threshold", None)
            if thr is not None:
                probs = torch.softmax(val_outputs, dim=1)
                hard = (probs[:, 1:2] > float(thr)).float()
                val_outputs = torch.cat([1.0 - hard, hard], dim=1)
                val_outputs = [o for o in decollate_batch(val_outputs)]
            else:
                val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]
            open_it = int(train_cfg.get("post_open", 0) or 0)
            if open_it > 0:
                from scipy import ndimage as ndi

                cleaned = []
                for o in val_outputs:
                    fg = o[1].detach().cpu().numpy().astype(np.uint8)
                    fg = ndi.binary_opening(fg, iterations=open_it).astype(np.float32)
                    oo = o.clone()
                    oo[1] = torch.from_numpy(fg).to(o.device)
                    oo[0] = 1.0 - oo[1]
                    cleaned.append(oo)
                val_outputs = cleaned
            if post_cc:
                val_outputs = [keep_largest_cc(o) for o in val_outputs]
            val_labels = [post_label(i) for i in decollate_batch(val_labels)]
            dice_metric(y_pred=val_outputs, y=val_labels)

    elapsed = time.perf_counter() - t0
    print(
        f"Validated {len(val_loader)} cases in {elapsed:.1f}s "
        f"(sw_batch={sw_batch_size}, overlap={overlap}, cc={post_cc})",
        flush=True,
    )
    return float(dice_metric.aggregate().item())

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--val_every", type=int, default=None)
    args = parser.parse_args()
    config_path = str(Path(args.config).resolve())

    cfg = yaml.safe_load(Path(args.config).read_text())
    train_cfg = cfg["train"]

    # Check configured initialization weights before loading data.
    for key in ("stunet_path", "stunet_finetune_ckpt", "init_checkpoint"):
        path = cfg["model"].get(key)
        if key == "init_checkpoint":
            path = path or train_cfg.get(key)
        if path and not Path(path).is_file():
            raise FileNotFoundError(f"Missing {key}: {path}")

    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs

    val_every = (
        args.val_every if args.val_every is not None else train_cfg.get("val_every", 1)
    )
    num_crop_samples = train_cfg.get("num_crop_samples", 2)
    in_process_val = train_cfg.get("in_process_val", True)
    save_every = train_cfg.get("save_every", 1)
    aux_weights = train_cfg.get("aux_weights", [0.4, 0.3, 0.2])

    set_determinism(seed=train_cfg["seed"])
    device = setup_device(train_cfg)

    train_ids = read_split(cfg["data"]["train_split"])
    val_ids = read_split(cfg["data"]["val_split"])
    train_files = make_files(train_ids, cfg["data"]["data_root"])
    val_files = make_files(val_ids, cfg["data"]["data_root"])
    intensity_mode = cfg.get("data", {}).get("intensity_mode", "baseline")
    spacing_mode = cfg.get("data", {}).get("spacing_mode", "none")
    cache_tf, crop_tf, aug_tf, val_tf = build_transforms(
        train_cfg["roi_size"],
        num_crop_samples=num_crop_samples,
        intensity_mode=intensity_mode,
        crop_pos=int(train_cfg.get("crop_pos", 1)),
        crop_neg=int(train_cfg.get("crop_neg", 1)),
        spacing_mode=spacing_mode,
    )
    print(f"spacing_mode: {spacing_mode}", flush=True)
    train_loader = build_train_loader(
        train_files,
        cache_tf,
        crop_tf,
        aug_tf,
        train_cfg,
    )
    val_loader = build_val_loader(val_files, val_tf, train_cfg)

    model = build_model(cfg["model"]).to(device)
    init_ckpt = cfg["model"].get("init_checkpoint") or train_cfg.get("init_checkpoint")
    if init_ckpt:
        from pathlib import Path as _P

        ckpt_path = _P(init_ckpt)
        if ckpt_path.is_file():
            sd = torch.load(ckpt_path, map_location="cpu")
            if isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            # Remap DualPath keys into ResidualMSCA (.dual.*) / Residual bottleneck (.base.*).
            # Skip remapping when checkpoint already comes from the same improved model.
            target = raw_model(model)
            tgt_sd = target.state_dict()
            tgt_names = set(tgt_sd.keys())
            src_has_dual = any(".dual." in k for k in sd.keys())
            has_dual = any(n.startswith("encoders.") and ".dual." in n for n in tgt_names)
            has_bot0 = any(n.startswith("bottleneck.0.base.") for n in tgt_names)
            has_bot = any(n.startswith("bottleneck.base.") for n in tgt_names)
            # DualSTUNetFuse3D wraps the DualPath trunk under "dual.*"
            wrap_dual = any(n.startswith("dual.") for n in tgt_names) and not any(
                k.startswith("dual.") for k in sd.keys()
            )
            remapped = {}
            for k, v in sd.items():
                nk = k
                # Legacy archive aliases: mednet./backbone. -> aux_encoder.
                if nk.startswith("mednet."):
                    nk = "aux_encoder." + nk[len("mednet.") :]
                elif nk.startswith("backbone."):
                    nk = "aux_encoder." + nk[len("backbone.") :]
                if (
                    (not src_has_dual)
                    and has_dual
                    and nk.startswith("encoders.")
                    and ".dual." not in nk
                    and ".ux." not in nk
                ):
                    parts = nk.split(".")
                    if len(parts) >= 3 and parts[1].isdigit() and int(parts[1]) >= 1:
                        nk = f"encoders.{parts[1]}.dual." + ".".join(parts[2:])
                if (
                    (not src_has_dual)
                    and nk.startswith("bottleneck.")
                    and not nk.startswith(
                        ("bottleneck.base.", "bottleneck.0.", "bottleneck.1.", "bottleneck.ux.")
                    )
                ):
                    # Prefer Sequential-wrapped ResidualMSCABottleneck path.
                    if has_bot0:
                        nk = "bottleneck.0.base." + nk[len("bottleneck.") :]
                    elif has_bot:
                        nk = "bottleneck.base." + nk[len("bottleneck.") :]
                if wrap_dual and not nk.startswith(("dual.", "stunet.", "gate.", "stu_alpha")):
                    nk = "dual." + nk
                remapped[nk] = v
            # Prefer exact overlapping keys; drop remapped orphans that break shapes.
            filtered = {
                k: v
                for k, v in remapped.items()
                if k in tgt_sd and tuple(tgt_sd[k].shape) == tuple(v.shape)
            }
            missing, unexpected = target.load_state_dict(filtered, strict=False)
            print(
                f"Warm-start {ckpt_path}: matched={len(filtered)} "
                f"missing={len(missing)} unexpected={len(unexpected)} src_dual={src_has_dual}",
                flush=True,
            )
            # Keep DualPath/MedNet/fusion/decoder frozen; only train new UX residual path
            # so warm-start Dice is preserved while Innovation-1 capacity ramps in.
            if bool(cfg["model"].get("freeze_warm_body", False)):
                ux_only = bool(cfg["model"].get("freeze_warm_ux_only", True))
                fuse_only = bool(cfg["model"].get("freeze_warm_fuse_only", False))
                freeze_stu = bool(cfg["model"].get("freeze_stunet", False))
                n_free = 0
                for name, p in target.named_parameters():
                    if fuse_only:
                        allow = (
                            name.startswith("stu_alpha")
                            or name.startswith("fg_bias")
                            or name.startswith("gate.")
                        )
                    elif ux_only:
                        allow = (
                            ".ux." in name
                            or ".msca." in name
                            or ".refine." in name
                            or name.endswith(".scale")
                            or name.startswith("fusion.")
                            or name.startswith("logit_mix.")
                            or name.startswith("aux_heads.")
                            or name.startswith("refine.")
                            or name.startswith("head_b")
                            or name.startswith("head_gate")
                            or name.startswith("dyn_alpha")
                            or name.startswith("stu_alpha")
                            or name.startswith("fg_bias")
                            or name.startswith("gate.")
                            or name.startswith("dual.fusion.")
                            or name.startswith("dual.refine.")
                            or name.startswith("dual.head")
                            or (".proj" in name and "aux_encoder" in name)
                        )
                        # Keep STU tower frozen when requested; only train fuse gate/alpha.
                        if freeze_stu and name.startswith("stunet."):
                            allow = False
                        if (not freeze_stu) and name.startswith("stunet."):
                            allow = True
                    else:
                        allow = (
                            ".ux." in name
                            or ".msca." in name
                            or ".refine." in name
                            or name.endswith(".scale")
                            or name.startswith("decoders.")
                            or name.startswith("head.")
                            or name.startswith("head_b")
                            or name.startswith("head_gate")
                            or name.startswith("aux_heads.")
                            or name.startswith("fusion.")
                            or name.startswith("logit_mix.")
                            or name.startswith("refine.")
                            or name.startswith("dyn_alpha")
                            or name.startswith("stu_alpha")
                            or name.startswith("fg_bias")
                            or name.startswith("gate.")
                            or name.startswith("stunet.")
                            or name.startswith("dual.")
                            or (".proj" in name and "aux_encoder" in name)
                        )
                    if allow:
                        p.requires_grad = True
                    else:
                        if p.requires_grad:
                            n_free += p.numel()
                        p.requires_grad = False
                n_train = sum(p.numel() for p in target.parameters() if p.requires_grad)
                print(
                    f"freeze_warm_body(ux_only={ux_only}): trainable={n_train/1e6:.3f}M "
                    f"(froze≈{n_free/1e6:.2f}M)",
                    flush=True,
                )
        else:
            raise FileNotFoundError(f"Missing init_checkpoint: {ckpt_path}")

    model = maybe_compile(model, train_cfg)
    param_m = sum(p.numel() for p in raw_model(model).parameters()) / 1e6
    print(f"Model params: {param_m:.2f}M", flush=True)

    # Optional teacher ensemble KD (aux term; base DiceCE+Tversky unchanged).
    kd_teachers: list[tuple[torch.nn.Module, float]] = []
    kd_weight = float(train_cfg.get("kd_weight", 0.0))
    kd_temp = float(train_cfg.get("kd_temp", 2.0))
    for item in train_cfg.get("kd_teachers", []) or []:
        tcfg = yaml.safe_load(Path(item["config"]).read_text())
        tmodel = build_model(tcfg["model"]).to(device)
        tsd = torch.load(item["checkpoint"], map_location="cpu")
        if isinstance(tsd, dict) and "state_dict" in tsd:
            tsd = tsd["state_dict"]
        miss, unexp = tmodel.load_state_dict(tsd, strict=False)
        tmodel.eval()
        for p in tmodel.parameters():
            p.requires_grad = False
        w = float(item.get("weight", 1.0))
        kd_teachers.append((tmodel, w))
        print(
            f"KD teacher {item['checkpoint']}: w={w} missing={len(miss)} unexpected={len(unexp)}",
            flush=True,
        )
    if kd_teachers:
        # normalize weights
        s = sum(w for _, w in kd_teachers) or 1.0
        kd_teachers = [(m, w / s) for m, w in kd_teachers]
        print(f"KD enabled: weight={kd_weight} temp={kd_temp} n={len(kd_teachers)}", flush=True)

    dice_ce, tversky, tversky_weight, hd_loss, hd_weight = build_loss_fns(train_cfg)
    backbone_lr_mult = float(train_cfg.get("backbone_lr_mult", 1.0))
    stunet_lr_mult = float(train_cfg.get("stunet_lr_mult", 1.0))
    dual_lr_mult = float(train_cfg.get("dual_lr_mult", 1.0))
    base_lr = train_cfg["lr"]
    raw = raw_model(model)
    backbone = getattr(raw, "encoder", None) or getattr(raw, "backbone", None)
    use_fuse_groups = (
        hasattr(raw, "stunet")
        and hasattr(raw, "dual")
        and (stunet_lr_mult != 1.0 or dual_lr_mult != 1.0)
    )
    if use_fuse_groups:
        stunet_ids = {id(p) for p in raw.stunet.parameters()}
        dual_ids = {id(p) for p in raw.dual.parameters()}
        stu_params = [p for p in model.parameters() if id(p) in stunet_ids and p.requires_grad]
        dual_params = [p for p in model.parameters() if id(p) in dual_ids and p.requires_grad]
        other_params = [
            p
            for p in model.parameters()
            if id(p) not in stunet_ids and id(p) not in dual_ids and p.requires_grad
        ]
        groups = []
        if stu_params:
            groups.append({"params": stu_params, "lr": base_lr * stunet_lr_mult})
        if dual_params:
            groups.append({"params": dual_params, "lr": base_lr * dual_lr_mult})
        if other_params:
            groups.append({"params": other_params, "lr": base_lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=train_cfg["weight_decay"])
        print(
            f"Param groups: stunet lr={base_lr * stunet_lr_mult:g} (n={len(stu_params)}), "
            f"dual lr={base_lr * dual_lr_mult:g} (n={len(dual_params)}), "
            f"fuse lr={base_lr:g} (n={len(other_params)})",
            flush=True,
        )
    elif backbone_lr_mult != 1.0 and backbone is not None:
        bb_ids = {id(p) for p in backbone.parameters()}
        bb_params = [p for p in model.parameters() if id(p) in bb_ids and p.requires_grad]
        other_params = [p for p in model.parameters() if id(p) not in bb_ids and p.requires_grad]
        optimizer = torch.optim.AdamW(
            [
                {"params": bb_params, "lr": base_lr * backbone_lr_mult},
                {"params": other_params, "lr": base_lr},
            ],
            weight_decay=train_cfg["weight_decay"],
        )
        print(
            f"Param groups: backbone lr={base_lr * backbone_lr_mult:g} "
            f"(n={len(bb_params)}), head lr={base_lr:g} (n={len(other_params)})",
            flush=True,
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=base_lr,
            weight_decay=train_cfg["weight_decay"],
        )
    scheduler = build_scheduler(optimizer, train_cfg)
    scaler = GradScaler(enabled=device.type == "cuda")

    dice_metric = DiceMetric(include_background=False, reduction="mean")
    post_pred = Compose([AsDiscrete(argmax=True, to_onehot=2)])
    post_label = Compose([AsDiscrete(to_onehot=2)])

    exp_dir = Path("outputs_final") / cfg["experiment_name"]
    ckpt_dir = exp_dir / "checkpoints"
    log_dir = Path("logs") / cfg["experiment_name"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(str(log_dir))
    best_dice = -1.0

    print(f"Experiment: {cfg['experiment_name']}")
    print(f"Device: {device}")
    print(f"Train cases: {len(train_files)}")
    print(f"Val cases: {len(val_files)}")
    print(f"Steps/epoch: {len(train_loader)}")
    print(f"ROI size: {tuple(train_cfg['roi_size'])}")
    print(f"num_crop_samples: {num_crop_samples}")
    print(f"val_every: {val_every}")
    print(f"in_process_val: {in_process_val}")
    print(f"use_compile: {train_cfg.get('use_compile', False)}")
    print(f"use_tf32: {train_cfg.get('use_tf32', True)}")
    print(f"loss: {train_cfg.get('loss', 'dice_ce')}")

    unfreeze_epoch = int(train_cfg.get("unfreeze_epoch", 0) or 0)

    for epoch in range(1, train_cfg["epochs"] + 1):
        if unfreeze_epoch > 0 and epoch == unfreeze_epoch:
            n_prev = sum(p.numel() for p in model.parameters() if p.requires_grad)
            for name, p in raw_model(model).named_parameters():
                p.requires_grad = True
            # Keep MedicalNet/Swin trunk frozen; keep projectors trainable.
            bb = getattr(raw_model(model), "aux_encoder", None) or getattr(
                raw_model(model), "backbone", None
            )
            if bb is not None and bool(cfg["model"].get("freeze_mednet", cfg["model"].get("freeze_aux", True))):
                for name, p in bb.named_parameters():
                    if "proj" in name:
                        p.requires_grad = True
                    else:
                        p.requires_grad = False
            n_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(
                f"[unfreeze] epoch={epoch}: trainable {n_prev/1e6:.3f}M -> {n_now/1e6:.3f}M",
                flush=True,
            )

        model.train()
        epoch_loss = 0.0
        epoch_t0 = time.perf_counter()

        for step, batch in enumerate(train_loader, start=1):
            images = batch["image"].float().to(device, non_blocking=True)
            labels = batch["label"].long().to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                outputs = model(images)
                loss = compute_loss(
                    outputs,
                    labels,
                    dice_ce,
                    tversky,
                    tversky_weight,
                    aux_weights,
                    hd=hd_loss,
                    hd_weight=hd_weight,
                )
                if kd_teachers and kd_weight > 0:
                    student = outputs["main"] if isinstance(outputs, dict) else outputs
                    with torch.no_grad():
                        teacher = None
                        for tmodel, w in kd_teachers:
                            to = tmodel(images)
                            to = to["main"] if isinstance(to, dict) else to
                            teacher = w * to if teacher is None else teacher + w * to
                    assert teacher is not None
                    if teacher.shape[-3:] != student.shape[-3:]:
                        teacher = F.interpolate(
                            teacher, size=student.shape[-3:], mode="trilinear", align_corners=False
                        )
                    # Mean over N,C,D,H,W — batchmean over-counts voxel dims.
                    kd = F.kl_div(
                        F.log_softmax(student / kd_temp, dim=1),
                        F.softmax(teacher / kd_temp, dim=1),
                        reduction="none",
                    ).mean() * (kd_temp * kd_temp)
                    loss = loss + kd_weight * kd

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            if torch.isfinite(loss):
                epoch_loss += float(loss.item())
            else:
                print(f"[warn] non-finite loss at epoch {epoch} step {step}", flush=True)

        if scheduler is not None:
            scheduler.step()

        epoch_loss /= max(step, 1)
        train_sec = time.perf_counter() - epoch_t0
        writer.add_scalar("train/loss", epoch_loss, epoch)
        writer.add_scalar("train/epoch_sec", train_sec, epoch)
        writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        run_val = (epoch % val_every == 0) or (epoch == train_cfg["epochs"])
        mean_dice = -1.0
        val_sec = 0.0

        if run_val:
            val_t0 = time.perf_counter()
            if in_process_val:
                mean_dice = validate(
                    model,
                    val_loader,
                    device,
                    train_cfg,
                    dice_metric,
                    post_pred,
                    post_label,
                )
            else:
                mean_dice = run_validate_subprocess(
                    model,
                    cfg,
                    ckpt_dir,
                    config_path,
                    device,
                )
            val_sec = time.perf_counter() - val_t0
            writer.add_scalar("val/dice", mean_dice, epoch)
            writer.add_scalar("val/epoch_sec", val_sec, epoch)

        if run_val:
            print(
                f"Epoch {epoch:03d}/{train_cfg['epochs']} | "
                f"loss: {epoch_loss:.4f} | "
                f"val Dice: {mean_dice:.4f} | "
                f"train: {train_sec:.1f}s | val: {val_sec:.1f}s",
                flush=True,
            )
        else:
            print(
                f"Epoch {epoch:03d}/{train_cfg['epochs']} | "
                f"loss: {epoch_loss:.4f} | val skipped | "
                f"train: {train_sec:.1f}s",
                flush=True,
            )

        if epoch % save_every == 0 or epoch == train_cfg["epochs"]:
            torch.save(model_state_dict(model), ckpt_dir / "latest.pt")

        if run_val and mean_dice > best_dice:
            best_dice = mean_dice
            torch.save(model_state_dict(model), ckpt_dir / "best.pt")
            print(f"Saved best model: Dice = {best_dice:.4f}")

    writer.close()
    print(f"Finished. Best Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
