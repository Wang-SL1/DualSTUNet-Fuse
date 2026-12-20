# DualSTUNet-Fuse

DualSTUNet-Fuse segments the left atrial cavity in single-channel 3D late gadolinium enhancement MRI. A task-specific 3D U-Net with DualPath encoding and HDUX residual blocks runs alongside a pretrained STU-Net-S. A learned global coefficient and a spatial gate combine their voxelwise class probabilities.

**Research use only.** This repository covers the CARE left atrium experiment. It contains code and configurations. You must supply the images, case lists and checkpoints separately.

| Goal | Entry point | Labels | Output |
|---|---|---|---|
| [Segment new scans](#segment-new-scans) | `predict.py` | No | Full-size NIfTI masks |
| [Evaluate a checkpoint](#evaluate-a-checkpoint) | `scripts/eval_metrics_one.py` | Yes | Aggregate metrics in JSON |
| [Export validation masks](#export-validation-masks) | `scripts/predict_save_main_protocol.py` | Yes | Cropped NIfTI masks and protocol metadata |
| [Run final-stage fine-tuning](#run-final-stage-fine-tuning) | `train.py` | Yes | Best and latest checkpoints |

## Environment

Run commands from the repository root. The reference system used Python 3.10.8, PyTorch 2.1.2+cu118, MONAI 1.3.2 and MedIM 0.1.2. The inference and evaluation scripts select CUDA when available and otherwise use the CPU.

The following Linux setup targets the reference versions in a **new environment**. A clean installation and end-to-end validation are still pending.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install --no-deps medim==0.1.2
```

**Compatibility note.** MedIM 0.1.2 declares `torch>=2.4.0` and `pytest`. The reference environment used the older PyTorch build and lacked pytest. The last command skips dependency resolution for MedIM only. Expect `python -m pip check` to flag these two issues. Model construction and a CPU forward pass succeeded in the reference environment.

## Data and weights

Use data and weights you have permission to access. Obtain the data through the [CARE left atrium track](https://zmic.org.cn/care_2026/track_leftatrium/). Keep clinical data, case lists and weights outside version control.

For an example case ID `case_001`, use the following paths or edit the `data` section of the relevant YAML file.

| Input | Default path |
|---|---|
| MRI volume | `data/Dataset123_LA/imagesTr/case_001_0000.nii.gz` |
| Corresponding binary mask | `data/Dataset123_LA/labelsTr/case_001.nii.gz` |
| Training and validation IDs | `splits/train.txt` and `splits/val.txt` |
| IDs for new scans | `splits/infer.txt` |

Each list contains one case ID per line, without the modality suffix or extension. Use a separate list for new scans. For evaluation, use aligned image–mask pairs with positive labels indicating the left atrium.

**Final checkpoint.** Place a trusted copy at `checkpoints/full_dualft_best.pt`. No public download is currently available. Inference needs only this checkpoint. Verify the reference file with the following command.

```bash
echo 'a955052b27f808f6bbdf7803e04f9673b7cc2a1c22036267ae7f3fb34960b1a5  checkpoints/full_dualft_best.pt' | sha256sum -c -
```

The reference checkpoint contains 276 tensors. The current model adds one zero-initialized parameter, `fg_bias`. For this file, expect `miss=1 unexp=0`. Check any other mismatch before using the output.

## Segment new scans

Supply the MRI volumes and `splits/infer.txt`. The script scales intensities using the 0.5th and 99.5th percentiles, normalizes each volume and runs sliding-window inference with a 96 × 96 × 96 voxel window.

```bash
python predict.py \
  --config configs/dualstunet_fuse_inference.yaml \
  --ckpt checkpoints/full_dualft_best.pt \
  --split splits/infer.txt \
  --out_dir outputs_final/inference \
  --overlap 0.5 --sw_batch 4
```

Each output is a binary `<case_id>.nii.gz` mask on the input grid. This path takes the voxelwise argmax without foreground cropping or largest-component filtering. Use the evaluation script below to compute the study metrics.

## Evaluate a checkpoint

The evaluator reads `data.val_split` from the YAML file. It crops both image and label using the normalized image, runs inference without test-time augmentation by default and retains the largest 3D foreground component. It uses the source NIfTI voxel spacing for HD95.

```bash
python scripts/eval_metrics_one.py \
  --name full_dualft \
  --config configs/dualstunet_fuse_inference.yaml \
  --checkpoint checkpoints/full_dualft_best.pt \
  --overlap 0.5 --sw_batch 4 \
  --out_json results/metrics/full_dualft.json
```

The examples use four windows per batch to match the inference configuration. The standalone evaluator defaults to eight. The archived metrics record the overlap but omit the window batch size.

### Reference results

The original experiment used 104 training cases and 26 validation cases. The table reports the archived validation metrics with overlap 0.5, no test-time augmentation and largest-component filtering.

| Model | Dice ↑ | IoU ↑ | HD95 (mm) ↓ | Precision ↑ | Recall ↑ |
|---|---:|---:|---:|---:|---:|
| DualSTUNet-Fuse | 0.922603 | 0.856860 | 4.8062 | 0.924014 | 0.930184 |

These values come from the archived evaluation. A full rerun of the 26 cases with this repository remains pending.

## Export validation masks

This script reads the same labeled validation set. It saves masks on the **cropped grid** with the adjusted affine. The example writes metadata to `outputs_final/validation/prediction_protocol.json`.

```bash
python scripts/predict_save_main_protocol.py \
  --config configs/dualstunet_fuse_inference.yaml \
  --checkpoint checkpoints/full_dualft_best.pt \
  --out_dir outputs_final/validation/masks \
  --overlap 0.5 --sw_batch 4
```

## Run final-stage fine-tuning

The supplied configuration covers the final 30-epoch DualFT stage. It requires earlier SoftMix and HardFT checkpoints. Training those earlier stages from scratch is outside the current release.

1. Prepare the training and validation lists and corresponding image–mask pairs.
2. Obtain the [STU-Net-S pretrained weights](https://huggingface.co/ziyanhuang/STU-Net/blob/main/small_ep4k.model) and place them at `pretrained/stunet/small_ep4k.model`.
   Verify the file before continuing.

   ```bash
   echo 'f440f401bf4cac1d1d6f7c4635542ef057193a5f96c0b3c661a6179afeab7be6  pretrained/stunet/small_ep4k.model' | sha256sum -c -
   ```

3. Place the SoftMix checkpoint at `checkpoints/full_softmix_best.pt` and the HardFT checkpoint at `outputs_final/unet3d_swin_fusion_hardft/checkpoints/best.pt`.
4. Start with unused output paths. The commands below can overwrite existing checkpoints.

```bash
mkdir -p outputs_final
python scripts/inject_stunet_into_softmix.py \
  --softmix checkpoints/full_softmix_best.pt \
  --stunet outputs_final/unet3d_swin_fusion_hardft/checkpoints/best.pt \
  --out outputs_final/softmix_stu_hardft_init.pt
python train.py --config configs/unet3d_full_dualft.yaml
```

The helper inserts HardFT STU-Net tensors into the SoftMix state dictionary. The reconstructed initialization matched 276 target tensors by name and shape. Its identity with the original initialization file remains unverified.

Training validates every five epochs with overlap 0.625 and saves `best.pt` and `latest.pt` under `outputs_final/unet3d_full/checkpoints/`. The STU-Net parameter group starts at zero learning rate. The shared cosine scheduler gives it a small positive learning rate from epoch 4 onward.

## Acknowledgements

This project builds on [PyTorch](https://pytorch.org/), [MONAI](https://github.com/Project-MONAI/MONAI), [MedIM](https://github.com/uni-medical/MedIM) and [STU-Net](https://github.com/uni-medical/STU-Net). Please follow the original projects’ licenses and the data providers’ terms.
