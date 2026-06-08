"""Inference module: raw NIfTI volume to colored mask and clinical statistics."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from src.config import load_config, resolve_device
from src.dataset import (
    discover_available_frames,
    load_slice_from_nifti,
    mask_path_for_image,
    normalize_intensity,
    resolve_frame_files,
    resolve_nifti_file,
)
from src.metrics import CLASS_NAMES, compute_clinical_metrics, dice_score_per_class, logits_to_mask
from src.model import build_model

MASK_COLORS = {
    1: (220, 60, 60),    # RV - red
    2: (50, 200, 100),   # Myocardium - green
    3: (60, 120, 240),   # LV - blue
}


def load_model(checkpoint_path: Path, config: dict, device: str) -> torch.nn.Module:
    model = build_model(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def preprocess_slice(
    image: np.ndarray,
    image_size: tuple[int, int],
    percentile_low: float,
    percentile_high: float,
) -> torch.Tensor:
    image = normalize_intensity(image, percentile_low, percentile_high)
    tensor = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)
    tensor = TF.resize(tensor, image_size, antialias=True)
    return tensor


def create_colored_mask(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, color in MASK_COLORS.items():
        colored[mask == cls] = color
    return colored


def resize_to_shape(array: np.ndarray, shape: tuple[int, int], *, nearest: bool = False) -> np.ndarray:
    """Resize a 2D array to target (height, width)."""
    if array.shape == shape:
        return array
    tensor = torch.from_numpy(array.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    mode = TF.InterpolationMode.NEAREST if nearest else TF.InterpolationMode.BILINEAR
    resized = TF.resize(tensor, list(shape), interpolation=mode, antialias=not nearest)
    return resized.squeeze().numpy()


def align_image_and_mask(image: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ensure MRI slice and segmentation mask share the same 2D shape."""
    target = mask.shape
    if image.shape != target:
        image = resize_to_shape(image, target, nearest=False)
    if mask.shape != target:
        mask = np.rint(resize_to_shape(mask.astype(np.float32), target, nearest=True)).astype(np.int64)
    return image, mask


def create_overlay_image(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    image, mask = align_image_and_mask(image, mask)
    gray = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    base = np.stack([gray, gray, gray], axis=-1)
    overlay = base.astype(np.float32)
    for cls, color in MASK_COLORS.items():
        region = mask == cls
        overlay[region] = alpha * np.array(color) + (1 - alpha) * overlay[region]
    return overlay.astype(np.uint8)


def array_to_base64_png(array: np.ndarray) -> str:
    img = Image.fromarray(array)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@torch.no_grad()
def segment_volume_slices(
    model: torch.nn.Module,
    nifti_path: Path,
    config: dict,
    device: str,
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[float, float, float]]:
    image_size = tuple(config["data"]["image_size"])
    resolved = resolve_nifti_file(nifti_path)
    if resolved is None:
        raise FileNotFoundError(f"Unreadable NIfTI file: {nifti_path}")
    nii = nib.load(str(resolved))
    spacing = tuple(float(x) for x in nii.header.get_zooms()[:3])
    volume = np.asarray(nii.dataobj)
    num_slices = volume.shape[2] if volume.ndim == 3 else 1

    raw_slices: list[np.ndarray] = []
    pred_masks: list[np.ndarray] = []

    for slice_idx in range(num_slices):
        slice_img = load_slice_from_nifti(nifti_path, slice_idx)
        tensor = preprocess_slice(
            slice_img,
            image_size,
            config["data"]["percentile_low"],
            config["data"]["percentile_high"],
        ).to(device)
        logits = model(tensor)
        mask = logits_to_mask(logits)
        raw_slices.append(slice_img)
        pred_masks.append(mask)

    return raw_slices, pred_masks, spacing


def find_patient_frames(patient_dir: Path) -> dict[str, Path]:
    patient_id = patient_dir.name
    paths: dict[str, Path] = {}
    for label, frame_idx in discover_available_frames(patient_dir):
        image_path, _ = resolve_frame_files(patient_dir, patient_id, frame_idx)
        if image_path:
            key = label if label in ("ED", "ES") else label
            paths[key] = image_path
    if "ED" not in paths and paths:
        paths["ED"] = next(iter(paths.values()))
    if "ES" not in paths and len(paths) > 1:
        paths["ES"] = list(paths.values())[1]
    return paths


def run_patient_inference(
    model: torch.nn.Module,
    patient_dir: Path,
    config: dict,
    device: str,
    ground_truth: bool = False,
) -> dict[str, Any]:
    frames = find_patient_frames(patient_dir)
    patient_id = patient_dir.name
    alpha = config["inference"]["overlay_alpha"]

    if "ED" not in frames:
        raise FileNotFoundError(f"No usable MRI frames found for {patient_id}")

    ed_path = frames["ED"]
    es_path = frames.get("ES", ed_path)

    ed_raw, ed_masks, spacing = segment_volume_slices(model, ed_path, config, device)
    _, es_masks, _ = segment_volume_slices(model, es_path, config, device)

    mid_idx = len(ed_masks) // 2
    clinical = compute_clinical_metrics(
        ed_masks,
        es_masks,
        spacing,
        mid_slice_ed=ed_masks[mid_idx],
    )

    overlay = create_overlay_image(
        normalize_intensity(
            ed_raw[mid_idx],
            config["data"]["percentile_low"],
            config["data"]["percentile_high"],
        ),
        ed_masks[mid_idx],
        alpha=alpha,
    )

    result: dict[str, Any] = {
        "patient_id": patient_id,
        "clinical_metrics": clinical,
        "mid_slice_index": mid_idx,
        "overlay_png_base64": array_to_base64_png(overlay),
        "mask_png_base64": array_to_base64_png(create_colored_mask(ed_masks[mid_idx])),
    }

    if ground_truth:
        gt_path = mask_path_for_image(ed_path)
        resolved_gt = resolve_nifti_file(gt_path)
        if resolved_gt is not None:
            gt_slice = load_slice_from_nifti(resolved_gt, mid_idx)
            _, gt_aligned = align_image_and_mask(gt_slice.astype(np.float32), ed_masks[mid_idx])
            result["dice_scores"] = dice_score_per_class(ed_masks[mid_idx], gt_aligned.astype(np.int64))

    return result


@torch.no_grad()
def run_single_file_inference(
    model: torch.nn.Module,
    nifti_path: Path,
    config: dict,
    device: str,
) -> dict[str, Any]:
    alpha = config["inference"]["overlay_alpha"]
    raw_slices, pred_masks, spacing = segment_volume_slices(model, nifti_path, config, device)
    mid_idx = len(pred_masks) // 2

    volumes = {
        "lv_volume_ml": round(
            sum(int(np.sum(m == 3)) for m in pred_masks)
            * spacing[0] * spacing[1] * spacing[2] / 1000.0,
            2,
        ),
        "rv_volume_ml": round(
            sum(int(np.sum(m == 1)) for m in pred_masks)
            * spacing[0] * spacing[1] * spacing[2] / 1000.0,
            2,
        ),
    }

    norm_slice = normalize_intensity(
        raw_slices[mid_idx],
        config["data"]["percentile_low"],
        config["data"]["percentile_high"],
    )
    overlay = create_overlay_image(norm_slice, pred_masks[mid_idx], alpha=alpha)

    gt_path = mask_path_for_image(nifti_path)
    dice_scores = None
    resolved_gt = resolve_nifti_file(gt_path)
    if resolved_gt is not None:
        gt_slice = load_slice_from_nifti(resolved_gt, mid_idx)
        _, gt_aligned = align_image_and_mask(gt_slice.astype(np.float32), pred_masks[mid_idx])
        dice_scores = dice_score_per_class(pred_masks[mid_idx], gt_aligned.astype(np.int64))

    return {
        "file": str(nifti_path),
        "voxel_spacing": spacing,
        "mid_slice_index": mid_idx,
        "volumes": volumes,
        "dice_scores": dice_scores,
        "overlay_png_base64": array_to_base64_png(overlay),
        "mask_png_base64": array_to_base64_png(create_colored_mask(pred_masks[mid_idx])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cardiac MRI inference")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    parser.add_argument("--input", required=True, help="Path to .nii.gz or patient directory")
    parser.add_argument("--output", default="outputs/inference_result.json")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config["training"]["device"])
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = load_model(checkpoint_path, config, device)
    input_path = Path(args.input)

    if input_path.is_dir():
        result = run_patient_inference(model, input_path, config, device, ground_truth=True)
    else:
        result = run_single_file_inference(model, input_path, config, device)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: v for k, v in result.items() if k not in ("overlay_png_base64", "mask_png_base64")}
    serializable["has_images"] = "overlay_png_base64" in result
    output_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    print(json.dumps(serializable, indent=2))


if __name__ == "__main__":
    main()
