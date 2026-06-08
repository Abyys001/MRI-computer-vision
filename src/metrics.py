"""Segmentation metrics and clinical analytics for cardiac MRI."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
CLASS_NAMES = {0: "background", 1: "rv", 2: "myocardium", 3: "lv"}


def dice_score_per_class(
    pred: torch.Tensor | np.ndarray,
    target: torch.Tensor | np.ndarray,
    num_classes: int = 4,
    smooth: float = 1e-6,
) -> dict[str, float]:
    if isinstance(pred, torch.Tensor):
        pred = pred.detach().cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()

    scores: dict[str, float] = {}
    for cls in range(num_classes):
        pred_mask = pred == cls
        target_mask = target == cls
        intersection = np.logical_and(pred_mask, target_mask).sum()
        union = pred_mask.sum() + target_mask.sum()
        dice = (2.0 * intersection + smooth) / (union + smooth)
        scores[CLASS_NAMES.get(cls, str(cls))] = float(dice)
    return scores


def mean_foreground_dice(dice_scores: dict[str, float]) -> float:
    foreground = [dice_scores.get(name, 0.0) for name in ("rv", "myocardium", "lv")]
    return float(np.mean(foreground))


def compute_batch_dice(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 4,
) -> dict[str, float]:
    preds = torch.argmax(logits, dim=1)
    batch_scores = []
    for pred, target in zip(preds, targets):
        batch_scores.append(dice_score_per_class(pred, target, num_classes=num_classes))
    aggregated: dict[str, list[float]] = {name: [] for name in CLASS_NAMES.values()}
    for score in batch_scores:
        for key, value in score.items():
            aggregated[key].append(value)
    return {key: float(np.mean(values)) if values else 0.0 for key, values in aggregated.items()}


def mask_volume_ml(mask: np.ndarray, class_id: int, voxel_spacing: tuple[float, float, float]) -> float:
    """Compute structure volume in milliliters from a 2D mask slice."""
    sx, sy, sz = voxel_spacing
    voxel_volume_mm3 = sx * sy * sz
    pixel_count = int(np.sum(mask == class_id))
    return float(pixel_count * voxel_volume_mm3 / 1000.0)


def aggregate_patient_volumes(
    masks: list[np.ndarray],
    voxel_spacing: tuple[float, float, float],
    lv_class: int = 3,
    rv_class: int = 1,
) -> dict[str, float]:
    lv_vol = sum(mask_volume_ml(m, lv_class, voxel_spacing) for m in masks)
    rv_vol = sum(mask_volume_ml(m, rv_class, voxel_spacing) for m in masks)
    return {"lv_volume_ml": lv_vol, "rv_volume_ml": rv_vol}


def ejection_fraction(lv_edv_ml: float, lv_esv_ml: float) -> float:
    if lv_edv_ml <= 0:
        return 0.0
    return float((lv_edv_ml - lv_esv_ml) / lv_edv_ml * 100.0)


def estimate_myocardial_wall_thickness(
    mask: np.ndarray,
    myo_class: int = 2,
    lv_class: int = 3,
) -> float:
    """Estimate wall thickness on a single slice using distance transform approximation."""
    from scipy import ndimage

    myo = mask == myo_class
    lv = mask == lv_class
    if not myo.any() or not lv.any():
        return 0.0

    lv_dist = ndimage.distance_transform_edt(~lv)
    thickness_values = lv_dist[myo]
    if thickness_values.size == 0:
        return 0.0
    return float(np.median(thickness_values))


def compute_clinical_metrics(
    ed_masks: list[np.ndarray],
    es_masks: list[np.ndarray],
    voxel_spacing: tuple[float, float, float],
    mid_slice_ed: np.ndarray | None = None,
) -> dict[str, Any]:
    ed_volumes = aggregate_patient_volumes(ed_masks, voxel_spacing)
    es_volumes = aggregate_patient_volumes(es_masks, voxel_spacing)

    lv_edv = ed_volumes["lv_volume_ml"]
    lv_esv = es_volumes["lv_volume_ml"]
    ef = ejection_fraction(lv_edv, lv_esv)

    mwt = 0.0
    if mid_slice_ed is not None:
        mwt = estimate_myocardial_wall_thickness(mid_slice_ed)

    return {
        "lv_edv_ml": round(lv_edv, 2),
        "lv_esv_ml": round(lv_esv, 2),
        "rv_edv_ml": round(ed_volumes["rv_volume_ml"], 2),
        "rv_esv_ml": round(es_volumes["rv_volume_ml"], 2),
        "ejection_fraction_pct": round(ef, 2),
        "myocardial_wall_thickness_mm": round(mwt, 2),
    }


def logits_to_mask(logits: torch.Tensor) -> np.ndarray:
    return torch.argmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
