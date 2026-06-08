"""Evaluate trained model on test set and generate reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from src.config import load_config, resolve_device
from src.dataset import create_dataloaders
from src.metrics import CLASS_NAMES, compute_batch_dice, mean_foreground_dice
from src.model import build_model


def create_overlay(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colors = {
        1: np.array([220, 60, 60]),
        2: np.array([50, 200, 100]),
        3: np.array([60, 120, 240]),
    }
    base = np.stack([image, image, image], axis=-1)
    overlay = base.copy()
    for cls, color in colors.items():
        region = mask == cls
        overlay[region] = (alpha * color + (1 - alpha) * overlay[region]).astype(np.uint8)
    return overlay


@torch.no_grad()
def evaluate_model(model, loader, device: str) -> dict:
    model.eval()
    all_dice: dict[str, list[float]] = {name: [] for name in CLASS_NAMES.values()}
    foreground_scores: list[float] = []
    samples_saved = 0

    output_dir = Path("outputs/samples")
    output_dir.mkdir(parents=True, exist_ok=True)

    for images, masks, metas in tqdm(loader, desc="Evaluate"):
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        batch_dice = compute_batch_dice(logits, masks, num_classes=logits.shape[1])
        for key, value in batch_dice.items():
            all_dice[key].append(value)
        foreground_scores.append(mean_foreground_dice(batch_dice))

        if samples_saved < 5:
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            imgs = images.cpu().numpy()
            for i in range(min(len(metas), 5 - samples_saved)):
                img = (imgs[i, 0] * 255).astype(np.uint8)
                pred = preds[i]
                overlay = create_overlay(img, pred)
                patient = metas[i]["patient_id"]
                frame = metas[i]["frame_type"]
                slice_idx = metas[i]["slice_idx"]
                out_path = output_dir / f"{patient}_{frame}_slice{slice_idx:03d}.png"
                plt.imsave(out_path, overlay)
                samples_saved += 1

    report = {
        "mean_foreground_dice": float(np.mean(foreground_scores)) if foreground_scores else 0.0,
        "per_class_dice": {
            key: float(np.mean(values)) if values else 0.0 for key, values in all_dice.items()
        },
        "num_samples": len(foreground_scores),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate cardiac MRI U-Net")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/best_model.pt")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(config["training"]["device"])

    _, _, test_loader = create_dataloaders(config, device=device)
    if len(test_loader.dataset) == 0:
        raise RuntimeError("No test samples found. Add ACDC data or adjust split ratios.")

    model = build_model(config).to(device)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    report = evaluate_model(model, test_loader, device)
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Report saved to {report_path}")


if __name__ == "__main__":
    main()
