"""Training loop for cardiac MRI U-Net segmentation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from tqdm import tqdm

from src.config import device_label, load_config, resolve_device
from src.dataset import create_dataloaders
from src.losses import build_loss
from src.metrics import compute_batch_dice, mean_foreground_dice
from src.model import build_model


def set_seed(seed: int) -> None:
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    criterion,
    optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    dice_scores: list[float] = []

    for images, masks, _ in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        batch_dice = compute_batch_dice(logits, masks, num_classes=logits.shape[1])
        dice_scores.append(mean_foreground_dice(batch_dice))

    n = max(len(loader), 1)
    return total_loss / n, float(sum(dice_scores) / max(len(dice_scores), 1))


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader,
    criterion,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    dice_scores: list[float] = []

    for images, masks, _ in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        masks = masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()
        batch_dice = compute_batch_dice(logits, masks, num_classes=logits.shape[1])
        dice_scores.append(mean_foreground_dice(batch_dice))

    n = max(len(loader), 1)
    return total_loss / n, float(sum(dice_scores) / max(len(dice_scores), 1))


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_dice: float,
    config: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_dice": best_dice,
            "config": config,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cardiac MRI U-Net")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    import os

    config = load_config(args.config)
    set_seed(config["training"]["seed"])
    device = resolve_device(config["training"]["device"])
    if device.type == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)

    print(f"Training device: {device_label(device)}")

    train_loader, val_loader, test_loader = create_dataloaders(config, device=device)

    model = build_model(config).to(device)
    criterion = build_loss(config)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config["training"]["scheduler_factor"],
        patience=config["training"]["scheduler_patience"],
    )

    checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
    output_dir = Path(config["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "training_log.csv"

    best_dice = -1.0
    patience_counter = 0
    history: list[dict] = []

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["epoch", "train_loss", "train_dice", "val_loss", "val_dice", "lr"],
        )
        writer.writeheader()

        for epoch in range(1, config["training"]["epochs"] + 1):
            train_loss, train_dice = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_dice = validate(model, val_loader, criterion, device)
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(val_dice)

            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_dice": round(train_dice, 6),
                "val_loss": round(val_loss, 6),
                "val_dice": round(val_dice, 6),
                "lr": current_lr,
            }
            writer.writerow(row)
            history.append(row)

            print(
                f"Epoch {epoch:03d} | train_loss={train_loss:.4f} train_dice={train_dice:.4f} "
                f"| val_loss={val_loss:.4f} val_dice={val_dice:.4f}"
            )

            save_checkpoint(
                Path(config["paths"]["last_model"]),
                model,
                optimizer,
                epoch,
                best_dice,
                config,
            )

            if val_dice > best_dice:
                best_dice = val_dice
                patience_counter = 0
                save_checkpoint(
                    Path(config["paths"]["best_model"]),
                    model,
                    optimizer,
                    epoch,
                    best_dice,
                    config,
                )
            else:
                patience_counter += 1
                if patience_counter >= config["training"]["early_stopping_patience"]:
                    print(f"Early stopping at epoch {epoch}")
                    break

    summary = {
        "best_val_dice": best_dice,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "history": history,
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    print(f"Training complete. Best val Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
