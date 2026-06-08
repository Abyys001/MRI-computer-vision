"""ACDC dataset loader: NIfTI volumes to 2D slice tensors with augmentation."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

NIFTI_EXTENSIONS = (".nii.gz", ".nii")


def is_nifti_filename(name: str) -> bool:
    return name.endswith(NIFTI_EXTENSIONS)


def resolve_nifti_file(path: Path) -> Path | None:
    """Return a readable NIfTI path; supports normal files and folder-wrapped exports."""
    if path.is_file():
        if path.stat().st_size == 0:
            return None
        try:
            nib.load(str(path))
            return path
        except Exception:
            return None

    if path.is_dir():
        candidates = sorted(
            p for p in path.iterdir() if p.is_file() and is_nifti_filename(p.name)
        )
        for candidate in candidates:
            resolved = resolve_nifti_file(candidate)
            if resolved is not None:
                return resolved
    return None


@dataclass(frozen=True)
class SliceSample:
    patient_id: str
    frame_type: str  # "ED" or "ES"
    frame_idx: int
    slice_idx: int
    image_path: Path
    mask_path: Path
    voxel_spacing: tuple[float, float, float]


def parse_info_cfg(patient_dir: Path) -> dict[str, int]:
    info_path = patient_dir / "Info.cfg"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing Info.cfg in {patient_dir}")

    info: dict[str, str] = {}
    for line in info_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        info[key.strip()] = value.strip()

    return {
        "ed": int(info["ED"]),
        "es": int(info["ES"]),
    }


def discover_patient_dirs(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    return sorted([p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("patient")])


def mask_path_for_image(image_path: Path) -> Path:
    name = image_path.name
    for ext in NIFTI_EXTENSIONS:
        if name.endswith(ext):
            stem = name[: -len(ext)]
            return image_path.with_name(f"{stem}_gt{ext}")
    return image_path.with_name(f"{name}_gt")


def resolve_frame_files(
    patient_dir: Path,
    patient_id: str,
    frame_idx: int,
) -> tuple[Path | None, Path | None]:
    """Find image/mask pair supporting .nii, .nii.gz, and folder-wrapped exports."""
    for ext in NIFTI_EXTENSIONS:
        image_candidate = patient_dir / f"{patient_id}_frame{frame_idx:02d}{ext}"
        mask_candidate = patient_dir / f"{patient_id}_frame{frame_idx:02d}_gt{ext}"
        image_path = resolve_nifti_file(image_candidate)
        mask_path = resolve_nifti_file(mask_candidate)
        if image_path and mask_path:
            return image_path, mask_path
    return None, None


def discover_available_frames(patient_dir: Path) -> list[tuple[str, int]]:
    """Return usable (frame_label, frame_idx) pairs; skip missing ED/ES silently."""
    patient_id = patient_dir.name
    frames: list[tuple[str, int]] = []

    if (patient_dir / "Info.cfg").exists():
        try:
            info = parse_info_cfg(patient_dir)
            for label, idx in (("ED", info["ed"]), ("ES", info["es"])):
                image_path, mask_path = resolve_frame_files(patient_dir, patient_id, idx)
                if image_path and mask_path:
                    frames.append((label, idx))
            if frames:
                return frames
        except (FileNotFoundError, KeyError, ValueError):
            pass

    pattern = re.compile(rf"^{re.escape(patient_id)}_frame(\d+)(?:\.nii\.gz|\.nii)$")
    discovered: set[int] = set()
    for path in patient_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            discovered.add(int(match.group(1)))

    for idx in sorted(discovered):
        image_path, mask_path = resolve_frame_files(patient_dir, patient_id, idx)
        if image_path and mask_path:
            frames.append((f"frame{idx:02d}", idx))
    return frames


def build_slice_index(raw_dir: Path) -> list[SliceSample]:
    samples: list[SliceSample] = []
    for patient_dir in discover_patient_dirs(raw_dir):
        patient_id = patient_dir.name
        available_frames = discover_available_frames(patient_dir)
        if not available_frames:
            continue

        for frame_type, frame_idx in available_frames:
            image_path, mask_path = resolve_frame_files(patient_dir, patient_id, frame_idx)
            if not image_path or not mask_path:
                continue

            try:
                nii = nib.load(str(image_path))
                spacing = tuple(float(x) for x in nii.header.get_zooms()[:3])
                volume = np.asarray(nii.dataobj)
                mask_nii = nib.load(str(mask_path))
                _ = np.asarray(mask_nii.dataobj)
            except Exception:
                continue

            num_slices = volume.shape[2] if volume.ndim == 3 else 1
            for slice_idx in range(num_slices):
                samples.append(
                    SliceSample(
                        patient_id=patient_id,
                        frame_type=frame_type,
                        frame_idx=frame_idx,
                        slice_idx=slice_idx,
                        image_path=image_path,
                        mask_path=mask_path,
                        voxel_spacing=spacing,
                    )
                )
    return samples


def diagnose_training_data(train_dir: Path) -> dict[str, Any]:
    """Report what is present or missing in the training dataset."""
    patient_dirs = discover_patient_dirs(train_dir)
    missing_examples: list[str] = []
    wrapped_examples: list[str] = []
    patients_with_info = sum(1 for p in patient_dirs if (p / "Info.cfg").exists())
    patients_with_data = 0
    patients_skipped = 0
    wrapped_paths = 0

    for patient_dir in patient_dirs:
        for path in patient_dir.iterdir():
            if path.is_dir() and is_nifti_filename(path.name):
                wrapped_paths += 1
                if len(wrapped_examples) < 8:
                    wrapped_examples.append(str(path))

    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        available = discover_available_frames(patient_dir)
        if available:
            patients_with_data += 1
            continue

        patients_skipped += 1
        if len(missing_examples) < 8:
            if not (patient_dir / "Info.cfg").exists():
                missing_examples.append(f"{patient_id}: skipped (no Info.cfg and no frame pairs)")
            else:
                missing_examples.append(f"{patient_id}: skipped (no .nii/.nii.gz image+mask pairs)")

    all_samples = build_slice_index(train_dir)
    patient_ids = sorted({s.patient_id for s in all_samples})

    return {
        "train_dir": str(train_dir),
        "patient_folders": len(patient_dirs),
        "patients_with_info_cfg": patients_with_info,
        "patients_with_data": patients_with_data,
        "patients_skipped": patients_skipped,
        "patients_in_index": len(patient_ids),
        "total_slices": len(all_samples),
        "supported_extensions": list(NIFTI_EXTENSIONS),
        "wrapped_directory_paths": wrapped_paths,
        "wrapped_examples": wrapped_examples[:8],
        "missing_examples": missing_examples[:8],
    }


def validate_training_data(train_dir: Path) -> dict[str, Any]:
    report = diagnose_training_data(train_dir)
    if not train_dir.exists():
        raise RuntimeError(
            f"Training directory not found: {train_dir}\n"
            "Create it or set data.train_dir in configs/config.yaml."
        )
    if report["patient_folders"] == 0:
        raise RuntimeError(
            f"No patient folders found in {train_dir}\n"
            "Expected folders like patient001, patient002, ..."
        )
    if report["total_slices"] == 0:
        examples = "\n".join(f"  - {line}" for line in report["missing_examples"]) or "  - (no examples)"
        raise RuntimeError(
            "Dataset is empty: no usable NIfTI image/mask pairs were found.\n\n"
            f"Directory: {train_dir}\n"
            f"Patient folders: {report['patient_folders']}\n"
            f"With usable data: {report['patients_with_data']}\n"
            f"Skipped patients: {report['patients_skipped']}\n"
            f"Supported extensions: {', '.join(report['supported_extensions'])}\n\n"
            "Each patient folder needs matching image + _gt mask files, e.g.:\n"
            "  patient001_frame01.nii  +  patient001_frame01_gt.nii\n"
            "  (or the same names ending in .nii.gz)\n\n"
            f"Skipped examples:\n{examples}"
        )
    return report


def split_patients(
    patient_ids: list[str],
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    unique_ids = sorted(set(patient_ids))
    rng = random.Random(seed)
    rng.shuffle(unique_ids)

    n = len(unique_ids)
    if n == 0:
        return [], [], []

    n_train = max(1, int(n * train_ratio)) if n >= 3 else max(1, n - 2)
    n_val = max(1, int(n * val_ratio)) if n >= 3 else (1 if n > 1 else 0)
    if n_train + n_val >= n:
        n_val = 1 if n > 1 else 0
        n_train = n - n_val - (1 if n - n_val - n_train > 0 else 0)
        n_train = max(1, min(n_train, n - n_val))

    train_ids = unique_ids[:n_train]
    val_ids = unique_ids[n_train : n_train + n_val]
    test_ids = unique_ids[n_train + n_val :]
    if not test_ids and len(val_ids) > 1:
        test_ids = [val_ids.pop()]
    return train_ids, val_ids, test_ids


def normalize_intensity(image: np.ndarray, p_low: float = 1.0, p_high: float = 99.0) -> np.ndarray:
    img = image.astype(np.float32)
    lo = np.percentile(img, p_low)
    hi = np.percentile(img, p_high)
    if hi <= lo:
        lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    img = np.clip(img, lo, hi)
    img = (img - lo) / (hi - lo)
    return img.astype(np.float32)


def load_slice_from_nifti(path: Path, slice_idx: int) -> np.ndarray:
    resolved = resolve_nifti_file(path)
    if resolved is None:
        raise FileNotFoundError(f"Unreadable or missing NIfTI file: {path}")
    volume = np.asarray(nib.load(str(resolved)).dataobj)
    if volume.ndim == 2:
        return volume.astype(np.float32)
    return volume[:, :, slice_idx].astype(np.float32)


class ACDCDataset(Dataset):
    """2D slice dataset for ACDC cardiac MRI segmentation."""

    def __init__(
        self,
        samples: list[SliceSample],
        image_size: tuple[int, int] = (256, 256),
        augment: bool = False,
        percentile_low: float = 1.0,
        percentile_high: float = 99.0,
    ) -> None:
        self.samples = samples
        self.image_size = image_size
        self.augment = augment
        self.percentile_low = percentile_low
        self.percentile_high = percentile_high

    def __len__(self) -> int:
        return len(self.samples)

    def _apply_augmentation(self, image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask.unsqueeze(0)).squeeze(0)

        angle = random.uniform(-15, 15)
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask.unsqueeze(0).float(), angle, fill=0).squeeze(0).long()

        scale = random.uniform(0.9, 1.1)
        h, w = image.shape[-2:]
        new_h, new_w = int(h * scale), int(w * scale)
        image = TF.resize(image, [new_h, new_w], antialias=True)
        mask = TF.resize(mask.unsqueeze(0).float(), [new_h, new_w], interpolation=TF.InterpolationMode.NEAREST)
        mask = mask.squeeze(0).long()
        image = TF.center_crop(image, self.image_size)
        mask = TF.center_crop(mask.unsqueeze(0).float(), self.image_size).squeeze(0).long()
        return image, mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        sample = self.samples[index]
        image = load_slice_from_nifti(sample.image_path, sample.slice_idx)
        mask = load_slice_from_nifti(sample.mask_path, sample.slice_idx)
        mask = np.rint(mask).astype(np.int64)

        image = normalize_intensity(image, self.percentile_low, self.percentile_high)
        image_tensor = torch.from_numpy(image).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask).long()

        image_tensor = TF.resize(image_tensor, self.image_size, antialias=True)
        mask_tensor = TF.resize(
            mask_tensor.unsqueeze(0).float(),
            self.image_size,
            interpolation=TF.InterpolationMode.NEAREST,
        ).squeeze(0).long()

        if self.augment:
            image_tensor, mask_tensor = self._apply_augmentation(image_tensor, mask_tensor)

        meta = {
            "patient_id": sample.patient_id,
            "frame_type": sample.frame_type,
            "frame_idx": sample.frame_idx,
            "slice_idx": sample.slice_idx,
            "voxel_spacing": sample.voxel_spacing,
            "image_path": str(sample.image_path),
            "mask_path": str(sample.mask_path),
        }
        return image_tensor, mask_tensor, meta


def filter_samples_by_patients(samples: list[SliceSample], patient_ids: set[str]) -> list[SliceSample]:
    return [s for s in samples if s.patient_id in patient_ids]


def get_train_dir(config: dict[str, Any]) -> Path:
    data_cfg = config["data"]
    if "train_dir" in data_cfg:
        return Path(data_cfg["train_dir"])
    return Path(data_cfg.get("raw_dir", "database/training"))


def get_test_dir(config: dict[str, Any]) -> Path:
    return Path(config["data"].get("test_dir", "database/testing"))


def resolve_patient_dir(patient_id: str, config: dict[str, Any]) -> Path | None:
    for base in (get_train_dir(config), get_test_dir(config)):
        patient_path = base / patient_id
        if patient_path.is_dir():
            return patient_path
    return None


def create_dataloaders(
    config: dict[str, Any],
    device: torch.device | str | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_dir = get_train_dir(config)
    validate_training_data(train_dir)
    image_size = tuple(config["data"]["image_size"])
    seed = config["training"]["seed"]

    all_samples = build_slice_index(train_dir)
    patient_ids = [s.patient_id for s in all_samples]
    train_ids, val_ids, test_ids = split_patients(
        patient_ids,
        config["data"]["train_ratio"],
        config["data"]["val_ratio"],
        seed=seed,
    )

    train_samples = filter_samples_by_patients(all_samples, set(train_ids))
    val_samples = filter_samples_by_patients(all_samples, set(val_ids))
    test_samples = filter_samples_by_patients(all_samples, set(test_ids))

    train_ds = ACDCDataset(
        train_samples,
        image_size=image_size,
        augment=True,
        percentile_low=config["data"]["percentile_low"],
        percentile_high=config["data"]["percentile_high"],
    )
    val_ds = ACDCDataset(
        val_samples,
        image_size=image_size,
        augment=False,
        percentile_low=config["data"]["percentile_low"],
        percentile_high=config["data"]["percentile_high"],
    )
    test_ds = ACDCDataset(
        test_samples,
        image_size=image_size,
        augment=False,
        percentile_low=config["data"]["percentile_low"],
        percentile_high=config["data"]["percentile_high"],
    )

    from src.config import use_pin_memory

    num_workers = config["data"]["num_workers"]
    pin_memory = use_pin_memory(device) if device is not None else torch.cuda.is_available()
    loader_kwargs = {
        "batch_size": config["training"]["batch_size"],
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "persistent_workers": num_workers > 0,
    }

    def collate_fn(batch: list[tuple[torch.Tensor, torch.Tensor, dict[str, Any]]]):
        images, masks, metas = zip(*batch)
        return torch.stack(images), torch.stack(masks), list(metas)

    train_loader = DataLoader(train_ds, shuffle=True, collate_fn=collate_fn, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, collate_fn=collate_fn, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, collate_fn=collate_fn, **loader_kwargs)
    return train_loader, val_loader, test_loader
