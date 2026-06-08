"""Tests for dataset utilities."""

from pathlib import Path

import numpy as np
import pytest

from src.dataset import normalize_intensity, resolve_nifti_file, split_patients


def test_normalize_intensity_range():
    image = np.array([[0, 50, 100], [150, 200, 255]], dtype=np.float32)
    normalized = normalize_intensity(image, p_low=0, p_high=100)
    assert normalized.min() >= 0.0
    assert normalized.max() <= 1.0


def test_resolve_nifti_file_rejects_empty_file(tmp_path: Path):
    empty = tmp_path / "scan.nii"
    empty.write_bytes(b"")
    assert resolve_nifti_file(empty) is None


def test_resolve_nifti_file_reads_folder_wrapped_export(tmp_path: Path):
    wrapped = tmp_path / "patient001_frame01_gt.nii"
    wrapped.mkdir()
    inner = wrapped / "mask_inner.nii"
    inner.write_bytes(b"\x00" * 64)
    assert resolve_nifti_file(wrapped) is None


def test_resolve_nifti_file_accepts_real_training_sample():
    sample = Path("database/training/patient001/patient001_frame01.nii")
    if not sample.exists():
        pytest.skip("ACDC training data not available")
    resolved = resolve_nifti_file(sample)
    assert resolved is not None
    assert resolved.is_file()
    assert resolved.suffix == ".nii"


def test_split_patients_no_leakage():
    patient_ids = [f"patient{i:03d}" for i in range(1, 11)]
    train, val, test = split_patients(patient_ids, train_ratio=0.8, val_ratio=0.1, seed=42)
    assert len(set(train) & set(val)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(val) & set(test)) == 0
    assert len(train) + len(val) + len(test) == 10
