"""FastAPI service for cardiac MRI segmentation and clinical analytics."""

from __future__ import annotations

import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.config import device_label, load_config, resolve_device
from src.dataset import resolve_patient_dir
from src.inference import load_model, run_patient_inference, run_single_file_inference

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
STATIC_DIR = Path(__file__).resolve().parent / "static"

config: dict[str, Any] = {}
device: torch.device = torch.device("cpu")
checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_model.pt"
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load config and model once at startup (avoids reload/import side effects)."""
    global config, device, checkpoint_path, model

    config = load_config(CONFIG_PATH)
    device = resolve_device(config["training"]["device"], warn_on_fallback=False)
    checkpoint_path = PROJECT_ROOT / config["paths"]["best_model"]
    model = None

    if checkpoint_path.exists():
        model = load_model(checkpoint_path, config, device)

    print("Dashboard:    http://localhost:8000")
    print("Presentation: http://localhost:8000/presentation")
    print("Health check: http://localhost:8000/api/health")
    print(f"Inference device: {device_label(device)}")
    if model is None:
        print("NOTE: Model not loaded. Train first: python -m src.train --config configs/config.yaml")

    yield


app = FastAPI(
    title="Cardiac MRI Segmentation API",
    description="U-Net based ACDC segmentation with clinical analytics",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {"message": "Cardiac MRI API is running. Place index.html in api/static/"}


@app.get("/presentation")
async def presentation():
    page_path = STATIC_DIR / "presentation.html"
    if page_path.exists():
        return FileResponse(page_path)
    raise HTTPException(status_code=404, detail="presentation.html not found")


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "device": device_label(device),
        "checkpoint": str(checkpoint_path),
    }


@app.post("/api/segment")
async def segment(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint not found. Train the model and save to checkpoints/best_model.pt",
        )

    if not file.filename or not (file.filename.endswith(".nii.gz") or file.filename.endswith(".nii")):
        raise HTTPException(status_code=400, detail="Upload a .nii or .nii.gz file")

    suffix = ".nii.gz" if file.filename.endswith(".nii.gz") else ".nii"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = run_single_file_inference(model, tmp_path, config, device)
        return {
            "status": "success",
            "file": file.filename,
            "voxel_spacing": result["voxel_spacing"],
            "mid_slice_index": result["mid_slice_index"],
            "volumes": result["volumes"],
            "dice_scores": result["dice_scores"],
            "overlay_png_base64": result["overlay_png_base64"],
            "mask_png_base64": result["mask_png_base64"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/api/segment/patient")
async def segment_patient(patient_dir: str):
    if model is None:
        raise HTTPException(status_code=503, detail="Model checkpoint not loaded")

    resolved = resolve_patient_dir(patient_dir, config)
    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail=f"Patient directory not found in database/training or database/testing: {patient_dir}",
        )
    patient_path = PROJECT_ROOT / resolved

    try:
        result = run_patient_inference(model, patient_path, config, device, ground_truth=True)
        return {
            "status": "success",
            "patient_id": result["patient_id"],
            "clinical_metrics": result["clinical_metrics"],
            "dice_scores": result.get("dice_scores"),
            "mid_slice_index": result["mid_slice_index"],
            "overlay_png_base64": result["overlay_png_base64"],
            "mask_png_base64": result["mask_png_base64"],
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
