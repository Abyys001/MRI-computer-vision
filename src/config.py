"""Configuration loading utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _try_directml_device() -> torch.device | None:
    try:
        import torch_directml
    except ImportError:
        return None
    return torch_directml.device()


def resolve_device(device_name: str = "auto", *, warn_on_fallback: bool = True) -> torch.device:
    """Pick the best available device: CUDA (NVIDIA) -> DirectML (AMD/Intel) -> CPU."""
    requested = (device_name or "auto").lower()

    def warn(message: str) -> None:
        if warn_on_fallback:
            print(message)

    if requested in {"auto", "gpu"}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        directml = _try_directml_device()
        if directml is not None:
            return directml
        warn(
            "WARNING: GPU requested but not available. Falling back to CPU.\n"
            "  - NVIDIA: install CUDA-enabled PyTorch\n"
            "  - AMD (e.g. RX 580): use Python 3.11/3.12 and run: pip install torch-directml"
        )
        return torch.device("cpu")

    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        warn("WARNING: CUDA not available. Falling back to CPU.")
        return torch.device("cpu")

    if requested == "directml":
        directml = _try_directml_device()
        if directml is not None:
            return directml
        warn("WARNING: DirectML not available. Falling back to CPU.")
        return torch.device("cpu")

    if requested == "cpu":
        return torch.device("cpu")

    return torch.device(device_name)


def device_label(device: torch.device | str) -> str:
    if isinstance(device, str):
        return device
    if device.type == "cuda":
        index = device.index if device.index is not None else 0
        try:
            return f"cuda ({torch.cuda.get_device_name(index)})"
        except Exception:
            return "cuda"
    return str(device)


def use_pin_memory(device: torch.device | str) -> bool:
    if isinstance(device, str):
        return device.startswith("cuda")
    return device.type == "cuda"
