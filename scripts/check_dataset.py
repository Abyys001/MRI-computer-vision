"""Check ACDC dataset readiness before training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.dataset import diagnose_training_data, get_train_dir, validate_training_data


def main() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "config.yaml")
    train_dir = get_train_dir(config)
    report = diagnose_training_data(train_dir)

    print(json.dumps(report, indent=2, ensure_ascii=False))

    try:
        validate_training_data(train_dir)
        print("\nOK: Dataset is ready for training.")
    except RuntimeError as exc:
        print(f"\nNOT READY: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
