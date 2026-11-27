"""Train the selected EfficientNetB0 transfer-learning classifier."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "artifacts" / ".matplotlib"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import load_dataset_config
from pipeline_inspection.training.pipeline import load_training_config, train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--training-config", type=Path, default=PROJECT_ROOT / "configs" / "training.yaml")
    parser.add_argument("--artifacts-root", type=Path, default=PROJECT_ROOT / "artifacts" / "models")
    parser.add_argument("--run-name", help="Optional unique name for this training run.")
    args = parser.parse_args()

    run_directory = train(
        dataset_config=load_dataset_config(args.dataset_config),
        training_config=load_training_config(args.training_config),
        artifacts_root=args.artifacts_root,
        run_name=args.run_name,
    )
    print(f"Training complete. Best model: {run_directory / 'best_model.keras'}")
    print(f"TensorBoard logs: {run_directory / 'tensorboard'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
