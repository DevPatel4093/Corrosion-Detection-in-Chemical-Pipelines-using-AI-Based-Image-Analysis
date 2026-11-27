"""Evaluate one saved model against the held-out test split and save report artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import load_dataset_config
from pipeline_inspection.evaluation.pipeline import predict_test_set, save_evaluation_artifacts
from pipeline_inspection.training.pipeline import load_training_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path, help="Path to a completed run's best_model.keras.")
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--training-config", type=Path, default=PROJECT_ROOT / "configs" / "training.yaml")
    parser.add_argument("--output-dir", type=Path, help="New directory for evaluation artifacts.")
    parser.add_argument("--max-misclassified", type=int, default=24)
    args = parser.parse_args()

    if args.max_misclassified < 1:
        parser.error("--max-misclassified must be at least 1.")
    dataset_config = load_dataset_config(args.dataset_config)
    training_config = load_training_config(args.training_config)
    result = predict_test_set(args.model_path, dataset_config, training_config.image_size, training_config.batch_size)
    output_directory = args.output_dir or args.model_path.parent / "evaluation"
    summary = save_evaluation_artifacts(result, output_directory, args.max_misclassified)
    print(f"Evaluation saved to: {output_directory}")
    print(f"Accuracy: {summary['accuracy']:.4f}")
    print(f"Macro F1: {summary['macro_f1_score']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
