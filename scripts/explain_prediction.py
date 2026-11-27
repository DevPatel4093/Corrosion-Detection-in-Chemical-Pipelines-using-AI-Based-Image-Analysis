"""Generate Grad-CAM heatmaps and an explanation for one saved-model prediction."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import load_dataset_config
from pipeline_inspection.explainability.gradcam import load_gradcam_config, save_gradcam_artifacts
from pipeline_inspection.training.pipeline import load_training_config


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, type=Path, help="Path to the run's best_model.keras.")
    parser.add_argument("--image-path", required=True, type=Path, help="JPG, JPEG, or PNG image to explain.")
    parser.add_argument("--dataset-config", type=Path, default=PROJECT_ROOT / "configs" / "dataset.yaml")
    parser.add_argument("--training-config", type=Path, default=PROJECT_ROOT / "configs" / "training.yaml")
    parser.add_argument("--gradcam-config", type=Path, default=PROJECT_ROOT / "configs" / "explainability.yaml")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for this explanation's artifacts.")
    parser.add_argument("--class-index", type=int, help="Optionally explain a class other than the top prediction.")
    args = parser.parse_args()

    prediction = save_gradcam_artifacts(
        model_path=args.model_path,
        image_path=args.image_path,
        dataset_config=load_dataset_config(args.dataset_config),
        image_size=load_training_config(args.training_config).image_size,
        gradcam_config=load_gradcam_config(args.gradcam_config),
        output_directory=args.output_dir,
        class_index=args.class_index,
    )
    print(f"Prediction: {prediction['predicted_class']} ({prediction['confidence']:.1%})")
    print(f"Grad-CAM overlay: {args.output_dir / 'heatmap_overlay.png'}")
    print(f"Explanation: {args.output_dir / 'prediction_explanation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
