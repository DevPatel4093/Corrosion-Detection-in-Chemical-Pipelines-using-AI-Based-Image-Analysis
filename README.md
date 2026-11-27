# Corrosion Detection in Chemical Pipelines

An end-to-end TensorFlow/Keras computer-vision project for classifying chemical pipeline surface conditions and defects. The system will combine a custom CNN, transfer learning, evaluation, Grad-CAM explanations, severity estimation, maintenance recommendations, report generation, and a Streamlit interface.

## Target Classes

1. Normal
2. Corrosion
3. Rust
4. Crack
5. Paint Damage
6. Surface Wear
7. Leakage

## Prerequisites

- Python 3.11 or later
- `pip` 23 or later
- A GPU with a compatible TensorFlow installation is optional but recommended for training

Create and activate a virtual environment, then install the project dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Project Structure

```text
Minor Project-II Project Files/
├── app/                         # Streamlit user interface (Phase 8)
│   ├── assets/                  # Static UI assets such as images and styling
│   └── components/              # Reusable Streamlit presentation components
├── artifacts/                   # Generated, non-source outputs; excluded from version control
│   ├── gradcam/                 # Saved Grad-CAM heatmaps and overlays
│   ├── metrics/                 # Evaluation metrics, confusion matrices, and summaries
│   ├── models/                  # Model checkpoints and exported Keras models
│   ├── plots/                   # Training and evaluation visualizations
│   └── reports/                 # Generated inspection reports
├── configs/                     # YAML configuration for data, models, and training runs
├── data/                        # Local dataset workspace; do not commit image data
│   ├── external/                # Source datasets kept in their original form
│   ├── interim/                 # Temporary, validated, or split data during preparation
│   ├── processed/               # Final model-ready datasets and metadata
│   └── raw/                     # Immutable incoming CPSD v2.0 image data
├── docs/                        # Project documentation, experiment notes, and deployment guides
├── logs/                        # Local runtime and training logs
├── notebooks/                   # Exploratory analysis and one-off experiments only
├── scripts/                     # Small command-line entry points for repeatable workflows
├── src/
│   └── pipeline_inspection/     # Importable production application package
│       ├── data/                # Dataset validation, preparation, and augmentation modules
│       ├── evaluation/          # Metrics, visualizations, and evaluation workflows
│       ├── explainability/      # Grad-CAM generation and visualization code
│       ├── models/              # Custom CNN and transfer-learning model factories
│       ├── services/            # Severity, recommendations, reports, and inference orchestration
│       ├── training/            # Training configuration, callbacks, and execution workflows
│       └── utils/               # Shared helpers with no domain-specific business logic
└── tests/                       # Automated tests mirroring the source package where useful
```

## Folder Responsibilities

Source code belongs under `src/pipeline_inspection`, which keeps it importable and prevents application code from being coupled to notebooks or Streamlit. `scripts` contains thin, repeatable entry points; the underlying logic remains in `src`. `configs` stores run settings separately from code, allowing experiments to be reproduced without editing Python files.

The `data` folders distinguish immutable inputs from temporary work and final model-ready outputs. The supplied dataset currently lives outside this project workspace and will be registered and prepared in the next phase without modifying the original files. `artifacts` and `logs` hold reproducible outputs and are intentionally separate from source code. `notebooks` are for exploration only; validated functionality graduates to `src` with tests.

## Required Libraries

| Library | Purpose |
| --- | --- |
| TensorFlow / Keras | CNN and transfer-learning model development, training, and inference |
| NumPy | Numerical arrays and tensor-adjacent data handling |
| Pandas | Dataset manifests, labels, and experiment tables |
| OpenCV | Image validation, preprocessing, and image operations |
| Pillow | Image file loading and format handling |
| scikit-learn | Data splitting and classification evaluation metrics |
| Matplotlib and Seaborn | Training, class distribution, and evaluation visualizations |
| PyYAML | Configuration-file parsing |
| Streamlit | Interactive deployment interface |
| ReportLab | PDF inspection-report generation |
| tqdm | Progress feedback for long-running local operations |
| pytest and Ruff | Automated testing and code-quality checks |

## Intended Workflow

```text
Dataset intake -> validation and class mapping -> preprocessing and augmentation
-> baseline CNN -> transfer-learning experiments -> evaluation and model selection
-> Grad-CAM explanations -> severity and maintenance services -> report generation
-> Streamlit deployment -> testing and documentation
```

Each workflow stage will write its outputs to a predictable location, record its configuration, and avoid changing the raw dataset. The final inference flow will be: image upload -> quality checks and preprocessing -> classification -> Grad-CAM -> severity estimate -> maintenance recommendation -> downloadable inspection report.

## Development Order

1. **Phase 1: Architecture** - Create the repository layout, documentation, and dependencies. Complete.
2. **Phase 2: Dataset preparation** - Inspect the supplied dataset, validate labels and image quality, create manifests, and define reproducible train/validation/test handling.
3. **Phase 3: Augmentation and input pipeline** - Implement configurable Keras preprocessing and training-only augmentation.
4. **Phase 4: Baseline CNN** - Build, train, and validate a custom CNN baseline.
5. **Phase 5: Transfer learning** - Implement and compare pretrained TensorFlow/Keras backbones.
6. **Phase 6: Evaluation** - Produce class-level metrics, confusion matrices, and error analysis.
7. **Phase 7: Explainable AI and services** - Add Grad-CAM, severity estimation, recommendations, and reports.
8. **Phase 8: Deployment** - Build and verify the Streamlit application.
9. **Phase 9: Final quality and documentation** - Add tests, reproducibility instructions, and final project documentation.

## Phase Status

Phases 1-9 have established the architecture, data-quality tooling, curation utilities, EDA scripts, EfficientNetB0 selection, training and evaluation pipelines, Grad-CAM explainability, and a responsive Streamlit inspection application. No training run or test-set evaluation has been performed in this environment. Await approval before beginning the next implementation phase.
