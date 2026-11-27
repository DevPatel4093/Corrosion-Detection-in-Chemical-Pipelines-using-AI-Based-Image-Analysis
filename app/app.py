"""Streamlit interface for chemical pipeline defect inspection."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pipeline_inspection.data.dataset_preparation import load_dataset_config
from pipeline_inspection.explainability.gradcam import load_gradcam_config
from pipeline_inspection.services.inference import (
    append_prediction_history,
    load_classifier,
    predict_uploaded_image,
    read_prediction_history,
)
from pipeline_inspection.training.pipeline import load_training_config


DEFAULT_HISTORY_PATH = PROJECT_ROOT / "artifacts" / "reports" / "prediction_history.csv"


st.set_page_config(page_title="Pipeline Defect Inspection", page_icon="PI", layout="wide", initial_sidebar_state="expanded")


@st.cache_resource(show_spinner=False)
def get_model(model_path: str):
    """Cache the deserialized Keras model between Streamlit reruns."""
    return load_classifier(Path(model_path))


@st.cache_data(show_spinner=False)
def load_app_configs():
    """Load static project configuration once per Streamlit session."""
    return (
        load_dataset_config(PROJECT_ROOT / "configs" / "dataset.yaml"),
        load_training_config(PROJECT_ROOT / "configs" / "training.yaml"),
        load_gradcam_config(PROJECT_ROOT / "configs" / "explainability.yaml"),
    )


def discover_checkpoint() -> str:
    """Offer the newest completed checkpoint as a convenient local default."""
    checkpoints = sorted((PROJECT_ROOT / "artifacts" / "models").glob("*/best_model.keras"), key=lambda path: path.stat().st_mtime, reverse=True)
    return str(checkpoints[0]) if checkpoints else ""


def render_styles() -> None:
    """Apply compact, inspection-oriented styling without replacing Streamlit controls."""
    st.markdown(
        """
        <style>
        .block-container { max-width: 1440px; padding-top: 1.5rem; padding-bottom: 2rem; }
        .inspection-title { font-size: 2rem; font-weight: 700; color: #123b4a; margin-bottom: 0.15rem; }
        .inspection-subtitle { color: #51646b; margin-bottom: 1.25rem; }
        .result-label { color: #51646b; font-size: 0.85rem; font-weight: 600; text-transform: uppercase; }
        .result-value { color: #123b4a; font-size: 1.65rem; font-weight: 700; margin-bottom: 0.7rem; }
        [data-testid="stFileUploader"] { border: 1px dashed #6d9a9c; border-radius: 6px; padding: 0.75rem; }
        @media (max-width: 720px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .inspection-title { font-size: 1.55rem; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the responsive inspection workflow and local prediction history."""
    render_styles()
    dataset_config, training_config, gradcam_config = load_app_configs()
    st.markdown('<div class="inspection-title">Pipeline Defect Inspection</div>', unsafe_allow_html=True)
    st.markdown('<div class="inspection-subtitle">Inspection workspace for chemical pipeline surfaces.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("Model")
        model_path_input = st.text_input(
            "Checkpoint path",
            value=st.session_state.get("model_path", discover_checkpoint()),
            placeholder="artifacts/models/<run-name>/best_model.keras",
        )
        st.session_state.model_path = model_path_input
        model_path = Path(model_path_input) if model_path_input else None
        if model_path and model_path.is_file():
            st.success("Checkpoint ready")
        else:
            st.warning("Select a completed `best_model.keras` checkpoint to predict.")
        st.divider()

    uploaded_file = st.file_uploader("Pipeline surface image", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        render_history()
        return

    image_bytes = uploaded_file.getvalue()
    upload_token = f"{uploaded_file.name}:{hashlib.sha256(image_bytes).hexdigest()}"
    preview_column, analysis_column = st.columns((1.1, 1), gap="large")
    with preview_column:
        st.subheader("Uploaded image")
        st.image(image_bytes, caption=uploaded_file.name, use_container_width=True)
    with analysis_column:
        st.subheader("Prediction")
        predict_disabled = not (model_path and model_path.is_file())
        if st.button("Predict defect", type="primary", use_container_width=True, disabled=predict_disabled):
            try:
                with st.spinner("Analyzing surface condition..."):
                    result = predict_uploaded_image(
                        model=get_model(str(model_path.resolve())),
                        model_path=model_path,
                        image_bytes=image_bytes,
                        dataset_config=dataset_config,
                        image_size=training_config.image_size,
                        gradcam_config=gradcam_config,
                    )
                    append_prediction_history(DEFAULT_HISTORY_PATH, uploaded_file.name, image_bytes, result)
                st.session_state.last_result = result
                st.session_state.last_upload_token = upload_token
            except Exception as error:
                st.error(f"Prediction could not be completed: {error}")

        result = st.session_state.get("last_result")
        if result is not None and st.session_state.get("last_upload_token") == upload_token:
            st.markdown('<div class="result-label">Detected condition</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="result-value">{result.predicted_class}</div>', unsafe_allow_html=True)
            st.metric("Confidence", f"{result.confidence:.1%}")
            st.progress(int(round(result.confidence * 100)))
            probabilities = pd.DataFrame(
                [{"Class": name, "Confidence": score} for name, score in result.class_probabilities.items()]
            ).sort_values("Confidence", ascending=False)
            st.dataframe(
                probabilities.style.format({"Confidence": "{:.1%}"}),
                hide_index=True,
                use_container_width=True,
            )

    result = st.session_state.get("last_result")
    if result is not None and st.session_state.get("last_upload_token") == upload_token:
        st.divider()
        heatmap_tab, overlay_tab, history_tab = st.tabs(
            ["Grad-CAM heatmap", "Overlay", "Prediction history"]
        )

        with heatmap_tab:
            st.image(
                result.heatmap,
                caption="Warmer colors indicate stronger positive contributions to the predicted class.",
                width=650,
            )

        with overlay_tab:
            st.image(
                result.overlay,
                caption="Grad-CAM overlay on the original image. This is not defect segmentation.",
                width=650,
            )

        with history_tab:
            render_history()
    else:
        render_history()


def render_history() -> None:
    """Render a compact newest-first table of local predictions."""
    st.divider()
    st.subheader("Prediction history")
    history = read_prediction_history(DEFAULT_HISTORY_PATH)
    if not history:
        st.info("No local predictions recorded yet.")
        return
    history_frame = pd.DataFrame(history).drop(columns=["image_sha256"], errors="ignore")
    history_frame["confidence"] = pd.to_numeric(history_frame["confidence"], errors="coerce")
    st.dataframe(
        history_frame.style.format({"confidence": "{:.1%}"}),
        hide_index=True,
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
