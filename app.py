
"""
AI-Based Handwritten Character Recognition
Streamlit Web Application
"""

from pathlib import Path
import sys

import numpy as np
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import CharacterPredictor, PredictionResult

try:
    from streamlit_drawable_canvas import st_canvas
    HAS_CANVAS = True
except ImportError:
    HAS_CANVAS = False


st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading trained CNN model...")
def get_predictor(model_key):
    return CharacterPredictor(model_name=model_key)


def render_prediction_results(original_display, result, caption):

    st.divider()
    st.subheader("Prediction Results")

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.subheader("Image & Preprocessing")

        image_col1, image_col2, image_col3 = st.columns(3)

        with image_col1:
            st.image(original_display, caption=caption, width="stretch")

        with image_col2:
            st.image(
                result.preprocess.annotated,
                caption="Detected Bounding Box",
                width="stretch",
            )

        with image_col3:
            st.image(
                result.preprocess.img_28x28,
                caption="28x28 CNN Input",
                width="stretch",
                clamp=True,
            )

    with col2:

        st.metric(
            "Predicted Character",
            result.predicted_char,
        )

        st.metric(
            "Confidence",
            f"{result.confidence_pct:.2f}%",
        )

        st.markdown("#### Top 3 Predictions")

        for rank, (char, confidence) in enumerate(result.top_k, start=1):

            st.write(
                f"**#{rank} — {char}: {confidence:.2f}%**"
            )

            st.progress(
                min(max(confidence / 100, 0), 1)
            )

        if result.confidence_pct < 60:
            st.warning(
                "Low confidence. Some characters look visually similar."
            )


def main():

    st.title("AI-Based Handwritten Character Recognition")

    st.markdown(
        "Recognize isolated handwritten English characters "
        "(A–Z, supported lowercase letters) and digits (0–9) "
        "using OpenCV preprocessing and a trained CNN."
    )

    # SIDEBAR SETTINGS

    with st.sidebar:

        st.header("Model Settings")

        model_choice = st.radio(
            "Select Recognition Mode",
            options=["emnist", "mnist"],
            format_func=lambda m: (
                "EMNIST Balanced (Letters + Digits)"
                if m == "emnist"
                else "MNIST (Digits 0–9)"
            ),
        )

        st.divider()

        st.subheader("Supported Characters")

        if model_choice == "emnist":
            st.caption(
                "Digits 0–9, uppercase A–Z and supported lowercase "
                "letters: a, b, d, e, f, g, h, n, q, r, t."
            )
        else:
            st.caption("Digits 0–9 only.")

        st.divider()

        st.subheader("Tips")

        st.markdown(
            "- Write one character at a time.\n"
            "- Use dark strokes and clear backgrounds.\n"
            "- Draw near the centre of the canvas."
        )

    # LOAD MODEL

    try:
        predictor = get_predictor(model_choice)

    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()

    # -----------------------------------------
    # SECTION 1: UPLOAD IMAGE
    # -----------------------------------------

    st.header("1. Upload Image")

    uploaded_file = st.file_uploader(
        "Upload a handwritten character",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )

    samples_dir = PROJECT_ROOT / "dataset" / "samples"

    sample_files = (
        sorted(samples_dir.glob("*.png"))
        if samples_dir.exists()
        else []
    )

    selected_sample = None

    if sample_files:

        with st.expander("Try a built-in sample"):

            sample_names = ["None"] + [
                p.name for p in sample_files
            ]

            chosen_name = st.selectbox(
                "Choose a sample image",
                sample_names,
            )

            if chosen_name != "None":
                selected_sample = samples_dir / chosen_name

    image_source = None
    display_image = None
    caption = ""

    if uploaded_file is not None:

        raw_bytes = uploaded_file.getvalue()

        if len(raw_bytes) == 0:
            st.error("Uploaded image is empty.")

        else:
            image_source = raw_bytes
            display_image = raw_bytes
            caption = f"Uploaded: {uploaded_file.name}"

    elif selected_sample is not None:

        image_source = selected_sample
        display_image = str(selected_sample)
        caption = f"Sample: {selected_sample.name}"

    if image_source is not None:

        try:

            result = predictor.predict(
                image_source,
                top_k=3,
            )

            render_prediction_results(
                display_image,
                result,
                caption,
            )

        except (ValueError, TypeError) as err:
            st.error(f"Could not process image: {err}")

    # -----------------------------------------
    # SECTION 2: DRAW CHARACTER
    # -----------------------------------------

    st.divider()

    st.header("2. Draw Character")

    if not HAS_CANVAS:

        st.error("Drawing canvas component is not installed.")

    else:

        st.markdown(
            "Draw one bold character inside the white box."
        )

        stroke_width = st.slider(
            "Brush Thickness",
            min_value=8,
            max_value=30,
            value=18,
            key="brush_thickness",
        )

        st.caption(
            "Draw a large character near the centre."
        )

        # DRAWING CANVAS

        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=300,
            width=300,
            drawing_mode="freedraw",
            update_streamlit=True,
            display_toolbar=True,
            key="main_character_canvas",
        )

        predict_clicked = st.button(
            "Predict Drawing",
            type="primary",
            key="main_predict_button",
        )

        if predict_clicked:

            if (
                canvas_result is None
                or canvas_result.image_data is None
            ):

                st.warning(
                    "Please draw a character before predicting."
                )

            else:

                rgba = canvas_result.image_data.astype(np.uint8)

                try:

                    result = predictor.predict(
                        rgba,
                        top_k=3,
                    )

                    render_prediction_results(
                        rgba,
                        result,
                        "Canvas Drawing",
                    )

                except (ValueError, TypeError) as err:

                    st.error(
                        f"Could not recognize drawing: {err}"
                    )


if __name__ == "__main__":
    main()
