import hashlib
import io
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from inference import RoadPredictor


APP_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = APP_DIR / "best_model.pth"

st.set_page_config(page_title="Project Agamotto | ML-M1", layout="wide")
st.title("Disaster Relief Road Extraction (ML-M1)")
st.caption(
    "Upload satellite tiles to predict binary road masks and inspect the results. "
    "White pixels (255) represent roads; black pixels (0) represent background."
)


@st.cache_resource(show_spinner="Loading road segmentation model…")
def load_predictor(
    weights_id: str,
    weights_path: str | None = None,
    _weights_bytes: bytes | None = None,
):
    """Load the project predictor, cleaning up any temporary uploaded checkpoint."""
    if _weights_bytes is None:
        return RoadPredictor(weights_path=weights_path or str(DEFAULT_WEIGHTS))

    with tempfile.TemporaryDirectory(prefix="road_model_") as temp_dir:
        weights_path = Path(temp_dir) / "uploaded_weights.pth"
        weights_path.write_bytes(_weights_bytes)
        return RoadPredictor(weights_path=str(weights_path))


st.sidebar.header("Model and post-processing")
uploaded_weights = st.sidebar.file_uploader(
    "Optional trained checkpoint (.pth or .pt)",
    type=["pth", "pt"],
    help="By default, the app loads best_model.pth from this project folder.",
)

if uploaded_weights is None:
    if not DEFAULT_WEIGHTS.is_file():
        st.error(
            f"Checkpoint not found: {DEFAULT_WEIGHTS}. Put best_model.pth in the project folder "
            "or upload a trained checkpoint in the sidebar."
        )
        st.stop()
    weights_key = f"{DEFAULT_WEIGHTS}:{DEFAULT_WEIGHTS.stat().st_size}:{DEFAULT_WEIGHTS.stat().st_mtime_ns}"
    weights_bytes = None
else:
    weights_bytes = uploaded_weights.getvalue()
    weights_key = hashlib.sha256(weights_bytes).hexdigest()

try:
    if weights_bytes is None:
        predictor = load_predictor(weights_key, weights_path=str(DEFAULT_WEIGHTS))
    else:
        predictor = load_predictor(weights_key, _weights_bytes=weights_bytes)
except Exception as exc:
    st.error(f"Could not load the model checkpoint: {exc}")
    st.stop()

threshold = st.sidebar.slider(
    "Confidence threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05
)
repair_gaps = st.sidebar.checkbox(
    "Repair small gaps in roads (morphological closing)", value=True
)

uploaded_files = st.file_uploader(
    "Upload satellite tile(s) (PNG or JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    zip_buffer = io.BytesIO()
    used_names = set()
    successful_predictions = 0

    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for uploaded_file in uploaded_files:
            try:
                uploaded_file.seek(0)
                with Image.open(uploaded_file) as source_image:
                    rgb_image = np.asarray(source_image.convert("RGB"))
                if rgb_image.size == 0:
                    raise ValueError("The image is empty.")

                mask, overlay, road_pct = predictor.predict(
                    rgb_image,
                    threshold=threshold,
                    repair_gaps=repair_gaps,
                )

                base_name = Path(uploaded_file.name).stem or "tile"
                output_name = f"{base_name}.png"
                suffix = 2
                while output_name.casefold() in used_names:
                    output_name = f"{base_name}_{suffix}.png"
                    suffix += 1
                used_names.add(output_name.casefold())

                mask_buffer = io.BytesIO()
                Image.fromarray(mask).save(mask_buffer, format="PNG")
                mask_bytes = mask_buffer.getvalue()
                zip_file.writestr(output_name, mask_bytes)

                st.subheader(f"{uploaded_file.name} — road coverage: {road_pct}%")
                original_col, mask_col, overlay_col = st.columns(3)
                original_col.image(
                    rgb_image, caption="Original tile", use_container_width=True
                )
                mask_col.image(
                    mask, caption="Predicted mask (white = road)", use_container_width=True
                )
                overlay_col.image(
                    overlay, caption="Road overlay", use_container_width=True
                )
                st.download_button(
                    label=f"Download {output_name}",
                    data=mask_bytes,
                    file_name=output_name,
                    mime="image/png",
                    key=f"download_{successful_predictions}_{output_name}",
                )
                successful_predictions += 1
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Could not process {uploaded_file.name}: {exc}")
            except Exception as exc:
                st.error(f"Prediction failed for {uploaded_file.name}: {exc}")

            st.divider()

    if successful_predictions > 1:
        st.download_button(
            label="Download all predicted masks (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="predicted_road_masks.zip",
            mime="application/zip",
        )
