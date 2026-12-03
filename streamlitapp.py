import io
import os
import tempfile
import zipfile

import numpy as np
from PIL import Image
import streamlit as st

from inference import RoadPredictor

st.set_page_config(page_title="Project Agamotto | ML-M1", layout="wide")
st.title("Disaster Relief Road Extraction (ML-M1)")
st.caption("Upload satellite tiles to extract binary road masks (255 = Road, 0 = Background) and inspect overlays.")


@st.cache_resource
def load_predictor(weights_path: str):
    return RoadPredictor(weights_path=weights_path)


st.sidebar.header("Model & Post-Processing")

uploaded_weights = st.sidebar.file_uploader(
    "Upload Trained Weights (.pth) [Optional]",
    type=["pth", "pt"],
)

weights_path = "best_model.pth"
if uploaded_weights is not None:
    tmp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pth")
    tmp_file.write(uploaded_weights.getbuffer())
    tmp_file.close()
    weights_path = tmp_file.name

if not os.path.exists(weights_path):
    st.warning(
        f"Weights file '{weights_path}' nahi mili. Pehle training complete karke `best_model.pth` banao "
        "ya sidebar se `.pth` file upload karo."
    )
    st.stop()

try:
    predictor = load_predictor(weights_path)
except Exception as exc:
    st.error(f"Model load karte waqt error aaya: {exc}")
    st.stop()

threshold = st.sidebar.slider("Confidence Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05)
repair_gaps = st.sidebar.checkbox("Enable Gap Repair (Morphological Closing)", value=True)

uploaded_files = st.file_uploader(
    "Upload Satellite Tile(s) (RGB PNG/JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)

if uploaded_files:
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for up_file in uploaded_files:
            pil_img = Image.open(up_file).convert("RGB")
            rgb_img = np.array(pil_img)

            mask, overlay, road_pct = predictor.predict(
                rgb_img,
                threshold=threshold,
                repair_gaps=repair_gaps,
            )

            base_name = os.path.splitext(up_file.name)[0]
            out_filename = f"{base_name}.png"

            mask_pil = Image.fromarray(mask, mode="L")
            mask_bytes = io.BytesIO()
            mask_pil.save(mask_bytes, format="PNG")
            zf.writestr(out_filename, mask_bytes.getvalue())

            st.subheader(f"Tile: {up_file.name} — Road Coverage: {road_pct}%")
            col1, col2, col3 = st.columns(3)
            col1.image(rgb_img, caption="Original Satellite Tile", use_container_width=True)
            col2.image(mask, caption="Predicted Road Mask (255=Road, 0=BG)", use_container_width=True)
            col3.image(overlay, caption="Road Overlay", use_container_width=True)

            st.download_button(
                label=f"Download {out_filename}",
                data=mask_bytes.getvalue(),
                file_name=out_filename,
                mime="image/png",
                key=f"dl_{up_file.name}",
            )
            st.divider()

    if len(uploaded_files) > 1:
        st.download_button(
            label="Download All Predicted Masks (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="predicted_road_masks.zip",
            mime="application/zip",
        )
