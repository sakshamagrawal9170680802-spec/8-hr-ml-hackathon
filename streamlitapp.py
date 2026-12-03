import hashlib
import io
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from flooded_road import create_flood_road_overlay, usable_road_percentage
from graph import find_shortest_road_path
from inference import RoadPredictor


st.set_page_config(page_title="Project Agamotto | ML-M1", layout="wide")
st.title("Disaster Relief Road Extraction (ML-M1)")
st.caption(
    "Upload satellite tiles to extract binary road masks (255 = Road, 0 = Background) "
    "and inspect overlays."
)


@st.cache_resource(show_spinner="Loading road segmentation model…")
def load_predictor(weights_id: str, weights_path: str | None = None, _weights_bytes: bytes | None = None):
    """Load the project predictor, cleaning up any temporary uploaded checkpoint."""
    if _weights_bytes is None:
        return RoadPredictor(weights_path=weights_path or str(Path(__file__).resolve().parent / "best_model.pth"))

    with tempfile.TemporaryDirectory(prefix="road_model_") as temp_dir:
        checkpoint_path = Path(temp_dir) / "uploaded_weights.pth"
        checkpoint_path.write_bytes(_weights_bytes)
        return RoadPredictor(weights_path=str(checkpoint_path))


st.sidebar.header("Model & Post-Processing")
uploaded_weights = st.sidebar.file_uploader(
    "Upload Trained Weights (.pth) [Optional]",
    type=["pth", "pt"],
)

default_weights = Path(__file__).resolve().parent / "best_model.pth"
if uploaded_weights is None:
    weights_path = str(default_weights)
    if not default_weights.is_file():
        st.error(f"Checkpoint not found: {default_weights}")
        st.stop()
    weights_key = f"{default_weights}:{default_weights.stat().st_size}:{default_weights.stat().st_mtime_ns}"
    weights_bytes = None
else:
    weights_path = None
    weights_bytes = uploaded_weights.getvalue()
    weights_key = hashlib.sha256(weights_bytes).hexdigest()

try:
    if weights_bytes is None:
        predictor = load_predictor(weights_key, weights_path=weights_path)
    else:
        predictor = load_predictor(weights_key, _weights_bytes=weights_bytes)
except Exception as exc:
    st.error(f"Could not load the model checkpoint: {exc}")
    st.stop()

threshold = st.sidebar.slider(
    "Confidence Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05
)
repair_gaps = st.sidebar.checkbox("Enable Gap Repair (Morphological Closing)", value=True)

uploaded_files = st.file_uploader(
    "Upload Satellite Tile(s) (RGB PNG/JPG)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
)
uploaded_flood_file = st.file_uploader(
    "Optional Flood Mask (same size as one satellite tile)",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=False,
    key="flood_mask_upload",
)

if uploaded_files:
    if uploaded_flood_file is not None and len(uploaded_files) != 1:
        st.warning(
            "For flood comparison, upload one satellite tile with its matching flood mask."
        )

    zip_buffer = io.BytesIO()
    used_names = set()
    successful_predictions = 0

    with zipfile.ZipFile(zip_buffer, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for file_index, uploaded_file in enumerate(uploaded_files):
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

                st.subheader(f"{uploaded_file.name} — Road Coverage: {road_pct}%")
                original_col, mask_col, overlay_col = st.columns(3)
                original_col.image(
                    rgb_image, caption="Original Satellite Tile", use_container_width=True
                )
                mask_col.image(
                    mask, caption="Predicted Road Mask (white = road)", use_container_width=True
                )
                overlay_col.image(
                    overlay, caption="Road Overlay", use_container_width=True
                )

                if uploaded_flood_file is not None and len(uploaded_files) == 1:
                    try:
                        uploaded_flood_file.seek(0)
                        with Image.open(uploaded_flood_file) as flood_source:
                            flood_mask = np.asarray(flood_source.convert("L"))

                        flood_overlay = create_flood_road_overlay(
                            rgb_image, mask, flood_mask
                        )
                        usable_pct = usable_road_percentage(mask, flood_mask)
                        st.metric("Road Network Still Usable", f"{usable_pct:.2f}%")
                        st.image(
                            flood_overlay,
                            caption="Usable roads in green; flooded roads in red",
                            use_container_width=True,
                        )
                    except Exception as exc:
                        st.error(f"Could not compare this tile with the flood mask: {exc}")

                image_height, image_width = mask.shape
                image_digest = hashlib.sha1(rgb_image.tobytes()).hexdigest()[:10]
                route_key = f"route_result_{file_index}_{image_digest}"

                st.markdown("#### Find Shortest Road Path")
                st.caption(
                    f"Choose start and end pixels for this image ({image_width} × {image_height}). "
                    "Coordinates start at (0, 0) in the top-left."
                )
                start_col, end_col = st.columns(2)
                with start_col:
                    st.markdown("**Start point**")
                    start_x_col, start_y_col = st.columns(2)
                    start_x = start_x_col.number_input(
                        "Start X",
                        min_value=0,
                        max_value=image_width - 1,
                        value=0,
                        step=1,
                        key=f"start_x_{file_index}_{image_digest}",
                    )
                    start_y = start_y_col.number_input(
                        "Start Y",
                        min_value=0,
                        max_value=image_height - 1,
                        value=image_height - 1,
                        step=1,
                        key=f"start_y_{file_index}_{image_digest}",
                    )
                with end_col:
                    st.markdown("**End point**")
                    end_x_col, end_y_col = st.columns(2)
                    end_x = end_x_col.number_input(
                        "End X",
                        min_value=0,
                        max_value=image_width - 1,
                        value=image_width - 1,
                        step=1,
                        key=f"end_x_{file_index}_{image_digest}",
                    )
                    end_y = end_y_col.number_input(
                        "End Y",
                        min_value=0,
                        max_value=image_height - 1,
                        value=0,
                        step=1,
                        key=f"end_y_{file_index}_{image_digest}",
                    )

                route_selection = (
                    int(start_x),
                    int(start_y),
                    int(end_x),
                    int(end_y),
                    threshold,
                    repair_gaps,
                )
                if st.button(
                    "Find Shortest Path",
                    key=f"find_route_{file_index}_{image_digest}",
                ):
                    with st.spinner("Finding the shortest road route..."):
                        try:
                            route_result, route_image = find_shortest_road_path(
                                mask,
                                (int(start_x), int(start_y)),
                                (int(end_x), int(end_y)),
                                overlay_rgb=rgb_image,
                            )
                            st.session_state[route_key] = (
                                route_selection,
                                route_result,
                                route_image,
                            )
                        except Exception as exc:
                            st.error(f"Could not build the road route: {exc}")

                saved_route = st.session_state.get(route_key)
                if saved_route is not None and saved_route[0] == route_selection:
                    route_result, route_image = saved_route[1], saved_route[2]
                    if route_result.get("found"):
                        st.success(
                            f"{route_result['message']} "
                            f"Distance: {route_result['distance_px']:.2f} px."
                        )
                        st.image(
                            route_image,
                            caption="Shortest route in blue (green = start, red = end)",
                            use_container_width=True,
                        )
                    else:
                        st.warning(route_result.get("message", "No route found."))

                st.download_button(
                    label=f"Download {output_name}",
                    data=mask_bytes,
                    file_name=output_name,
                    mime="image/png",
                    key=f"download_{file_index}_{output_name}",
                )
                successful_predictions += 1
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                st.error(f"Could not process {uploaded_file.name}: {exc}")
            except Exception as exc:
                st.error(f"Prediction failed for {uploaded_file.name}: {exc}")

            st.divider()

    if successful_predictions > 1:
        st.download_button(
            label="Download All Predicted Masks (ZIP)",
            data=zip_buffer.getvalue(),
            file_name="predicted_road_masks.zip",
            mime="application/zip",
        )