import numpy as np


def _binary_mask(mask: np.ndarray, name: str) -> np.ndarray:
    values = np.asarray(mask)
    if values.ndim == 3:
        values = np.max(values, axis=2)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a 2D mask or 3-channel image.")
    if values.size == 0:
        raise ValueError(f"{name} cannot be empty.")

    threshold = 0.5 if float(np.max(values)) <= 1.0 else 127.0
    return values > threshold


def create_flood_road_overlay(
    original_rgb: np.ndarray,
    predicted_road_mask: np.ndarray,
    flood_image: np.ndarray,
) -> np.ndarray:
    """Keep the original image and color usable roads green and flooded roads red."""
    original = np.asarray(original_rgb)
    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("original_rgb must have shape (height, width, 3).")

    road = _binary_mask(predicted_road_mask, "predicted_road_mask")
    flood = _binary_mask(flood_image, "flood_image")
    if road.shape != flood.shape or road.shape != original.shape[:2]:
        raise ValueError(
            "Original image, predicted road mask, and flood image must have matching dimensions."
        )

    overlay = original.copy()
    overlay[road & ~flood] = (0, 255, 0)
    overlay[road & flood] = (255, 0, 0)
    return overlay


def usable_road_percentage(
    predicted_road_mask: np.ndarray,
    flood_image: np.ndarray,
) -> float:
    """Percentage of predicted road pixels not covered by the flood mask."""
    road = _binary_mask(predicted_road_mask, "predicted_road_mask")
    flood = _binary_mask(flood_image, "flood_image")
    if road.shape != flood.shape:
        raise ValueError("Predicted road mask and flood image must have matching dimensions.")

    road_pixels = int(np.count_nonzero(road))
    if road_pixels == 0:
        return 0.0
    return round(100.0 * np.count_nonzero(road & ~flood) / road_pixels, 2)