from pathlib import Path
import cv2
from inference import RoadPredictor

BASE_DIR = Path(__file__).resolve().parent

# ML-M1_hidden_test contains the 150 input JPG tiles and 20 optional flood masks.
IMAGE_DIR = BASE_DIR / "ML-M1_hidden_test" / "tiles"
FLOOD_DIR = BASE_DIR / "ML-M1_hidden_test" / "flood"
OUTPUT_DIR = BASE_DIR / "outputs"
WEIGHTS_PATH = BASE_DIR / "best_model.pth"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main():
    image_root = Path(IMAGE_DIR).expanduser().resolve()
    flood_root = Path(FLOOD_DIR).expanduser().resolve()
    output_root = Path(OUTPUT_DIR).expanduser().resolve()

    if not image_root.is_dir():
        raise NotADirectoryError(f"Image folder not found: {image_root}")
    if not flood_root.is_dir():
        raise NotADirectoryError(f"Flood folder not found: {flood_root}")
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError(f"Model weights not found: {WEIGHTS_PATH}")

    image_files = sorted(
        p for p in image_root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    # Flood masks are named like test_004_flood.png; pair them with test_004.jpg.
    flood_by_stem = {}
    for flood_path in flood_root.rglob("*"):
        if flood_path.is_file() and flood_path.suffix.lower() in IMAGE_EXTENSIONS:
            stem = flood_path.stem.casefold()
            if stem.endswith("_flood"):
                stem = stem[:-len("_flood")]
            flood_by_stem.setdefault(stem, []).append(flood_path)

    output_root.mkdir(parents=True, exist_ok=True)
    predictor = RoadPredictor(str(WEIGHTS_PATH))
    processed = 0
    flood_applied = 0

    for image_path in image_files:
        bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if bgr_image is None:
            print(f"Skipped unreadable image: {image_path}")
            continue
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        road_mask, _, _ = predictor.predict(rgb_image, threshold=0.5, repair_gaps=True)
        roads = road_mask > 0
        overlay = rgb_image.copy()
        overlay[roads] = (0, 255, 0)  # Predicted roads are green.

        flood_matches = flood_by_stem.get(image_path.stem.casefold(), [])
        if len(flood_matches) == 1:
            flood_mask = cv2.imread(str(flood_matches[0]), cv2.IMREAD_GRAYSCALE)
            if flood_mask is None or flood_mask.shape != roads.shape:
                print(f"Skipped {image_path.name}: flood mask is unreadable or has a different size")
                continue
            overlay[roads & (flood_mask > 0)] = (255, 0, 0)  # Flooded road pixels are red.
            flood_applied += 1
        elif len(flood_matches) > 1:
            print(f"Multiple flood masks match {image_path.name}; leaving roads green")

        output_path = (output_root / image_path.relative_to(image_root)).with_suffix(".png")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)):
            print(f"Could not save: {output_path}")
            continue
        processed += 1
        print(f"Saved: {output_path}")

    print(f"Finished: {processed} overlays saved; flood masks applied to {flood_applied} images.")
    print(f"Output folder: {output_root}")


if __name__ == "__main__":
    main()
