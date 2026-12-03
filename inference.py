import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch

from model import build_model


class RoadPredictor:
    def __init__(self, weights_path="best_model.pth", tile_size=512, overlap=64):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tile_size = tile_size
        self.overlap = overlap

        self.model = build_model().to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

        self.transform = A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def _predict_tile(self, tile_rgb: np.ndarray) -> np.ndarray:
        """Runs model on a single (tile_size, tile_size, 3) RGB patch and returns 2D probability map."""
        tensor = self.transform(image=tile_rgb)["image"].unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits).squeeze(0).squeeze(0).cpu().numpy()
        return probs.astype(np.float32)

    def _get_coords(self, length: int) -> list[int]:
        """Computes start indices along one dimension so full coverage is guaranteed."""
        if length <= self.tile_size:
            return [0]

        stride = max(1, self.tile_size - self.overlap)
        coords = list(range(0, length - self.tile_size + 1, stride))
        last_start = length - self.tile_size
        if coords[-1] != last_start:
            coords.append(last_start)
        return coords

    def predict_probs_tiled(self, rgb_image: np.ndarray) -> np.ndarray:
        """Splits large images into 512x512 tiles, runs inference, and stitches probability map."""
        orig_h, orig_w = rgb_image.shape[:2]

        pad_h = max(0, self.tile_size - orig_h)
        pad_w = max(0, self.tile_size - orig_w)

        if pad_h > 0 or pad_w > 0:
            padded_img = cv2.copyMakeBorder(
                rgb_image,
                top=0,
                bottom=pad_h,
                left=0,
                right=pad_w,
                borderType=cv2.BORDER_REFLECT_101,
            )
        else:
            padded_img = rgb_image

        padded_h, padded_w = padded_img.shape[:2]
        prob_sum = np.zeros((padded_h, padded_w), dtype=np.float32)
        weight_sum = np.zeros((padded_h, padded_w), dtype=np.float32)

        ys = self._get_coords(padded_h)
        xs = self._get_coords(padded_w)

        for y in ys:
            for x in xs:
                patch = padded_img[y : y + self.tile_size, x : x + self.tile_size]
                patch_probs = self._predict_tile(patch)

                prob_sum[y : y + self.tile_size, x : x + self.tile_size] += patch_probs
                weight_sum[y : y + self.tile_size, x : x + self.tile_size] += 1.0

        stitched_probs = prob_sum / np.maximum(weight_sum, 1e-6)
        return stitched_probs[:orig_h, :orig_w]

    def predict(self, rgb_image: np.ndarray, threshold: float = 0.5, repair_gaps: bool = True):
        probs = self.predict_probs_tiled(rgb_image)
        mask = (probs > threshold).astype(np.uint8) * 255

        if repair_gaps:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        road_pct = round((float(np.sum(mask == 255)) / float(mask.size)) * 100.0, 2)

        overlay = rgb_image.copy()
        overlay[mask == 255] = [0, 255, 100]
        blended_overlay = cv2.addWeighted(rgb_image, 0.65, overlay, 0.35, 0)

        return mask, blended_overlay, road_pct