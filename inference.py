import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from model import build_model
from dataset import get_transforms

class RoadPredictor:
    def __init__(self, weights_path="best_model.pth"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = build_model().to(self.device)
        self.model.load_state_dict(torch.load(weights_path, map_location=self.device))
        self.model.eval()

        self.transform = get_transforms(False)

    def predict(self, rgb_image, threshold=0.5, repair_gaps=True):
        orig_h, orig_w = rgb_image.shape[:2]
        resized = cv2.resize(rgb_image, (512, 512))

        tensor = self.transform(image=resized)["image"].unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.sigmoid(logits).squeeze().cpu().numpy()

        mask = (probs > threshold).astype(np.uint8) * 255

        if repair_gaps:
            #creates kernel of ellipse shape and pixels 7*7
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        if (orig_h, orig_w) != (512, 512):
            mask = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)

        #road percentage
        road_pct = round((np.sum(mask == 255) / mask.size) * 100, 2)
        # red=0,green=255,blue=100
        overlay = rgb_image.copy()
        overlay[mask == 255] = [0, 255, 100]
        blended_overlay = cv2.addWeighted(rgb_image, 0.65, overlay, 0.35, 0)

        return mask, blended_overlay, road_pct
