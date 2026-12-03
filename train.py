import os
import glob
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
import segmentation_models_pytorch as smp
from tqdm import tqdm

from dataset import RoadDataset, get_transforms
from model import build_model

IMG_DIR = "ML-M1_road_tiles/images"
MASK_DIR = "ML-M1_road_tiles/masks"
BATCH_SIZE = 8
EPOCHS = 20
LR = 1e-4


def compute_metrics(preds, targets, threshold=0.5):
    preds = (torch.sigmoid(preds) > threshold).float()
    # no. of correctly predicted tiles over channel,height,width
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    # every tile that is road either in mask or predicted
    union = (preds + targets).clamp(0, 1).sum(dim=(1, 2, 3))
    #addition of lr to avoid 0/0 .mean() to get average of every iou value in a batch
    iou = ((intersection + 1e-6) / (union + 1e-6)).mean().item()
    #true positive
    tp = intersection
    #False positive
    fp = (preds * (1 - targets)).sum(dim=(1, 2, 3))
    #false negative
    fn = ((1 - preds) * targets).sum(dim=(1, 2, 3))
    f1 = ((2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)).mean().item()
    return iou, f1


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on: {device}")
    # folder ki entries in list
    img_files = sorted(glob.glob(os.path.join(IMG_DIR, "*")))
    mask_map = {
        # map with tile_001:complete path 
        os.path.splitext(os.path.basename(p))[0]: p
        for p in glob.glob(os.path.join(MASK_DIR, "*"))
    }

    valid_imgs, valid_masks = [], []
    for img_p in img_files:
        # stem=tile_001
        stem = os.path.splitext(os.path.basename(img_p))[0]
        if stem in mask_map:
            valid_imgs.append(img_p)
            valid_masks.append(mask_map[stem])

    train_imgs, val_imgs, train_masks, val_masks = train_test_split(
        valid_imgs, valid_masks, test_size=0.2, random_state=42
    )

    train_ds = RoadDataset(train_imgs, train_masks, transform=get_transforms(is_train=True))
    val_ds = RoadDataset(val_imgs, val_masks, transform=get_transforms(is_train=False))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model().to(device)
    #log loss for binary classifier
    #ylog(p)+(1-y)log(1-p)
    bce_loss = nn.BCEWithLogitsLoss()
    # dice loss calculates intersection of all correctly predicted tiles
    dice_loss = smp.losses.DiceLoss(mode="binary")
    # we will calculate combined loss as 0.5*bce_loss+0.5*dice_loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_iou = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        #tqdm for bar in terminal
        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = 0.5 * bce_loss(outputs, masks) + 0.5 * dice_loss(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_iou, val_f1 = 0.0, 0.0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(device), masks.to(device)
                outputs = model(imgs)
                iou, f1 = compute_metrics(outputs, masks)
                val_iou += iou
                val_f1 += f1

        val_iou /= len(val_loader)
        val_f1 /= len(val_loader)
        print(
            f"Epoch {epoch} | Loss: {train_loss/len(train_loader):.4f} "
            f"| Val IoU: {val_iou:.4f} | Val F1: {val_f1:.4f}"
        )

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(), "best_model.pth")
            print(f"--> New Best Model Saved! (IoU: {best_iou:.4f})")


if __name__ == "__main__":
    main()