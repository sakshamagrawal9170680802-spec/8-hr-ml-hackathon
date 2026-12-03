# hello this is ishan
import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_transforms(is_train=True):
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

class RoadDataset(Dataset):
    def __init__(self, img_paths, mask_paths, transform=None):
        self.img_paths = img_paths
        self.mask_paths = mask_paths
        self.transform = transform
    #internal function automatically ran by python when we do train_dataset[0]
    def __len__(self):
        return len(self.img_paths)
    #internal function automatically ran by python when we do train_dataset[0]
    def __getitem__(self, idx):
        image = cv2.imread(self.img_paths[idx])
        #converts BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        # 255 ko 1.0 aur 0 ko 0.0 banana training ke liye
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"].unsqueeze(0)  # Shape: (1, 512, 512)

        return image, mask


# train_transform=get_transforms(True)
# test_transform=get_transforms(False)
# train_dataset=RoadDataset(img_paths,mask_paths,transform=train_transform)
# test_dataset=RoadDataset(img_paths,mask_paths,transform=test_transform)

#this is how above implementation is used now if we do train_dataset[idx] or test_dataset[idx] it automatically runs __get_item__ and __len__