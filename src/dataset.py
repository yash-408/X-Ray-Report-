import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import os
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Define label mapping (excluding 'Pulmonary Congestion' as it has too few samples)
LABEL_MAP = {
    'normal': 0, 
    'Cardiomegaly': 1, 
    'Pleural Effusion': 2,
    'Pulmonary Atelectasis': 3, 
    'Opacity': 4, 
    'Calcified Granuloma': 5,
    'Nodule': 6, 
    'Scoliosis': 7, 
    'Atherosclerosis': 8
}

class XRayDataset(Dataset):
    def __init__(self, csv_path, img_dir, split='train'):
        df = pd.read_csv(csv_path)
        # Drop rows missing frontal images
        df = df.dropna(subset=['frontal_img'])
        # Drop 'Pulmonary Congestion' due to extreme class imbalance (only 7 samples)
        df = df[df['primary_label'] != 'Pulmonary Congestion']
        self.df = df.reset_index(drop=True)
        
        self.img_dir = img_dir
        self.split = split

        # Define Augmentations using albumentations v2.0+
        if split == 'train':
            self.transform = A.Compose([
                A.Resize(224, 224),
                # CLAHE — Enhances local contrast in X-rays for better pathology visibility
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                # Affine replaces ShiftScaleRotate in albumentations v2.0
                A.Affine(translate_percent=0.05, scale=(0.9, 1.1), rotate=(-10, 10), p=0.4),
                # GaussNoise v2 uses std_range instead of var_limit
                A.GaussNoise(std_range=(0.02, 0.1), p=0.3),
                # CoarseDropout v2 uses num_holes / hole_height / hole_width
                A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(8, 16), hole_width_range=(8, 16), p=0.3),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(224, 224),
                # Apply CLAHE at test time too for consistent preprocessing
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['frontal_img'])
        
        # Open as grayscale
        img = Image.open(img_path).convert('L')
        img = np.array(img)
        # Stack grayscale to pseudo-RGB (3-channels needed for DenseNet-121)
        img = np.stack([img, img, img], axis=-1)  
        
        # Apply transforms
        transformed = self.transform(image=img)
        img_tensor = transformed['image']
        
        # Get label
        label_str = row['primary_label']
        label_idx = LABEL_MAP.get(label_str, 0)
        
        return img_tensor.float(), torch.tensor(label_idx, dtype=torch.long)
