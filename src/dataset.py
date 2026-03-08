import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


class BiomassDataset(Dataset):
    def __init__(
        self,
        csv_path,
        image_root,
        mode="train",
        img_size=384,
        df=None
    ):
        """
        mode: train / val / test
        image_root: folder containing train/ and test/
        csv_path: train_wide.csv or test.csv
        """

        if df is not None:
            self.df = df.reset_index(drop=True)
        else:
            self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.image_root = image_root
        self.mode = mode
        self.img_size = img_size

        if mode == "train":
            self.transform = T.Compose([
                T.RandomResizedCrop(
                    img_size,
                    scale=(0.7, 1.0),
                    ratio=(0.9, 1.1)
                ),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.05
                ),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((img_size, img_size)),
                T.ToTensor(),
                T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ])

    def __len__(self):
        return len(self.df)

    def _resolve_image_path(self, image_path):
        if os.path.exists(image_path):
            return image_path

        candidate = os.path.join(self.image_root, image_path)
        if os.path.exists(candidate):
            return candidate

        for sub in ["train", "test"]:
            candidate = os.path.join(self.image_root, sub, image_path)
            if os.path.exists(candidate):
                return candidate

        raise FileNotFoundError(f"Image not found: {image_path}")

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        img_path = self._resolve_image_path(row["image_path"])
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        img_id = os.path.splitext(os.path.basename(row["image_path"]))[0]

        if self.mode == "test":
            return {
                "image": image,
                "id": img_id
            }

        return {
            "image": image,
            "id": img_id,
            "Dry_Green_g": torch.tensor(row["Dry_Green_g"], dtype=torch.float32),
            "Dry_Dead_g": torch.tensor(row["Dry_Dead_g"], dtype=torch.float32),
            "Dry_Clover_g": torch.tensor(row["Dry_Clover_g"], dtype=torch.float32),
            "GDM_g": torch.tensor(row["GDM_g"], dtype=torch.float32),
            "Dry_Total_g": torch.tensor(row["Dry_Total_g"], dtype=torch.float32),
        }
