"""
Aggressive Test-Time Augmentation (TTA)
Apply multiple transforms to each test image and ensemble predictions.
This significantly boosts scores.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm

from src.model_with_metadata import BiomassModelWithMetadata

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
IMG_SIZE = 512

MODELS = [
    ("efficientnet_b4", "models/efficientnet_b4_metadata_v2"),
    ("resnet50", "models/resnet50_metadata_v2"),
    ("convnext_base", "models/convnext_base_metadata_v2"),
]

# Define augmentation transformations
def get_augmentations():
    """Get list of TTA augmentations."""
    base_transform = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    
    augmentations = []
    
    # 1. Original
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 2. Horizontal flip
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 3. Vertical flip
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 4. Rotation 90
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation((90, 90)),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 5. Rotation -90
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation((-90, -90)),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 6. Center crop + resize
    augmentations.append(transforms.Compose([
        transforms.CenterCrop(int(IMG_SIZE * 0.8)),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 7. Color jitter (lighter)
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    # 8. Rotation 180
    augmentations.append(transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomRotation((180, 180)),
        transforms.ToTensor(),
        base_transform,
    ]))
    
    return augmentations


class TTADataset(Dataset):
    """Dataset for TTA that applies different transforms."""
    
    def __init__(self, df, image_root):
        self.unique_images = df.drop_duplicates(subset=['image_path']).reset_index(drop=True)
        self.image_root = image_root
        self.augmentations = get_augmentations()
    
    def __len__(self):
        return len(self.unique_images) * len(self.augmentations)
    
    def __getitem__(self, idx):
        aug_idx = idx % len(self.augmentations)
        img_idx = idx // len(self.augmentations)
        
        row = self.unique_images.iloc[img_idx]
        img_path = os.path.join(self.image_root, row['image_path'])
        image = Image.open(img_path).convert('RGB')
        image = self.augmentations[aug_idx](image)
        
        img_id = os.path.splitext(os.path.basename(row['image_path']))[0]
        
        return {
            'image': image,
            'image_id': img_id,
            'aug_idx': aug_idx,
            'img_idx': img_idx,
        }


def predict_with_tta():
    """Predict test set with aggressive TTA."""
    print("="*60)
    print("TEST-TIME AUGMENTATION INFERENCE")
    print("="*60)
    
    test_df = pd.read_csv("data/raw/test.csv")
    tta_dataset = TTADataset(test_df, "data/raw")
    tta_loader = DataLoader(tta_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    n_augmentations = len(get_augmentations())
    n_unique_images = len(tta_dataset) // n_augmentations
    
    print(f"N unique images: {n_unique_images}")
    print(f"N augmentations per image: {n_augmentations}")
    print(f"Total batches: {len(tta_loader)}")
    
    all_predictions = {
        "image_id": [],
        "Dry_Total_g": [],
        "Dry_Green_g": [],
        "Dry_Dead_g": [],
        "Dry_Clover_g": [],
        "GDM_g": [],
    }
    
    for model_name, model_dir in MODELS:
        print(f"\n{'='*40}")
        print(f"TTA Inference: {model_name}")
        print(f"{'='*40}")
        
        # Load fold models
        fold_models = []
        for fold in range(5):
            model_path = f"{model_dir}/fold{fold}.pt"
            if os.path.exists(model_path):
                model = BiomassModelWithMetadata(backbone_name=model_name).to(DEVICE)
                model.load_state_dict(torch.load(model_path, map_location=DEVICE))
                model.eval()
                fold_models.append(model)
        
        if not fold_models:
            print(f"  ⚠️  No models found for {model_name}")
            continue
        
        # Initialize predictions
        model_preds = {
            "Dry_Total_g": np.zeros((n_unique_images, n_augmentations)),
            "Dry_Green_g": np.zeros((n_unique_images, n_augmentations)),
            "Dry_Dead_g": np.zeros((n_unique_images, n_augmentations)),
            "Dry_Clover_g": np.zeros((n_unique_images, n_augmentations)),
            "GDM_g": np.zeros((n_unique_images, n_augmentations)),
        }
        
        image_ids = {}
        
        with torch.no_grad():
            for batch in tqdm(tta_loader, desc=f"TTA {model_name}"):
                images = batch['image'].to(DEVICE)
                img_ids = batch['image_id']
                aug_idxs = batch['aug_idx'].numpy()
                img_idxs = batch['img_idx'].numpy()
                
                # Average predictions across folds
                fold_preds = {
                    "Dry_Total_g": [],
                    "Dry_Green_g": [],
                    "Dry_Dead_g": [],
                    "Dry_Clover_g": [],
                    "GDM_g": [],
                }
                
                for fold_model in fold_models:
                    outputs = fold_model(images)
                    
                    if isinstance(outputs, dict):
                        fold_preds["Dry_Total_g"].append(
                            outputs.get("Dry_Total_g", torch.zeros(images.shape[0], device=DEVICE)).cpu().numpy()
                        )
                        fold_preds["Dry_Green_g"].append(
                            outputs.get("Dry_Green_g", torch.zeros(images.shape[0], device=DEVICE)).cpu().numpy()
                        )
                        fold_preds["Dry_Dead_g"].append(
                            outputs.get("Dry_Dead_g", torch.zeros(images.shape[0], device=DEVICE)).cpu().numpy()
                        )
                        fold_preds["Dry_Clover_g"].append(
                            outputs.get("Dry_Clover_g", torch.zeros(images.shape[0], device=DEVICE)).cpu().numpy()
                        )
                        fold_preds["GDM_g"].append(
                            outputs.get("GDM_g", torch.zeros(images.shape[0], device=DEVICE)).cpu().numpy()
                        )
                
                # Average across folds
                for target in model_preds.keys():
                    avg_preds = np.mean(fold_preds[target], axis=0)
                    
                    for i, (img_idx, aug_idx, img_id) in enumerate(
                        zip(img_idxs, aug_idxs, img_ids)
                    ):
                        model_preds[target][img_idx, aug_idx] = avg_preds[i]
                        image_ids[img_idx] = img_id
        
        # Average across augmentations
        for target in model_preds.keys():
            avg_across_aug = np.mean(model_preds[target], axis=1)
            
            if not all_predictions["image_id"]:
                all_predictions["image_id"] = [image_ids[i] for i in range(n_unique_images)]
            
            all_predictions[target] = (
                np.array(all_predictions[target]) + avg_across_aug
            ) if all_predictions[target] else avg_across_aug
        
        print(f"✅ {model_name} complete")
    
    # Average across models
    n_models = len(MODELS)
    for target in ["Dry_Total_g", "Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g"]:
        all_predictions[target] = all_predictions[target] / n_models
    
    # Create submission
    submission_rows = []
    for img_id, dry_total, dry_green, dry_dead, dry_clover, gdm in zip(
        all_predictions["image_id"],
        all_predictions["Dry_Total_g"],
        all_predictions["Dry_Green_g"],
        all_predictions["Dry_Dead_g"],
        all_predictions["Dry_Clover_g"],
        all_predictions["GDM_g"],
    ):
        for target, value in [
            ("Dry_Total_g", dry_total),
            ("Dry_Green_g", dry_green),
            ("Dry_Dead_g", dry_dead),
            ("Dry_Clover_g", dry_clover),
            ("GDM_g", gdm),
        ]:
            submission_rows.append({
                "sample_id": f"{img_id}__{target}",
                "target": max(0, value)  # Clamp negatives
            })
    
    submission = pd.DataFrame(submission_rows)
    submission.to_csv("submission_tta.csv", index=False)
    
    print(f"\n{'='*40}")
    print(f"✅ TTA Submission saved: submission_tta.csv")
    print(f"Shape: {submission.shape}")
    print(f"Sample:\n{submission.head(10)}")
    print(f"{'='*40}")
    
    return submission


if __name__ == "__main__":
    predict_with_tta()
