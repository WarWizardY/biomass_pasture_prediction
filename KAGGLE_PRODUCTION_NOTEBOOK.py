"""
=============================================================================
KAGGLE BIOMASS PREDICTION - PRODUCTION NOTEBOOK
=============================================================================
Copy this entire script into a Kaggle notebook cell and run.
Assumes GPU is enabled.

Flow:
1. Load pre-trained models from dataset
2. Extract features from test images
3. Use XGBoost to make predictions  
4. Apply TTA to improve robustness
5. Ensemble both methods
6. Create submission
=============================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import torchvision.transforms as transforms
from tqdm import tqdm
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
import joblib

print("Kaggle Biomass Prediction Pipeline")
print("="*70)

# ============================================================================
# SETUP
# ============================================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

BATCH_SIZE = 8
IMG_SIZE = 512

# Check what datasets are available
print("\nAvailable datasets:")
if os.path.exists('/kaggle/input'):
    datasets = os.listdir('/kaggle/input')
    for ds in sorted(datasets):
        print(f"  - {ds}")

# Determine model base path
if os.path.exists('/kaggle/input/biomass-models-src/models'):
    # Check if there's an extra 'models' folder (from zipping)
    if os.path.exists('/kaggle/input/biomass-models-src/models/models'):
        MODEL_BASE = '/kaggle/input/biomass-models-src/models/models'
        print(f"\n✓ Found models at: {MODEL_BASE} (extra models/ level found)")
    else:
        MODEL_BASE = '/kaggle/input/biomass-models-src/models'
        print(f"\n✓ Found models at: {MODEL_BASE}")
    
    # List what's inside
    try:
        contents = os.listdir(MODEL_BASE)
        print(f"  Contents: {contents}")
        for item in contents:
            item_path = os.path.join(MODEL_BASE, item)
            if os.path.isdir(item_path):
                sub_contents = os.listdir(item_path)[:5]  # Show first 5 items
                print(f"    {item}/: {sub_contents}")
    except Exception as e:
        print(f"  Error listing contents: {e}")
elif os.path.exists('/kaggle/input/biomass-models-metadata'):
    MODEL_BASE = '/kaggle/input/biomass-models-metadata'
    print(f"\n✓ Found models at: {MODEL_BASE}")
else:
    MODEL_BASE = 'input/biomass-models-metadata'
    print(f"\n⚠ Using default path (may not exist): {MODEL_BASE}")

# Model configurations
MODELS = [
    ("efficientnet_b4", "efficientnet_b4"),
    ("resnet50", "resnet50"),
    ("convnext_base", "convnext_base"),
]

MODEL_PATHS = {
    "efficientnet_b4": [f"{MODEL_BASE}/efficientnet_b4/fold{i}.pt" for i in range(5)],
    "resnet50": [f"{MODEL_BASE}/resnet50/fold{i}.pt" for i in range(5)],
    "convnext_base": [f"{MODEL_BASE}/convnext_base/fold{i}.pt" for i in range(5)],
    "vit_base": [f"{MODEL_BASE}/vit_base/fold{i}.pt" for i in range(5)],
}

# ============================================================================
# MODEL DEFINITIONS (Embedded for Kaggle)
# ============================================================================

class BiomassModelWithMetadata(nn.Module):
    """Simple model with backbone + head (matches saved checkpoint structure)"""
    
    def __init__(self, backbone_name="efficientnet_b4"):
        super().__init__()
        
        # Import timm for model creation
        import timm
        
        # Backbone
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0
        )
        feat_dim = self.backbone.num_features
        
        # Simple head matching saved checkpoint structure
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 5)  # 5 outputs: log_total + 4 fractions
        )
        
        self.LOG_TOTAL_OFFSET = 3.0
    
    def forward(self, x):
        # Extract features
        feats = self.backbone(x)
        
        # Apply head
        out = self.head(feats)
        
        # Return predictions as dictionary
        return {
            "log_total": out[:, 0] + self.LOG_TOTAL_OFFSET,
            "frac_green": torch.sigmoid(out[:, 1]),
            "frac_dead": torch.sigmoid(out[:, 2]),
            "frac_clover": torch.sigmoid(out[:, 3]),
            "frac_gdm": torch.sigmoid(out[:, 4]),
        }

# ============================================================================
# DATA LOADING
# ============================================================================

class TestDataset(Dataset):
    def __init__(self, image_dir, img_size=512):
        self.image_dir = image_dir
        self.img_size = img_size
        
        # Get list of unique images
        test_files = os.listdir(image_dir)
        self.images = sorted([f for f in test_files if f.endswith('.jpg')])
        
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)
        img_id = os.path.splitext(self.images[idx])[0]
        
        return {
            'image': image,
            'image_id': img_id,
        }


class TTADataset(Dataset):
    """Test-time augmentation dataset."""
    
    def __init__(self, image_dir, img_size=512, n_augmentations=8):
        self.image_dir = image_dir
        self.img_size = img_size
        self.n_augmentations = n_augmentations
        
        test_files = os.listdir(image_dir)
        self.images = sorted([f for f in test_files if f.endswith('.jpg')])
        
        # Define augmentations
        self.augmentations = self._get_augmentations()
    
    def _get_augmentations(self):
        base_norm = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        return [
            # 1. Original
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 2. H-flip
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=1.0),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 3. V-flip
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomVerticalFlip(p=1.0),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 4. Rot 90
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomRotation((90, 90)),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 5. Rot -90
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomRotation((-90, -90)),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 6. Center crop
            transforms.Compose([
                transforms.CenterCrop(int(self.img_size * 0.8)),
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 7. Color jitter
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
                transforms.ToTensor(),
                base_norm,
            ]),
            # 8. Rot 180
            transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomRotation((180, 180)),
                transforms.ToTensor(),
                base_norm,
            ]),
        ]
    
    def __len__(self):
        return len(self.images) * len(self.augmentations)
    
    def __getitem__(self, idx):
        aug_idx = idx % len(self.augmentations)
        img_idx = idx // len(self.augmentations)
        
        img_path = os.path.join(self.image_dir, self.images[img_idx])
        image = Image.open(img_path).convert('RGB')
        image = self.augmentations[aug_idx](image)
        img_id = os.path.splitext(self.images[img_idx])[0]
        
        return {
            'image': image,
            'image_id': img_id,
            'aug_idx': aug_idx,
            'img_idx': img_idx,
        }


# ============================================================================
# INFERENCE FUNCTIONS
# ============================================================================

def load_models(model_name, fold_paths, device):
    """Load all folds of a model."""
    models = []
    for fold_idx, path_template in enumerate(fold_paths):
        path = path_template.format(fold_idx)
        if os.path.exists(path):
            model = BiomassModelWithMetadata(backbone_name=model_name).to(device)
            model.load_state_dict(torch.load(path, map_location=device))
            model.eval()
            models.append(model)
    return models


def predict_with_models(images, models, device):
    """Get predictions from ensemble of models."""
    predictions = {
        "Dry_Total_g": [],
        "Dry_Green_g": [],
        "Dry_Dead_g": [],
        "Dry_Clover_g": [],
        "GDM_g": [],
    }
    
    with torch.no_grad():
        for model in models:
            outputs = model(images)
            if isinstance(outputs, dict):
                for key in predictions.keys():
                    predictions[key].append(outputs.get(key, torch.zeros(images.shape[0], device=device)).cpu().numpy())
    
    # Average across models
    for key in predictions.keys():
        if predictions[key]:
            predictions[key] = np.mean(predictions[key], axis=0)
    
    return predictions


def extract_features_batch(images, models, device):
    """Extract features from models for XGBoost."""
    features = []
    
    with torch.no_grad():
        for model in models:
            # Get backbone features
            if hasattr(model, 'backbone'):
                x = model.backbone(images)
                if isinstance(x, tuple):
                    x = x[0]
                # Features are already 2D (batch, features) - no need for global average pooling
                # If 4D, do global average pooling
                if len(x.shape) == 4:
                    x = torch.mean(x, dim=[2, 3])
                features.append(x.cpu().numpy())
    
    return features


# ============================================================================
# PHASE 1: FEATURE-BASED PREDICTION (XGBoost)
# ============================================================================

print("\n" + "="*70)
print("PHASE 1: FEATURE EXTRACTION & XGBOOST PREDICTION")
print("="*70)

test_dataset = TestDataset("/kaggle/input/csiro-biomass/test", img_size=IMG_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

all_features = []
image_ids_map = {}

for model_name, backbone_name in MODELS:
    print(f"\nExtracting features from {model_name}...")
    
    # Get fold paths from MODEL_PATHS dictionary
    fold_paths = MODEL_PATHS.get(model_name, [])
    print(f"  Looking for models at: {fold_paths[0] if fold_paths else 'N/A'}")
    models = load_models(backbone_name, fold_paths, DEVICE)
    
    if not models:
        print(f"  Warning: No models found for {model_name}")
        continue
    
    model_features = {
        "image_id": [],
        f"{model_name}_feat_0": [],
        f"{model_name}_feat_1": [],
        f"{model_name}_feat_2": [],
        f"{model_name}_pred_dry_total": [],
        f"{model_name}_pred_dry_green": [],
        f"{model_name}_pred_dry_dead": [],
        f"{model_name}_pred_dry_clover": [],
        f"{model_name}_pred_gdm": [],
    }
    
    for batch in tqdm(test_loader, desc=f"{model_name} features"):
        images = batch['image'].to(DEVICE)
        image_ids = batch['image_id']
        
        # Get predictions
        preds = predict_with_models(images, models, DEVICE)
        
        # Get features
        features = extract_features_batch(images, models, DEVICE)
        
        if features:
            avg_feat = np.mean(features, axis=0)
        else:
            avg_feat = np.zeros((images.shape[0], 3))
        
        for i, img_id in enumerate(image_ids):
            model_features["image_id"].append(img_id)
            model_features[f"{model_name}_feat_0"].append(avg_feat[i, 0] if avg_feat.shape[1] > 0 else 0)
            model_features[f"{model_name}_feat_1"].append(avg_feat[i, 1] if avg_feat.shape[1] > 1 else 0)
            model_features[f"{model_name}_feat_2"].append(avg_feat[i, 2] if avg_feat.shape[1] > 2 else 0)
            model_features[f"{model_name}_pred_dry_total"].append(preds["Dry_Total_g"][i])
            model_features[f"{model_name}_pred_dry_green"].append(preds["Dry_Green_g"][i])
            model_features[f"{model_name}_pred_dry_dead"].append(preds["Dry_Dead_g"][i])
            model_features[f"{model_name}_pred_dry_clover"].append(preds["Dry_Clover_g"][i])
            model_features[f"{model_name}_pred_gdm"].append(preds["GDM_g"][i])
    
    all_features.append(pd.DataFrame(model_features))

# Merge features
print("\nMerging features...")
if all_features:
    features_df = all_features[0]
    for feat_df in all_features[1:]:
        features_df = features_df.merge(feat_df, on="image_id", how="outer")
else:
    print("Warning: No features extracted!")
    features_df = pd.DataFrame()

print(f"Features shape: {features_df.shape}")

# Load XGBoost models and predict
print("\nLoading XGBoost models...")
targets = ["Dry_Total_g", "Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g"]

xgb_predictions = {}

# Handle empty features dataframe
if features_df.empty:
    print("⚠ No features extracted! Creating dummy predictions...")
    for target in targets:
        xgb_predictions[target] = np.array([])
else:
    X_test = features_df.drop("image_id", axis=1).values
    
    for target in targets:
        xgb_path = f"input/biomass-xgboost-models/{target}_model.pkl"
        if os.path.exists(xgb_path):
            xgb_model = joblib.load(xgb_path)
            xgb_predictions[target] = xgb_model.predict(X_test)
            print(f"  Predicted {target}")
        else:
            print(f"  Warning: Missing XGBoost model for {target}")
            xgb_predictions[target] = np.zeros(len(features_df))

print("XGBoost predictions ready")

# ============================================================================
# PHASE 2: TEST-TIME AUGMENTATION (TTA)
# ============================================================================

print("\n" + "="*70)
print("PHASE 2: TEST-TIME AUGMENTATION INFERENCE")
print("="*70)

tta_dataset = TTADataset("/kaggle/input/csiro-biomass/test", img_size=IMG_SIZE, n_augmentations=8)
tta_loader = DataLoader(tta_dataset, batch_size=BATCH_SIZE, shuffle=False)

n_augmentations = len(tta_dataset.augmentations)
n_unique_images = len(test_dataset)

tta_predictions = {
    "image_id": [],
    "Dry_Total_g": [],
    "Dry_Green_g": [],
    "Dry_Dead_g": [],
    "Dry_Clover_g": [],
    "GDM_g": [],
}

# Initialize prediction arrays
pred_arrays = {
    "Dry_Total_g": np.zeros((n_unique_images, n_augmentations)),
    "Dry_Green_g": np.zeros((n_unique_images, n_augmentations)),
    "Dry_Dead_g": np.zeros((n_unique_images, n_augmentations)),
    "Dry_Clover_g": np.zeros((n_unique_images, n_augmentations)),
    "GDM_g": np.zeros((n_unique_images, n_augmentations)),
}

image_ids_list = {}

for model_name, backbone_name in MODELS:
    print(f"\nTTA inference: {model_name}")
    
    # Get fold paths from MODEL_PATHS dictionary
    fold_paths = MODEL_PATHS.get(model_name, [])
    models = load_models(backbone_name, fold_paths, DEVICE)
    
    if not models:
        continue
    
    for batch in tqdm(tta_loader, desc=f"{model_name} TTA"):
        images = batch['image'].to(DEVICE)
        image_ids = batch['image_id']
        aug_idxs = batch['aug_idx'].numpy()
        img_idxs = batch['img_idx'].numpy()
        
        preds = predict_with_models(images, models, DEVICE)
        
        for i, (img_idx, aug_idx, img_id) in enumerate(zip(img_idxs, aug_idxs, image_ids)):
            pred_arrays["Dry_Total_g"][img_idx, aug_idx] = preds["Dry_Total_g"][i]
            pred_arrays["Dry_Green_g"][img_idx, aug_idx] = preds["Dry_Green_g"][i]
            pred_arrays["Dry_Dead_g"][img_idx, aug_idx] = preds["Dry_Dead_g"][i]
            pred_arrays["Dry_Clover_g"][img_idx, aug_idx] = preds["Dry_Clover_g"][i]
            pred_arrays["GDM_g"][img_idx, aug_idx] = preds["GDM_g"][i]
            
            image_ids_list[img_idx] = img_id

# Average across augmentations
print("\nAveraging TTA predictions...")
for target in targets:
    avg = np.mean(pred_arrays[target], axis=1)
    tta_predictions[target] = avg

# Handle case where no models were loaded (image_ids_list is empty)
if image_ids_list:
    tta_predictions["image_id"] = [image_ids_list[i] for i in range(n_unique_images)]
else:
    print("⚠ Warning: No image IDs collected. Using test dataset image IDs...")
    tta_predictions["image_id"] = [test_dataset.images[i].replace('.jpg', '') for i in range(n_unique_images)]

print("TTA predictions ready")

# ============================================================================
# PHASE 3: ENSEMBLE & CREATE SUBMISSION
# ============================================================================

print("\n" + "="*70)
print("PHASE 3: FINAL ENSEMBLE")
print("="*70)

# Ensemble predictions
final_predictions = {}
for target in targets:
    # Average XGBoost and TTA predictions
    xgb_preds = xgb_predictions.get(target, np.zeros(n_unique_images))
    tta_preds = tta_predictions[target]
    
    # Align lengths
    xgb_preds = xgb_preds[:len(tta_preds)]
    
    final_predictions[target] = (xgb_preds + tta_preds) / 2

# Create submission
print("\nCreating submission file...")
submission_rows = []

for i, img_id in enumerate(tta_predictions["image_id"]):
    for target in targets:
        pred_val = final_predictions[target][i]
        pred_val = max(0, pred_val)  # Clamp negatives
        
        submission_rows.append({
            "sample_id": f"{img_id}__{target}",
            "target": pred_val
        })

submission = pd.DataFrame(submission_rows)
submission.to_csv("submission.csv", index=False)

print(f"\nSubmission created!")
print(f"Shape: {submission.shape}")
print(f"Sample:\n{submission.head(10)}")
print(f"\nFile: submission.csv")
print("="*70)
print("Ready to submit!")
print("="*70)

