"""
Feature Extraction Module
Extracts deep features from all models for meta-learning.
These features will be used by XGBoost to make final predictions.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms

from src.dataset import BiomassDataset
from src.model_with_metadata import BiomassModelWithMetadata

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
IMG_SIZE = 512

# Model configurations to extract features from
MODELS = [
    ("efficientnet_b4", "models/efficientnet_b4_metadata_v2"),
    ("resnet50", "models/resnet50_metadata_v2"),
    ("convnext_base", "models/convnext_base_metadata_v2"),
]

class FeatureExtractor(nn.Module):
    """Extract features before final output layer."""
    
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, x):
        # Get features from backbone
        features = self.model.get_features(x)  # (batch, feature_dim)
        return features


def extract_oof_features():
    """Extract features for training data using OOF evaluation."""
    print("="*60)
    print("FEATURE EXTRACTION - Training Data (OOF)")
    print("="*60)
    
    df = pd.read_csv("data/processed/train_wide.csv")
    dataset = BiomassDataset(
        csv_path="data/processed/train_wide.csv",
        image_root="data/raw",
        mode="train",
        img_size=IMG_SIZE,
    )
    
    all_features = []
    
    for model_name, model_dir in MODELS:
        print(f"\n{'='*40}")
        print(f"Extracting {model_name} features...")
        print(f"{'='*40}")
        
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
        
        # Load all fold models
        fold_models = []
        for fold in range(5):
            model_path = f"{model_dir}/fold{fold}.pt"
            if os.path.exists(model_path):
                model = BiomassModelWithMetadata(backbone_name=model_name).to(DEVICE)
                model.load_state_dict(torch.load(model_path, map_location=DEVICE))
                model.eval()
                fold_models.append(model)
                print(f"  ✅ Loaded fold {fold}")
            else:
                print(f"  ⚠️  Missing fold {fold}")
        
        if not fold_models:
            print(f"  ❌ No models found for {model_name}")
            continue
        
        # Extract features from dataset
        loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
        
        for batch_idx, batch in enumerate(tqdm(loader, desc="Extracting features")):
            images = batch["image"].to(DEVICE)
            
            # Average predictions across folds
            fold_preds = {
                "Dry_Total_g": [],
                "Dry_Green_g": [],
                "Dry_Dead_g": [],
                "Dry_Clover_g": [],
                "GDM_g": [],
            }
            fold_features = []
            
            with torch.no_grad():
                for model in fold_models:
                    # Get predictions
                    outputs = model(images)
                    
                    # Extract biomass predictions
                    if isinstance(outputs, dict):
                        fold_preds["Dry_Total_g"].append(
                            outputs.get("Dry_Total_g", outputs.get("biomass", torch.zeros(images.shape[0], device=DEVICE)))
                        )
                        fold_preds["Dry_Green_g"].append(
                            outputs.get("Dry_Green_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["Dry_Dead_g"].append(
                            outputs.get("Dry_Dead_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["Dry_Clover_g"].append(
                            outputs.get("Dry_Clover_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["GDM_g"].append(
                            outputs.get("GDM_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                    else:
                        # Assume it's a tensor
                        if len(outputs) == 5:
                            fold_preds["Dry_Total_g"].append(outputs[0])
                            fold_preds["Dry_Green_g"].append(outputs[1])
                            fold_preds["Dry_Dead_g"].append(outputs[2])
                            fold_preds["Dry_Clover_g"].append(outputs[3])
                            fold_preds["GDM_g"].append(outputs[4])
                    
                    # Get features (last 3 elements of flattened features)
                    if hasattr(model, 'backbone'):
                        x = model.backbone(images)
                        if isinstance(x, tuple):
                            x = x[0]
                        x = model.global_pool(x) if hasattr(model, 'global_pool') else torch.mean(x, dim=[2, 3])
                        fold_features.append(x)
            
            # Average across folds
            avg_preds = {
                k: torch.stack(v).mean(0).cpu().numpy()
                for k, v in fold_preds.items()
            }
            
            if fold_features:
                avg_feat = torch.stack(fold_features).mean(0).cpu().numpy()
            else:
                avg_feat = np.zeros((images.shape[0], 3))  # Fallback
            
            # Store for this batch
            for i in range(images.shape[0]):
                sample_idx = batch_idx * BATCH_SIZE + i
                if sample_idx < len(df):
                    img_path = df.iloc[sample_idx]["image_path"]
                    img_id = os.path.splitext(os.path.basename(img_path))[0]
                    
                    model_features["image_id"].append(img_id)
                    model_features[f"{model_name}_feat_0"].append(avg_feat[i, 0] if avg_feat.shape[1] > 0 else 0)
                    model_features[f"{model_name}_feat_1"].append(avg_feat[i, 1] if avg_feat.shape[1] > 1 else 0)
                    model_features[f"{model_name}_feat_2"].append(avg_feat[i, 2] if avg_feat.shape[1] > 2 else 0)
                    model_features[f"{model_name}_pred_dry_total"].append(avg_preds["Dry_Total_g"][i])
                    model_features[f"{model_name}_pred_dry_green"].append(avg_preds["Dry_Green_g"][i])
                    model_features[f"{model_name}_pred_dry_dead"].append(avg_preds["Dry_Dead_g"][i])
                    model_features[f"{model_name}_pred_dry_clover"].append(avg_preds["Dry_Clover_g"][i])
                    model_features[f"{model_name}_pred_gdm"].append(avg_preds["GDM_g"][i])
        
        # Save and append
        model_feat_df = pd.DataFrame(model_features)
        os.makedirs("oof", exist_ok=True)
        model_feat_df.to_csv(f"oof/{model_name}_features_oof.csv", index=False)
        print(f"✅ Saved: oof/{model_name}_features_oof.csv")
        
        all_features.append(model_feat_df)
    
    # Merge all features
    if all_features:
        merged = all_features[0]
        for feat_df in all_features[1:]:
            merged = merged.merge(feat_df, on="image_id", how="outer")
        
        merged.to_csv("oof/all_features_oof.csv", index=False)
        print(f"\n✅ Merged all features: oof/all_features_oof.csv")
        print(f"Shape: {merged.shape}")
    
    return merged


def extract_test_features():
    """Extract features for test data."""
    print("\n" + "="*60)
    print("FEATURE EXTRACTION - Test Data")
    print("="*60)
    
    test_df = pd.read_csv("data/raw/test.csv")
    
    # Create simple dataset for test
    class SimpleTestDataset(torch.utils.data.Dataset):
        def __init__(self, df, image_root):
            self.df = df.drop_duplicates(subset=['image_path']).reset_index(drop=True)
            self.image_root = image_root
            self.transform = transforms.Compose([
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
            ])
        
        def __len__(self):
            return len(self.df)
        
        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = os.path.join(self.image_root, row['image_path'])
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
            
            return {
                'image': image,
                'image_id': os.path.splitext(os.path.basename(row['image_path']))[0]
            }
    
    test_dataset = SimpleTestDataset(test_df, "data/raw")
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    all_test_features = []
    
    for model_name, model_dir in MODELS:
        print(f"\n{'='*40}")
        print(f"Extracting {model_name} test features...")
        print(f"{'='*40}")
        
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
        
        # Load all fold models
        fold_models = []
        for fold in range(5):
            model_path = f"{model_dir}/fold{fold}.pt"
            if os.path.exists(model_path):
                model = BiomassModelWithMetadata(backbone_name=model_name).to(DEVICE)
                model.load_state_dict(torch.load(model_path, map_location=DEVICE))
                model.eval()
                fold_models.append(model)
        
        if not fold_models:
            print(f"  ⚠️  No models found, skipping {model_name}")
            continue
        
        for batch in tqdm(test_loader, desc="Extracting test features"):
            images = batch["image"].to(DEVICE)
            image_ids = batch["image_id"]
            
            fold_preds = {
                "Dry_Total_g": [],
                "Dry_Green_g": [],
                "Dry_Dead_g": [],
                "Dry_Clover_g": [],
                "GDM_g": [],
            }
            fold_features = []
            
            with torch.no_grad():
                for model in fold_models:
                    outputs = model(images)
                    
                    if isinstance(outputs, dict):
                        fold_preds["Dry_Total_g"].append(
                            outputs.get("Dry_Total_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["Dry_Green_g"].append(
                            outputs.get("Dry_Green_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["Dry_Dead_g"].append(
                            outputs.get("Dry_Dead_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["Dry_Clover_g"].append(
                            outputs.get("Dry_Clover_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                        fold_preds["GDM_g"].append(
                            outputs.get("GDM_g", torch.zeros(images.shape[0], device=DEVICE))
                        )
                    
                    if hasattr(model, 'backbone'):
                        x = model.backbone(images)
                        if isinstance(x, tuple):
                            x = x[0]
                        x = model.global_pool(x) if hasattr(model, 'global_pool') else torch.mean(x, dim=[2, 3])
                        fold_features.append(x)
            
            avg_preds = {
                k: torch.stack(v).mean(0).cpu().numpy()
                for k, v in fold_preds.items()
            }
            
            if fold_features:
                avg_feat = torch.stack(fold_features).mean(0).cpu().numpy()
            else:
                avg_feat = np.zeros((images.shape[0], 3))
            
            for i, img_id in enumerate(image_ids):
                model_features["image_id"].append(img_id)
                model_features[f"{model_name}_feat_0"].append(avg_feat[i, 0] if avg_feat.shape[1] > 0 else 0)
                model_features[f"{model_name}_feat_1"].append(avg_feat[i, 1] if avg_feat.shape[1] > 1 else 0)
                model_features[f"{model_name}_feat_2"].append(avg_feat[i, 2] if avg_feat.shape[1] > 2 else 0)
                model_features[f"{model_name}_pred_dry_total"].append(avg_preds["Dry_Total_g"][i])
                model_features[f"{model_name}_pred_dry_green"].append(avg_preds["Dry_Green_g"][i])
                model_features[f"{model_name}_pred_dry_dead"].append(avg_preds["Dry_Dead_g"][i])
                model_features[f"{model_name}_pred_dry_clover"].append(avg_preds["Dry_Clover_g"][i])
                model_features[f"{model_name}_pred_gdm"].append(avg_preds["GDM_g"][i])
        
        model_feat_df = pd.DataFrame(model_features)
        model_feat_df.to_csv(f"oof/{model_name}_features_test.csv", index=False)
        print(f"✅ Saved: oof/{model_name}_features_test.csv")
        
        all_test_features.append(model_feat_df)
    
    if all_test_features:
        merged = all_test_features[0]
        for feat_df in all_test_features[1:]:
            merged = merged.merge(feat_df, on="image_id", how="outer")
        
        merged.to_csv("oof/all_features_test.csv", index=False)
        print(f"\n✅ Merged test features: oof/all_features_test.csv")
        print(f"Shape: {merged.shape}")
    
    return merged


if __name__ == "__main__":
    extract_oof_features()
    extract_test_features()
    print("\n" + "="*60)
    print("✅ Feature extraction complete!")
    print("="*60)
