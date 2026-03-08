"""
Improved inference script with Test-Time Augmentation (TTA).
This should improve prediction robustness.
"""
import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision.transforms as T
from PIL import Image

from src.dataset import BiomassDataset
from src.model_efficientnet_b4 import BiomassModel as EffNetB4Model
from src.model_resnet50 import BiomassModel as ResNet50Model
from src.model_convnext_base import BiomassModel as ConvNeXtModel
from src.metrics import convert_model_outputs_to_biomass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8  # Increased for efficiency

TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]

# Model configurations
MODEL_CONFIGS = [
    {
        "name": "efficientnet_b4",
        "model_class": EffNetB4Model,
        "model_dir": "models/efficientnet_b4",
        "weight": 0.4,
    },
    {
        "name": "resnet50",
        "model_class": ResNet50Model,
        "model_dir": "models/resnet50",
        "weight": 0.3,
    },
    {
        "name": "convnext_base",
        "model_class": ConvNeXtModel,
        "model_dir": "models/convnext_base",
        "weight": 0.3,
    },
]

# TTA transforms
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_tta_transforms(img_size=384):
    """Get test-time augmentation transforms."""
    return [
        # Original
        T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
        # Horizontal flip
        T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(p=1.0),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
        # Slight crop
        T.Compose([
            T.Resize((int(img_size * 1.1), int(img_size * 1.1))),
            T.CenterCrop(img_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]),
    ]


def predict_with_tta(model, image_path, transforms, device):
    """Predict with test-time augmentation."""
    image = Image.open(image_path).convert("RGB")
    
    preds_list = []
    for transform in transforms:
        img_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = model(img_tensor)
            # Convert to biomass values
            biomass_preds = convert_model_outputs_to_biomass(preds)
            preds_list.append(biomass_preds)
    
    # Average across TTA
    avg_preds = {}
    for key in TARGETS:
        values = [p[key].cpu().numpy()[0] for p in preds_list]
        avg_preds[key] = np.mean(values)
    
    return avg_preds


def main():
    # Load test data
    test_df = pd.read_csv("data/raw/test.csv")
    
    all_preds = []
    
    # Process each model
    for config in MODEL_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Processing {config['name']}")
        print(f"{'='*60}")
        
        model_class = config["model_class"]
        model_dir = config["model_dir"]
        model_weight = config["weight"]
        
        # Get TTA transforms
        tta_transforms = get_tta_transforms()
        
        # Process each fold
        for fold in range(5):
            print(f"\nLoading {config['name']} fold {fold}")
            model = model_class().to(DEVICE)
            model.load_state_dict(
                torch.load(f"{model_dir}/fold{fold}.pt", map_location=DEVICE)
            )
            model.eval()
            
            # Process each image
            for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc=f"Fold {fold}"):
                image_path = os.path.join("data/raw", row["image_path"])
                
                if not os.path.exists(image_path):
                    print(f"Warning: Image not found: {image_path}")
                    continue
                
                # Predict with TTA
                preds = predict_with_tta(model, image_path, tta_transforms, DEVICE)
                
                # Extract image ID
                img_id = os.path.splitext(os.path.basename(row["image_path"]))[0]
                
                # Store predictions
                for target in TARGETS:
                    all_preds.append({
                        "sample_id": f"{img_id}__{target}",
                        "target": preds[target],
                        "model": config["name"],
                        "fold": fold,
                        "weight": model_weight / 5,  # Divide by number of folds
                    })
    
    # Convert to DataFrame
    pred_df = pd.DataFrame(all_preds)
    
    # Weighted ensemble
    pred_df["weighted_pred"] = pred_df["target"] * pred_df["weight"]
    
    ensemble = (
        pred_df.groupby("sample_id", as_index=False)
        .agg(target=("weighted_pred", "sum"))
    )
    
    # Save
    output_path = "test_preds/ensemble_tta.csv"
    os.makedirs("test_preds", exist_ok=True)
    ensemble.to_csv(output_path, index=False)
    
    print(f"\n✅ TTA predictions saved → {output_path}")
    print(f"Total predictions: {len(ensemble)}")
    print(ensemble.head())
    
    return ensemble


if __name__ == "__main__":
    main()

