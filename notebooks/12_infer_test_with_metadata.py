"""
Inference script for models with metadata prediction.
Predicts NDVI and Height, then uses them to refine biomass estimates.
"""
import os
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as T

from src.model_with_metadata import BiomassModelWithMetadata
from src.metrics import convert_model_outputs_to_biomass

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 16
IMG_SIZE = 512

TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]

MODEL_CONFIGS = [
    {
        "name": "efficientnet_b4_metadata",
        "backbone": "efficientnet_b4",
        "model_dir": "models/efficientnet_b4_metadata",
        "weight": 0.4,
    },
    {
        "name": "resnet50_metadata",
        "backbone": "resnet50",
        "model_dir": "models/resnet50_metadata",
        "weight": 0.3,
    },
    {
        "name": "convnext_base_metadata",
        "backbone": "convnext_base.fb_in22k_ft_in1k",
        "model_dir": "models/convnext_base_metadata",
        "weight": 0.3,
    },
]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

test_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

def load_image(image_path):
    """Load and transform image."""
    full_path = f"data/raw/{image_path}"
    if not os.path.exists(full_path):
        full_path = f"data/raw/test/{os.path.basename(image_path)}"
    image = Image.open(full_path).convert("RGB")
    return test_transform(image)


def main():
    # Load test data
    test_df = pd.read_csv("data/raw/test.csv")
    print(f"Test samples: {len(test_df)}")
    
    all_preds = {}
    
    # Process each model
    for config in MODEL_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Processing {config['name']}")
        print(f"{'='*60}")
        
        model_dir = config["model_dir"]
        model_weight = config["weight"]
        
        if not os.path.exists(model_dir):
            print(f"⚠️ Model directory not found: {model_dir}")
            print("   Run training script first!")
            continue
        
        model_preds = {}
        
        # Process each fold
        for fold in range(5):
            model_path = f"{model_dir}/fold{fold}.pt"
            if not os.path.exists(model_path):
                print(f"⚠️ Model not found: {model_path}")
                continue
            
            print(f"Loading fold {fold}...")
            model = BiomassModelWithMetadata(
                backbone_name=config["backbone"]
            ).to(DEVICE)
            model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            model.eval()
            
            # Load all images
            unique_images = test_df['image_path'].unique()
            image_batch = []
            image_ids = []
            
            for img_path in unique_images:
                img_id = Path(img_path).stem
                try:
                    img_tensor = load_image(img_path)
                    image_batch.append(img_tensor)
                    image_ids.append(img_id)
                except Exception as e:
                    print(f"⚠️ Error loading {img_path}: {e}")
                    continue
            
            # Process in batches
            with torch.no_grad():
                for i in tqdm(range(0, len(image_batch), BATCH_SIZE), desc=f"Fold {fold}"):
                    batch_images = image_batch[i:i+BATCH_SIZE]
                    batch_ids = image_ids[i:i+BATCH_SIZE]
                    
                    batch_tensor = torch.stack(batch_images).to(DEVICE)
                    
                    # Predict (with refinement using predicted NDVI/Height)
                    preds = model(batch_tensor, use_refinement=True)
                    
                    # Convert to biomass
                    biomass_preds = convert_model_outputs_to_biomass(preds)
                    
                    # Store
                    for j, img_id in enumerate(batch_ids):
                        if img_id not in model_preds:
                            model_preds[img_id] = {t: [] for t in TARGETS}
                        
                        for target in TARGETS:
                            value = biomass_preds[target][j].cpu().item()
                            model_preds[img_id][target].append(value)
        
        # Average across folds
        for img_id in model_preds:
            if img_id not in all_preds:
                all_preds[img_id] = {t: [] for t in TARGETS}
            
            for target in TARGETS:
                avg_value = np.mean(model_preds[img_id][target])
                weighted_value = avg_value * model_weight
                all_preds[img_id][target].append(weighted_value)
    
    # Create submission
    submission_records = []
    for _, row in test_df.iterrows():
        img_id = Path(row['image_path']).stem
        target_name = row['target_name']
        
        if img_id in all_preds and target_name in all_preds[img_id]:
            final_pred = sum(all_preds[img_id][target_name])
        else:
            final_pred = 0.0
        
        submission_records.append({
            'sample_id': row['sample_id'],
            'target': max(0.0, final_pred)
        })
    
    submission = pd.DataFrame(submission_records)
    submission = submission.sort_values('sample_id').reset_index(drop=True)
    
    # Save
    output_path = "submission_metadata.csv"
    submission.to_csv(output_path, index=False)
    
    print(f"\n✅ Submission saved: {output_path}")
    print(f"Shape: {submission.shape}")
    print(submission.head())


if __name__ == "__main__":
    main()

