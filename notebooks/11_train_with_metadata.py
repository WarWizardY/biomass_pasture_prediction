"""
Train models with metadata prediction (NDVI + Height).
This should significantly improve performance.
"""
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model_with_metadata import BiomassModelWithMetadata
from src.loss_with_metadata import BiomassLossWithMetadata

# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4  # Reduced for larger models
EPOCHS = 15  # More epochs for better convergence
LR = 1e-4
N_FOLDS = 5
SEED = 42
IMG_SIZE = 512  # Increased resolution!

torch.manual_seed(SEED)
np.random.seed(SEED)

# Model configurations
MODEL_CONFIGS = [
    {
        "name": "efficientnet_b4",
        "backbone": "efficientnet_b4",
        "model_dir": "models/efficientnet_b4_metadata",
    },
    {
        "name": "resnet50",
        "backbone": "resnet50",
        "model_dir": "models/resnet50_metadata",
    },
    {
        "name": "convnext_base",
        "backbone": "convnext_base.fb_in22k_ft_in1k",
        "model_dir": "models/convnext_base_metadata",
    },
]

# ================= DATA =================
def load_train_data():
    """Load and prepare training data with metadata."""
    df = pd.read_csv("data/processed/train_wide.csv")
    
    # Ensure we have metadata columns
    required_cols = ["Pre_GSHH_NDVI", "Height_Ave_cm"]
    for col in required_cols:
        if col not in df.columns:
            # Load from raw train.csv if needed
            raw_df = pd.read_csv("data/raw/train.csv")
            # Get unique values per image
            meta = raw_df.groupby("image_path")[col].first().reset_index()
            df = df.merge(meta, on="image_path", how="left")
    
    return df.reset_index(drop=True)


# ================= CUSTOM DATASET =================
class BiomassDatasetWithMetadata(BiomassDataset):
    """Extended dataset that includes metadata."""
    
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        
        if self.mode != "test":
            row = self.df.iloc[idx]
            # Add metadata
            item["Pre_GSHH_NDVI"] = torch.tensor(
                row.get("Pre_GSHH_NDVI", 0.5), dtype=torch.float32
            )
            item["Height_Ave_cm"] = torch.tensor(
                row.get("Height_Ave_cm", 5.0), dtype=torch.float32
            )
        
        return item


# ================= TRAINING LOOP =================
def train_fold(model, train_loader, val_loader, optimizer, loss_fn, epochs, device):
    """Train one fold."""
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]")
        for batch in pbar:
            images = batch["image"].to(device)
            
            targets = {
                "Dry_Green_g": batch["Dry_Green_g"].to(device),
                "Dry_Dead_g": batch["Dry_Dead_g"].to(device),
                "Dry_Clover_g": batch["Dry_Clover_g"].to(device),
                "GDM_g": batch["GDM_g"].to(device),
                "Dry_Total_g": batch["Dry_Total_g"].to(device),
                "Pre_GSHH_NDVI": batch["Pre_GSHH_NDVI"].to(device),
                "Height_Ave_cm": batch["Height_Ave_cm"].to(device),
            }
            
            preds = model(images)
            loss = loss_fn(preds, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        # Validation
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [VAL]"):
                images = batch["image"].to(device)
                targets = {
                    "Dry_Green_g": batch["Dry_Green_g"].to(device),
                    "Dry_Dead_g": batch["Dry_Dead_g"].to(device),
                    "Dry_Clover_g": batch["Dry_Clover_g"].to(device),
                    "GDM_g": batch["GDM_g"].to(device),
                    "Dry_Total_g": batch["Dry_Total_g"].to(device),
                    "Pre_GSHH_NDVI": batch["Pre_GSHH_NDVI"].to(device),
                    "Height_Ave_cm": batch["Height_Ave_cm"].to(device),
                }
                
                preds = model(images)
                loss = loss_fn(preds, targets)
                val_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            print(f"  → New best validation loss: {best_val_loss:.4f}")
    
    return best_val_loss


# ================= MAIN TRAINING =================
def main():
    # Load data
    print("Loading training data...")
    df = load_train_data()
    print(f"Loaded {len(df)} samples")
    
    # Train each model
    for config in MODEL_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Training {config['name']} with metadata prediction")
        print(f"{'='*60}")
        
        model_dir = config["model_dir"]
        os.makedirs(model_dir, exist_ok=True)
        
        # Create dataset with metadata
        dataset = BiomassDatasetWithMetadata(
            csv_path="data/processed/train_wide.csv",
            image_root="data/raw",
            mode="train",
            img_size=IMG_SIZE,
            df=df  # Pass df directly
        )
        
        # K-Fold CV
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        oof_records = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
            print(f"\n{'='*40}")
            print(f"FOLD {fold+1}/{N_FOLDS}")
            print(f"{'='*40}")
            
            train_ds = Subset(dataset, train_idx)
            val_ds = Subset(dataset, val_idx)
            
            train_loader = DataLoader(
                train_ds,
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=0,
                pin_memory=True
            )
            
            val_loader = DataLoader(
                val_ds,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0,
                pin_memory=True
            )
            
            # Create model
            model = BiomassModelWithMetadata(
                backbone_name=config["backbone"]
            ).to(DEVICE)
            
            loss_fn = BiomassLossWithMetadata(ndvi_weight=0.1, height_weight=0.1)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=LR,
                weight_decay=1e-4
            )
            
            # Train
            best_val_loss = train_fold(
                model, train_loader, val_loader, optimizer, loss_fn, EPOCHS, DEVICE
            )
            
            # Save model
            torch.save(
                model.state_dict(),
                f"{model_dir}/fold{fold}.pt"
            )
            print(f"✅ Saved model: {model_dir}/fold{fold}.pt")
            
            # OOF predictions
            model.eval()
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="OOF predictions"):
                    images = batch["image"].to(DEVICE)
                    preds = model(images, use_refinement=True)
                    
                    # Convert to biomass
                    from src.metrics import convert_model_outputs_to_biomass
                    biomass_preds = convert_model_outputs_to_biomass(preds)
                    
                    # Store
                    for i, idx in enumerate(val_idx):
                        img_path = df.iloc[idx]["image_path"]
                        img_id = os.path.splitext(os.path.basename(img_path))[0]
                        
                        oof_records.append({
                            "id": img_id,
                            "fold": fold,
                            "Dry_Total_g": biomass_preds["Dry_Total_g"][i].cpu().item(),
                            "Dry_Green_g": biomass_preds["Dry_Green_g"][i].cpu().item(),
                            "Dry_Dead_g": biomass_preds["Dry_Dead_g"][i].cpu().item(),
                            "Dry_Clover_g": biomass_preds["Dry_Clover_g"][i].cpu().item(),
                            "GDM_g": biomass_preds["GDM_g"][i].cpu().item(),
                            "ndvi_pred": preds["ndvi"][i].cpu().item(),
                            "height_pred": preds["height"][i].cpu().item(),
                        })
        
        # Save OOF
        oof_df = pd.DataFrame(oof_records)
        oof_path = f"oof/{config['name']}_metadata_oof.csv"
        os.makedirs("oof", exist_ok=True)
        oof_df.to_csv(oof_path, index=False)
        print(f"\n✅ Saved OOF: {oof_path}")
        print(f"✅ Training complete for {config['name']}")


if __name__ == "__main__":
    main()

