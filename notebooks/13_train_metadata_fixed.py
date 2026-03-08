"""
FIXED version - Properly accumulates OOF predictions and trains comprehensive metadata models.
Fixes the IndexError bug in 11_train_with_metadata_FAST.py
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
BATCH_SIZE = 4
EPOCHS = 10  # Good balance
LR = 1e-4
N_FOLDS = 5  # Full 5-fold for better OOF
SEED = 42
IMG_SIZE = 512

torch.manual_seed(SEED)
np.random.seed(SEED)

# Train all 3 best models
MODEL_CONFIGS = [
    {
        "name": "efficientnet_b4",
        "backbone": "efficientnet_b4",
        "model_dir": "models/efficientnet_b4_metadata_v2",
    },
    {
        "name": "resnet50",
        "backbone": "resnet50",
        "model_dir": "models/resnet50_metadata_v2",
    },
    {
        "name": "convnext_base",
        "backbone": "convnext_base",
        "model_dir": "models/convnext_base_metadata_v2",
    },
]

# ================= DATA =================
def load_train_data():
    """Load and prepare training data with metadata."""
    df = pd.read_csv("data/processed/train_wide.csv")
    
    required_cols = ["Pre_GSHH_NDVI", "Height_Ave_cm"]
    for col in required_cols:
        if col not in df.columns:
            raw_df = pd.read_csv("data/raw/train.csv")
            meta = raw_df.groupby("image_path")[col].first().reset_index()
            df = df.merge(meta, on="image_path", how="left")
    
    return df.reset_index(drop=True)


class BiomassDatasetWithMetadata(BiomassDataset):
    """Extended dataset that includes metadata."""
    
    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        
        if self.mode != "test":
            row = self.df.iloc[idx]
            item["Pre_GSHH_NDVI"] = torch.tensor(
                row.get("Pre_GSHH_NDVI", 0.5), dtype=torch.float32
            )
            item["Height_Ave_cm"] = torch.tensor(
                row.get("Height_Ave_cm", 5.0), dtype=torch.float32
            )
        
        return item


def train_fold(model, train_loader, val_loader, optimizer, loss_fn, epochs, device):
    """Train one fold with early stopping."""
    best_val_loss = float('inf')
    patience = 4
    patience_counter = 0
    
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
            for batch in val_loader:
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
            patience_counter = 0
            print(f"  → New best validation loss: {best_val_loss:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  → Early stopping (no improvement for {patience} epochs)")
                break
    
    return best_val_loss


def main():
    print("Loading training data...")
    df = load_train_data()
    print(f"Loaded {len(df)} samples")
    
    for config in MODEL_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Training {config['name']} with metadata (FIXED)")
        print(f"  - Epochs: {EPOCHS}")
        print(f"  - Folds: {N_FOLDS}")
        print(f"{'='*60}")
        
        model_dir = config["model_dir"]
        os.makedirs(model_dir, exist_ok=True)
        
        dataset = BiomassDatasetWithMetadata(
            csv_path="data/processed/train_wide.csv",
            image_root="data/raw",
            mode="train",
            img_size=IMG_SIZE,
            df=df
        )
        
        kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        oof_records = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
            print(f"\n{'='*40}")
            print(f"FOLD {fold+1}/{N_FOLDS}")
            print(f"{'='*40}")
            
            train_ds = Subset(dataset, train_idx)
            val_ds = Subset(dataset, val_idx)
            
            train_loader = DataLoader(
                train_ds, batch_size=BATCH_SIZE, shuffle=True,
                num_workers=0, pin_memory=True
            )
            
            val_loader = DataLoader(
                val_ds, batch_size=BATCH_SIZE, shuffle=False,
                num_workers=0, pin_memory=True
            )
            
            model = BiomassModelWithMetadata(
                backbone_name=config["backbone"]
            ).to(DEVICE)
            
            loss_fn = BiomassLossWithMetadata(ndvi_weight=0.1, height_weight=0.1)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LR, weight_decay=1e-4
            )
            
            best_val_loss = train_fold(
                model, train_loader, val_loader, optimizer, loss_fn, EPOCHS, DEVICE
            )
            
            torch.save(model.state_dict(), f"{model_dir}/fold{fold}.pt")
            print(f"✅ Saved: {model_dir}/fold{fold}.pt")
            
            # ============ FIX: PROPERLY ACCUMULATE OOF PREDICTIONS ============
            print(f"Generating OOF predictions...")
            model.eval()
            with torch.no_grad():
                batch_idx = 0
                for batch in tqdm(val_loader, desc="OOF predictions"):
                    images = batch["image"].to(DEVICE)
                    preds = model(images, use_refinement=True)
                    
                    from src.metrics import convert_model_outputs_to_biomass
                    biomass_preds = convert_model_outputs_to_biomass(preds)
                    
                    # Get actual batch size (might be smaller for last batch)
                    batch_size = images.shape[0]
                    
                    # Iterate through actual batch predictions, not all val_idx
                    for i in range(batch_size):
                        # Get the actual index in the validation set
                        actual_idx = val_idx[batch_idx * BATCH_SIZE + i]
                        img_path = df.iloc[actual_idx]["image_path"]
                        img_id = os.path.splitext(os.path.basename(img_path))[0]
                        
                        oof_records.append({
                            "id": img_id,
                            "fold": fold,
                            "Dry_Total_g": biomass_preds["Dry_Total_g"][i].cpu().item(),
                            "Dry_Green_g": biomass_preds["Dry_Green_g"][i].cpu().item(),
                            "Dry_Dead_g": biomass_preds["Dry_Dead_g"][i].cpu().item(),
                            "Dry_Clover_g": biomass_preds["Dry_Clover_g"][i].cpu().item(),
                            "GDM_g": biomass_preds["GDM_g"][i].cpu().item(),
                        })
                    
                    batch_idx += 1
        
        oof_df = pd.DataFrame(oof_records)
        oof_path = f"oof/{config['name']}_metadata_v2_oof.csv"
        os.makedirs("oof", exist_ok=True)
        oof_df.to_csv(oof_path, index=False)
        print(f"\n✅ Saved OOF: {oof_path}")
        print(f"Shape: {oof_df.shape}")
        print(f"✅ {config['name']} training complete!\n")


if __name__ == "__main__":
    main()
