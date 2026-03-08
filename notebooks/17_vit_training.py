"""
Vision Transformer Fine-tuning
Add ViT-B as an additional model for better ensemble diversity.
Transformers work differently from CNNs and often capture different features.
"""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm
from transformers import ViTImageProcessor, ViTForImageClassification, AutoImageProcessor, AutoModel

from src.dataset import BiomassDataset

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
EPOCHS = 12
LR = 5e-5
N_FOLDS = 5
SEED = 42
IMG_SIZE = 384  # ViT standard size

torch.manual_seed(SEED)
np.random.seed(SEED)


class ViTBiomassModel(nn.Module):
    """ViT-based model for biomass prediction."""
    
    def __init__(self, pretrained_model="google/vit-base-patch16-384"):
        super().__init__()
        
        # Load pretrained ViT
        self.processor = AutoImageProcessor.from_pretrained(pretrained_model)
        self.vit = AutoModel.from_pretrained(pretrained_model)
        
        # Feature dimension from ViT
        feature_dim = self.vit.config.hidden_size  # 768
        
        # Heads for each target
        self.dry_total_head = nn.Linear(feature_dim, 1)
        self.dry_green_head = nn.Linear(feature_dim, 1)
        self.dry_dead_head = nn.Linear(feature_dim, 1)
        self.dry_clover_head = nn.Linear(feature_dim, 1)
        self.gdm_head = nn.Linear(feature_dim, 1)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # ViT forward
        outputs = self.vit(x)
        pooled = outputs.last_hidden_state[:, 0, :]  # Use [CLS] token
        pooled = self.dropout(pooled)
        
        # Predictions
        dry_total = self.dry_total_head(pooled).squeeze(-1)
        dry_green = self.dry_green_head(pooled).squeeze(-1)
        dry_dead = self.dry_dead_head(pooled).squeeze(-1)
        dry_clover = self.dry_clover_head(pooled).squeeze(-1)
        gdm = self.gdm_head(pooled).squeeze(-1)
        
        return {
            "Dry_Total_g": dry_total,
            "Dry_Green_g": dry_green,
            "Dry_Dead_g": dry_dead,
            "Dry_Clover_g": dry_clover,
            "GDM_g": gdm,
        }


class BiomassLoss(nn.Module):
    """Weighted loss for biomass targets."""
    
    def __init__(self):
        super().__init__()
        self.weights = {
            "Dry_Total_g": 0.5,
            "Dry_Green_g": 0.1,
            "Dry_Dead_g": 0.1,
            "Dry_Clover_g": 0.1,
            "GDM_g": 0.2,
        }
        self.mse = nn.MSELoss()
    
    def forward(self, outputs, targets):
        loss = 0.0
        for target_name in targets.keys():
            target_loss = self.mse(outputs[target_name], targets[target_name])
            loss += self.weights[target_name] * target_loss
        return loss


class ViTBiomassDataset(BiomassDataset):
    """Dataset with ViT preprocessing."""
    
    def __init__(self, *args, processor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.processor = processor
    
    def __getitem__(self, idx):
        # Get base item
        item = super().__getitem__(idx)
        
        # Process image for ViT
        if self.processor:
            from PIL import Image
            import io
            # Convert tensor back to PIL for processor
            img_tensor = item['image']
            # Denormalize
            img_tensor = img_tensor * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_tensor = img_tensor + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            img_tensor = (img_tensor * 255).byte()
            
            # Process through ViT processor
            processed = self.processor(
                Image.fromarray(img_tensor.permute(1, 2, 0).numpy()),
                return_tensors="pt"
            )
            item['image'] = processed['pixel_values'].squeeze(0)
        
        return item


def train_vit_fold(model, train_loader, val_loader, optimizer, loss_fn, scheduler, epochs, device):
    """Train one fold."""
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
            }
            
            outputs = model(images)
            loss = loss_fn(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        scheduler.step()
        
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
                }
                
                outputs = model(images)
                loss = loss_fn(outputs, targets)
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
    print("="*60)
    print("VISION TRANSFORMER FINE-TUNING")
    print("="*60)
    
    print("\nLoading training data...")
    df = pd.read_csv("data/processed/train_wide.csv")
    print(f"Loaded {len(df)} samples")
    
    model_dir = "models/vit_base"
    os.makedirs(model_dir, exist_ok=True)
    
    # Load processor once
    processor = AutoImageProcessor.from_pretrained("google/vit-base-patch16-384")
    
    dataset = ViTBiomassDataset(
        csv_path="data/processed/train_wide.csv",
        image_root="data/raw",
        mode="train",
        img_size=IMG_SIZE,
        processor=processor,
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
        
        model = ViTBiomassModel().to(DEVICE)
        
        # Freeze ViT backbone, only train heads
        for param in model.vit.parameters():
            param.requires_grad = False
        
        loss_fn = BiomassLoss()
        
        # Only optimize head parameters
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=LR,
            weight_decay=1e-5
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        
        best_val_loss = train_vit_fold(
            model, train_loader, val_loader, optimizer, loss_fn, scheduler, EPOCHS, DEVICE
        )
        
        # Unfreeze for fine-tuning last few layers
        for param in model.vit.encoder.layer[-2:].parameters():
            param.requires_grad = True
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR/10, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS//2)
        
        print(f"\nFine-tuning last layers...")
        train_vit_fold(
            model, train_loader, val_loader, optimizer, loss_fn, scheduler, EPOCHS//2, DEVICE
        )
        
        torch.save(model.state_dict(), f"{model_dir}/fold{fold}.pt")
        print(f"✅ Saved: {model_dir}/fold{fold}.pt")
        
        # OOF predictions
        print(f"Generating OOF predictions...")
        model.eval()
        
        batch_idx = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="OOF predictions"):
                images = batch["image"].to(DEVICE)
                outputs = model(images)
                
                batch_size = images.shape[0]
                
                for i in range(batch_size):
                    actual_idx = val_idx[batch_idx * BATCH_SIZE + i]
                    img_path = df.iloc[actual_idx]["image_path"]
                    img_id = os.path.splitext(os.path.basename(img_path))[0]
                    
                    oof_records.append({
                        "id": img_id,
                        "fold": fold,
                        "Dry_Total_g": outputs["Dry_Total_g"][i].cpu().item(),
                        "Dry_Green_g": outputs["Dry_Green_g"][i].cpu().item(),
                        "Dry_Dead_g": outputs["Dry_Dead_g"][i].cpu().item(),
                        "Dry_Clover_g": outputs["Dry_Clover_g"][i].cpu().item(),
                        "GDM_g": outputs["GDM_g"][i].cpu().item(),
                    })
                
                batch_idx += 1
    
    oof_df = pd.DataFrame(oof_records)
    oof_path = "oof/vit_base_oof.csv"
    os.makedirs("oof", exist_ok=True)
    oof_df.to_csv(oof_path, index=False)
    print(f"\n✅ Saved OOF: {oof_path}")
    print(f"✅ ViT training complete!")


if __name__ == "__main__":
    main()
