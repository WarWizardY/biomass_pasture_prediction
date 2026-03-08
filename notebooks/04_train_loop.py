import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model import BiomassNet
from src.biomass_loss import biomass_loss


# ---------------- CONFIG ----------------
BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_CSV = "data/processed/train_wide.csv"
VAL_CSV   = "data/processed/val_wide.csv"
IMAGE_ROOT = "data/raw"

TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g"
]

WEIGHTS = {
    "Dry_Total_g": 0.5,
    "GDM_g": 0.2,
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1
}


# -------------- METRIC ------------------
def weighted_r2(preds, trues, weights):
    score = 0.0
    for k, w in weights.items():
        y_true = trues[k]
        y_pred = preds[k]
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - y_true.mean()) ** 2)
        r2 = 1.0 - ss_res / (ss_tot + 1e-9)
        score += w * r2
    return score


# -------------- DATA --------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

train_ds = BiomassDataset(
    csv_path=TRAIN_CSV,
    image_root=IMAGE_ROOT,
    transform=transform
)

val_ds = BiomassDataset(
    csv_path=VAL_CSV,
    image_root=IMAGE_ROOT,
    transform=transform
)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


# -------------- MODEL -------------------
model = BiomassNet(use_aux=False).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)


# -------------- TRAIN -------------------
for epoch in range(EPOCHS):
    model.train()
    train_logs = []

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} [TRAIN]"):
        images = batch["image"].to(DEVICE)
        targets = {k: batch[k].to(DEVICE) for k in TARGETS}

        optimizer.zero_grad()
        outputs = model(images)
        loss, details = biomass_loss(outputs, targets, WEIGHTS)
        loss.backward()
        optimizer.step()

        train_logs.append(details)

    train_stats = pd.DataFrame(train_logs).mean().to_dict()
    print(f"\nEpoch {epoch+1} TRAIN loss: {train_stats['total_loss']:.4f}")
    print("TRAIN breakdown:", {k: round(v, 4) for k, v in train_stats.items()})


    # -------- VALIDATION --------
    model.eval()
    preds = {k: [] for k in TARGETS}
    trues = {k: [] for k in TARGETS}

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [VAL]"):
            images = batch["image"].to(DEVICE)
            targets = {k: batch[k].to(DEVICE) for k in TARGETS}
            outputs = model(images)

            for k in TARGETS:
                preds[k].append(outputs[k].cpu().numpy())
                trues[k].append(targets[k].cpu().numpy())

    preds = {k: np.concatenate(v) for k, v in preds.items()}
    trues = {k: np.concatenate(v) for k, v in trues.items()}

    val_r2 = weighted_r2(preds, trues, WEIGHTS)
    print(f"VAL weighted R²: {val_r2:.4f}")
