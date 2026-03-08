import torch
from torch.utils.data import DataLoader, random_split
import numpy as np
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model_efficientnet import BiomassModel
from src.loss import BiomassLoss

# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 6          # EfficientNet is heavier
EPOCHS = 10
LR = 2e-4               # Slightly lower LR for stability
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

# ---------------- DATA ----------------
dataset = BiomassDataset(
    csv_path="data/processed/train_wide.csv",
    image_root="data/raw"
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_ds, val_ds = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(SEED)
)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_ds,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ---------------- MODEL ----------------
model = BiomassModel().to(DEVICE)
loss_fn = BiomassLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# ---------------- TRAIN LOOP ----------------
for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0

    for batch in tqdm(train_loader, desc=f"Epoch {epoch+1} [TRAIN]"):
        images = batch["image"].to(DEVICE)
        targets = {k: batch[k].to(DEVICE) for k in loss_fn.weights}

        preds = model(images)
        loss = loss_fn(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # ---------------- VAL ----------------
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} [VAL]"):
            images = batch["image"].to(DEVICE)
            targets = {k: batch[k].to(DEVICE) for k in loss_fn.weights}

            preds = model(images)
            loss = loss_fn(preds, targets)
            val_loss += loss.item()

    val_loss /= len(val_loader)

    print(
        f"\nEpoch {epoch+1} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f}"
    )
