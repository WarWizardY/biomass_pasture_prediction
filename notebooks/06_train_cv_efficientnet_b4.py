import os
import os.path as osp
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model_efficientnet_b4 import BiomassModel
from src.loss import BiomassLoss


# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4          # EfficientNet-B4 sweet spot
EPOCHS = 10
LR = 1.5e-4
N_FOLDS = 5
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

os.makedirs("models/efficientnet_b4", exist_ok=True)
os.makedirs("oof", exist_ok=True)


# ================= DATA =================
dataset = BiomassDataset(
    csv_path="data/processed/train_wide.csv",
    image_root="data/raw",
    mode="train"
)

df = dataset.df.reset_index(drop=True)

kf = KFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)

oof_records = []


# ================= CV LOOP =================
for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
    print(f"\n================ FOLD {fold+1}/{N_FOLDS} ================")

    train_ds = Subset(dataset, train_idx)
    val_ds   = Subset(dataset, val_idx)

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

    model = BiomassModel().to(DEVICE)
    loss_fn = BiomassLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    # ================= TRAIN =================
    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(
            train_loader,
            desc=f"Fold {fold} Epoch {epoch+1}/{EPOCHS} [TRAIN]"
        )

        for batch in pbar:
            images = batch["image"].to(DEVICE)

            targets = {
                "Dry_Green_g": batch["Dry_Green_g"].to(DEVICE),
                "Dry_Dead_g": batch["Dry_Dead_g"].to(DEVICE),
                "Dry_Clover_g": batch["Dry_Clover_g"].to(DEVICE),
                "GDM_g": batch["GDM_g"].to(DEVICE),
                "Dry_Total_g": batch["Dry_Total_g"].to(DEVICE),
            }

            preds = model(images)
            loss = loss_fn(preds, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ================= SAVE MODEL =================
    torch.save(
        model.state_dict(),
        f"models/efficientnet_b4/fold{fold}.pt"
    )

    # ================= OOF =================
    model.eval()
    with torch.no_grad():
        ptr = 0
        for batch in tqdm(val_loader, desc=f"Fold {fold} [OOF]"):
            images = batch["image"].to(DEVICE)
            preds = model(images)

            total = torch.expm1(preds["log_total"]).clamp(min=0)

            bs = images.size(0)
            idxs = val_idx[ptr:ptr + bs]
            ptr += bs

            for i, ds_idx in enumerate(idxs):
                img_path = df.iloc[ds_idx]["image_path"]
                img_id = osp.splitext(osp.basename(img_path))[0]

                oof_records.append({
                    "id": img_id,
                    "Dry_Total_g": total[i].item(),
                    "Dry_Green_g": (preds["frac_green"][i] * total[i]).item(),
                    "Dry_Dead_g": (preds["frac_dead"][i] * total[i]).item(),
                    "Dry_Clover_g": (preds["frac_clover"][i] * total[i]).item(),
                    "GDM_g": (preds["frac_gdm"][i] * total[i]).item(),
                })


# ================= SAVE OOF =================
pd.DataFrame(oof_records).to_csv(
    "oof/efficientnet_b4_oof.csv",
    index=False
)

print("\n✅ EfficientNet-B4 CV training complete.")
