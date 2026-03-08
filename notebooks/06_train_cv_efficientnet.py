import os
import os.path as osp
import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model_efficientnet import BiomassModel
from src.loss import BiomassLoss

# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 6
EPOCHS = 8
LR = 2e-4
N_FOLDS = 5
SEED = 42

TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]

torch.manual_seed(SEED)
np.random.seed(SEED)

os.makedirs("models/effb3", exist_ok=True)
os.makedirs("oof", exist_ok=True)

# ================= DATA =================
full_dataset = BiomassDataset(
    csv_path="data/processed/train_wide.csv",
    image_root="data/raw"
)

train_df = full_dataset.df.reset_index(drop=True)

kf = KFold(
    n_splits=N_FOLDS,
    shuffle=True,
    random_state=SEED
)

oof_records = []

# ================= CV LOOP =================
for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
    print(f"\n================ FOLD {fold+1}/{N_FOLDS} ================")

    train_ds = Subset(full_dataset, train_idx)
    val_ds = Subset(full_dataset, val_idx)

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # ================= TRAIN =================
    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch+1} [TRAIN]")

        for batch in pbar:
            images = batch["image"].to(DEVICE)
            targets = {k: batch[k].to(DEVICE) for k in TARGETS}

            preds = model(images)
            loss = loss_fn(preds, targets)  # ✅ FIXED

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ================= SAVE CHECKPOINT =================
    torch.save(
        model.state_dict(),
        f"models/effb3/fold{fold}.pt"
    )

    # ================= OOF =================
    model.eval()
    with torch.no_grad():
        val_ptr = 0

        for batch in tqdm(val_loader, desc=f"Fold {fold} [OOF]"):
            images = batch["image"].to(DEVICE)
            preds = model(images)

            bs = images.size(0)
            batch_indices = val_idx[val_ptr:val_ptr + bs]
            val_ptr += bs

            for i, ds_idx in enumerate(batch_indices):
                img_path = train_df.iloc[ds_idx]["image_path"]
                img_id = osp.splitext(osp.basename(img_path))[0]

                rec = {"id": img_id}
                for t in TARGETS:
                    rec[t] = preds[t][i].item()

                oof_records.append(rec)

# ================= SAVE OOF =================
oof_df = pd.DataFrame(oof_records)
oof_df.to_csv("oof/effb3_oof.csv", index=False)

print("\nCV EfficientNet-B3 complete with checkpoints.")
