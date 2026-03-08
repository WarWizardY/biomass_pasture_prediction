import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model_efficientnet import BiomassModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
MODEL_DIR = "models/effb3"
OUT_PATH = "test_preds/effb3_test.csv"

TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]

# ---------- DATA ----------
test_dataset = BiomassDataset(
    csv_path="data/raw/test.csv",
    image_root="data/raw",
    mode="test"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

all_preds = []

# ---------- INFERENCE ----------
for fold in range(5):
    print(f"\nLoading EfficientNet-B3 fold {fold}")
    model = BiomassModel().to(DEVICE)
    model.load_state_dict(
        torch.load(f"{MODEL_DIR}/fold{fold}.pt", map_location=DEVICE)
    )
    model.eval()

    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Fold {fold} [TEST]"):
            images = batch["image"].to(DEVICE)
            ids = batch["id"]

            preds = model(images)

            for i, img_id in enumerate(ids):
                for t in TARGETS:
                    all_preds.append({
                        "sample_id": f"{img_id}__{t}",
                        "target": preds[t][i].item()
                    })

# ---------- SAVE ----------
df = pd.DataFrame(all_preds)
df.to_csv(OUT_PATH, index=False)
print(f"\n✅ EfficientNet test predictions saved → {OUT_PATH}")
