import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import BiomassDataset
from src.model_convnext import BiomassModel


# ================= CONFIG =================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1

MODEL_DIR = "models/convnext"          # uploaded on Kaggle
OUT_PATH = "submission.csv"

TARGETS = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g",
]


# ================= DATA =================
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


# ================= INFERENCE =================
all_preds = []

for fold in range(5):
    print(f"\nLoading ConvNeXt fold {fold}")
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

            # ---------- RECONSTRUCTION ----------
            total = torch.expm1(preds["log_total"]).clamp(min=0)

            final = {
                "Dry_Total_g": total,
                "Dry_Green_g": preds["frac_green"] * total,
                "Dry_Dead_g": preds["frac_dead"] * total,
                "Dry_Clover_g": preds["frac_clover"] * total,
                "GDM_g": preds["frac_gdm"] * total,
            }

            # ---------- SAVE ----------
            for i, img_id in enumerate(ids):
                for t in TARGETS:
                    all_preds.append({
                        "sample_id": f"{img_id}__{t}",
                        "target": final[t][i].item()
                    })


# ================= SAVE SUBMISSION =================
df = pd.DataFrame(all_preds)
df.to_csv(OUT_PATH, index=False)

print("\n✅ Inference complete")
print(f"Saved submission → {OUT_PATH}")
print(df.head())
