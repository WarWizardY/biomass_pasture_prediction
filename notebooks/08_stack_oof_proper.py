import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# ==============================
# PATHS (MATCH YOUR FOLDER)
# ==============================
OOF_DIR = Path("oof")
DATA_DIR = Path("data/processed")

CONVNEXT_OOF = OOF_DIR / "convnext_base_oof.csv"
EFFNET_OOF   = OOF_DIR / "efficientnet_b4_oof.csv"
RESNET_OOF   = OOF_DIR / "resnet50_oof.csv"

TRAIN_WIDE = DATA_DIR / "train_wide.csv"

TARGETS = [
    "Dry_Total_g",
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
]

ALPHA = 1.0  # ridge regularization

# ==============================
# LOAD OOF FILES
# ==============================
conv = pd.read_csv(CONVNEXT_OOF)
eff  = pd.read_csv(EFFNET_OOF)
res  = pd.read_csv(RESNET_OOF)

# ==============================
# LOAD GROUND TRUTH
# ==============================
gt = pd.read_csv(TRAIN_WIDE)

# extract ID from image_path
gt["id"] = gt["image_path"].apply(lambda x: Path(x).stem)

# ==============================
# ALIGN IDS
# ==============================
common_ids = (
    set(conv["id"])
    & set(eff["id"])
    & set(res["id"])
    & set(gt["id"])
)

conv = conv[conv["id"].isin(common_ids)].sort_values("id").reset_index(drop=True)
eff  = eff[eff["id"].isin(common_ids)].sort_values("id").reset_index(drop=True)
res  = res[res["id"].isin(common_ids)].sort_values("id").reset_index(drop=True)
gt   = gt[gt["id"].isin(common_ids)].sort_values("id").reset_index(drop=True)

assert list(conv["id"]) == list(gt["id"]), "ID mismatch after alignment"

# ==============================
# STACKING
# ==============================
stacked_oof = pd.DataFrame({"id": conv["id"]})
weights = {}

print("\n================ STACKING RESULTS (REAL OOF) ================\n")

for tgt in TARGETS:
    X = np.stack(
        [
            conv[tgt].values,
            eff[tgt].values,
            res[tgt].values,
        ],
        axis=1,
    )

    y = gt[tgt].values

    model = Ridge(alpha=ALPHA)
    model.fit(X, y)

    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    stacked_oof[tgt] = y_pred
    weights[tgt] = model.coef_

    print(f"{tgt}")
    print(f"  R² (OOF): {r2:.4f}")
    print(
        "  Weights [ConvNeXt_base, EffNet_B4, ResNet50]:",
        np.round(model.coef_, 4),
    )
    print()

# ==============================
# SAVE
# ==============================
OOF_DIR.mkdir(exist_ok=True, parents=True)

stacked_oof.to_csv(OOF_DIR / "stacked_oof.csv", index=False)

pd.DataFrame(weights, index=["ConvNeXt_base", "EffNet_B4", "ResNet50"]).T.to_csv(
    OOF_DIR / "stacking_weights.csv"
)

print("✅ Saved: oof/stacked_oof.csv")
print("✅ Saved: oof/stacking_weights.csv")
