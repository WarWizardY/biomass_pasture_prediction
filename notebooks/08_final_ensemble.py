import pandas as pd
import numpy as np
from pathlib import Path

# ---------------- CONFIG ----------------
EFFB3_PATH = "test_preds/effb3_test.csv"
CONVNEXT_PATH = "test_preds/convnext_test.csv"
RESNET_PATH = "test_preds/resnet50_test.csv"

OUT_PATH = "submission.csv"

# Ensemble weights (strong default)
WEIGHTS = {
    "effb3": 0.45,
    "convnext": 0.35,
    "resnet": 0.20,
}

# ---------------- LOAD ----------------
eff = pd.read_csv(EFFB3_PATH)
conv = pd.read_csv(CONVNEXT_PATH)
res = pd.read_csv(RESNET_PATH)

# ---------------- STANDARDIZE ----------------
def prepare(df, name):
    df = df.copy()
    df["model"] = name

    # Split sample_id → image_id + target_name
    df[["image_id", "target_name"]] = df["sample_id"].str.split("__", expand=True)

    return df

eff = prepare(eff, "effb3")
conv = prepare(conv, "convnext")
res = prepare(res, "resnet")

# ---------------- CONCAT ----------------
df = pd.concat([eff, conv, res], ignore_index=True)

# ---------------- ENSEMBLE ----------------
df["weight"] = df["model"].map(WEIGHTS)
df["weighted_pred"] = df["target"] * df["weight"]

ensemble = (
    df.groupby(["image_id", "target_name"], as_index=False)
      .agg(weighted_target=("weighted_pred", "sum"))
)

# ---------------- REBUILD sample_id ----------------
ensemble["sample_id"] = (
    ensemble["image_id"] + "__" + ensemble["target_name"]
)

submission = ensemble[["sample_id", "weighted_target"]]
submission = submission.rename(columns={"weighted_target": "target"})

# ---------------- SANITY ----------------
assert submission["target"].isna().sum() == 0
assert len(submission) % 5 == 0

# ---------------- SAVE ----------------
submission.to_csv(OUT_PATH, index=False)

print("✅ Final ensemble complete")
print(f"Saved → {OUT_PATH}")
print(submission.head())
