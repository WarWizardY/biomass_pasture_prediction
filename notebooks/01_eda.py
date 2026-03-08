import os
import pandas as pd
import numpy as np

DATA_DIR = "../data/raw"

TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
TEST_CSV = os.path.join(DATA_DIR, "test.csv")

# -----------------------------
# 1. LOAD DATA
# -----------------------------
train = pd.read_csv(TRAIN_CSV)
test = pd.read_csv(TEST_CSV)

print("Train shape (long format):", train.shape)
print("Test shape (long format):", test.shape)
print("\nTarget names:", train["target_name"].unique())

# -----------------------------
# 2. BASIC SANITY CHECKS
# -----------------------------
print("\nMissing values (train):")
print(train.isna().sum())

print("\nUnique images in train:", train["image_path"].nunique())
print("Rows per image (should be 5):")
print(train.groupby("image_path").size().value_counts())

# -----------------------------
# 3. PIVOT TO IMAGE-LEVEL TABLE
# -----------------------------
meta_cols = [
    "image_path",
    "Sampling_Date",
    "State",
    "Species",
    "Pre_GSHH_NDVI",
    "Height_Ave_cm",
]

train_wide = (
    train
    .pivot_table(
        index=meta_cols,
        columns="target_name",
        values="target",
        aggfunc="first"
    )
    .reset_index()
)

print("\nTrain shape (wide format):", train_wide.shape)
print(train_wide.head())

# -----------------------------
# 4. TARGET DISTRIBUTIONS
# -----------------------------
targets = [
    "Dry_Clover_g",
    "Dry_Dead_g",
    "Dry_Green_g",
    "GDM_g",
    "Dry_Total_g",
]

print("\nTarget statistics (raw grams):")
print(train_wide[targets].describe())

# Log-space stats (important for R² stability)
log_targets = np.log1p(train_wide[targets])
print("\nTarget statistics (log1p):")
print(log_targets.describe())

# -----------------------------
# 5. PHYSICAL CONSISTENCY CHECKS
# -----------------------------
train_wide["sum_components"] = (
    train_wide["Dry_Green_g"]
    + train_wide["Dry_Dead_g"]
    + train_wide["Dry_Clover_g"]
)

train_wide["component_error"] = (
    train_wide["sum_components"] - train_wide["Dry_Total_g"]
)

print("\nComponent consistency:")
print(train_wide["component_error"].describe())

print(
    "Mean abs component error:",
    np.mean(np.abs(train_wide["component_error"]))
)

# GDM check
train_wide["gdm_error"] = (
    train_wide["GDM_g"]
    - (train_wide["Dry_Green_g"] + train_wide["Dry_Clover_g"])
)

print("\nGDM consistency:")
print(train_wide["gdm_error"].describe())

# -----------------------------
# 6. CORRELATIONS (WHAT MATTERS)
# -----------------------------
corr = train_wide[
    ["Pre_GSHH_NDVI", "Height_Ave_cm"] + targets
].corr()

print("\nCorrelation matrix:")
print(corr)

# -----------------------------
# 7. NDVI & HEIGHT BINS (NONLINEARITY CHECK)
# -----------------------------
train_wide["ndvi_bin"] = pd.qcut(
    train_wide["Pre_GSHH_NDVI"], q=5, duplicates="drop"
)

ndvi_grouped = train_wide.groupby("ndvi_bin")[targets].mean()
print("\nMean targets by NDVI bin:")
print(ndvi_grouped)

train_wide["height_bin"] = pd.qcut(
    train_wide["Height_Ave_cm"], q=5, duplicates="drop"
)

height_grouped = train_wide.groupby("height_bin")[targets].mean()
print("\nMean targets by Height bin:")
print(height_grouped)

# -----------------------------
# 8. SAVE CLEAN IMAGE-LEVEL CSV
# -----------------------------
OUTPUT_CSV = "../data/processed/train_wide.csv"
os.makedirs("../data/processed", exist_ok=True)

train_wide.to_csv(OUTPUT_CSV, index=False)
print("\nSaved processed training data to:", OUTPUT_CSV)

print("\nEDA COMPLETE.")
