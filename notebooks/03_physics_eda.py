import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "train_wide.csv"

df = pd.read_csv(DATA)


print("Num samples:", len(df))
print(df.columns)

# Consistency checks
df["total_err"] = (
    df["Dry_Total_g"]
    - (df["Dry_Green_g"] + df["Dry_Dead_g"] + df["Dry_Clover_g"])
)

df["gdm_err"] = (
    df["GDM_g"]
    - (df["Dry_Green_g"] + df["Dry_Clover_g"])
)

print("Mean |Total consistency error|:",
      df["total_err"].abs().mean())

print("Mean |GDM consistency error|:",
      df["gdm_err"].abs().mean())


# Avoid divide-by-zero
eps = 1e-3

df["Total_per_cm"] = df["Dry_Total_g"] / (df["Height_Ave_cm"] + eps)
df["GDM_per_cm"]   = df["GDM_g"] / (df["Height_Ave_cm"] + eps)

print(df[[
    "Total_per_cm",
    "GDM_per_cm"
]].describe())

corrs = {
    "NDVI_vs_Total": df["Pre_GSHH_NDVI"].corr(df["Dry_Total_g"]),
    "Height_vs_Total": df["Height_Ave_cm"].corr(df["Dry_Total_g"]),
    "NDVI_vs_Total_per_cm": df["Pre_GSHH_NDVI"].corr(df["Total_per_cm"]),
    "Height_vs_Total_per_cm": df["Height_Ave_cm"].corr(df["Total_per_cm"]),
}

for k, v in corrs.items():
    print(f"{k}: {v:.3f}")

df["frac_green"]  = df["Dry_Green_g"]  / (df["Dry_Total_g"] + eps)
df["frac_dead"]   = df["Dry_Dead_g"]   / (df["Dry_Total_g"] + eps)
df["frac_clover"] = df["Dry_Clover_g"] / (df["Dry_Total_g"] + eps)

print(df[[
    "frac_green",
    "frac_dead",
    "frac_clover"
]].describe())


targets = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g"
]

for t in targets:
    print(f"{t}: max/mean = {df[t].max() / df[t].mean():.2f}")

print("Unique dates:", df["Sampling_Date"].nunique())
print("Unique states:", df["State"].nunique())

# Find pairs with similar Dry_Total but potentially different visuals
df_sorted = df.sort_values("Dry_Total_g")

pairs = []
for i in range(len(df_sorted) - 1):
    a = df_sorted.iloc[i]
    b = df_sorted.iloc[i + 1]
    if abs(a["Dry_Total_g"] - b["Dry_Total_g"]) < 1.0:
        pairs.append((a["image_path"], b["image_path"], a["Dry_Total_g"]))

print("Example near-equal Total pairs:")
for p in pairs[:5]:
    print(p)

targets = [
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
    "Dry_Total_g"
]

for t in targets:
    cv = df[t].std() / (df[t].mean() + 1e-6)
    print(f"{t}: coeff of variation = {cv:.2f}")

df["max_frac"] = df[[
    "frac_green", "frac_dead", "frac_clover"
]].max(axis=1)

print(df["max_frac"].describe())

print(
    df.groupby("height_bin")[[
        "frac_green",
        "frac_dead",
        "frac_clover"
    ]].mean()
)

# Simulate 10% relative error per target
weights = {
    "Dry_Total_g": 0.5,
    "GDM_g": 0.2,
    "Dry_Green_g": 0.1,
    "Dry_Dead_g": 0.1,
    "Dry_Clover_g": 0.1
}

impact = {}
for t, w in weights.items():
    err = ((0.1 * df[t]) ** 2).mean()
    impact[t] = w * err

print("Weighted RSS impact of 10% error:")
for k, v in sorted(impact.items(), key=lambda x: -x[1]):
    print(k, v)
