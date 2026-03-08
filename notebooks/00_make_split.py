import pandas as pd
from sklearn.model_selection import train_test_split

# Load full training data
df = pd.read_csv("data/processed/train_wide.csv")

# Split 80% train, 20% val
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42)

# Save split files
train_df.to_csv("data/processed/train_wide.csv", index=False)
val_df.to_csv("data/processed/val_wide.csv", index=False)

print(f"✅ Split complete: {len(train_df)} train rows, {len(val_df)} val rows")
