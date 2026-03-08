"""
Stacking ensemble using Ridge regression.
This learns optimal weights for combining model predictions.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Paths
OOF_DIR = Path("oof")
TEST_PREDS_DIR = Path("test_preds")

# OOF predictions (for training the stacker)
CONVNEXT_OOF = OOF_DIR / "convnext_base_oof.csv"
EFFNET_OOF = OOF_DIR / "efficientnet_b4_oof.csv"
RESNET_OOF = OOF_DIR / "resnet50_oof.csv"

# Test predictions
CONVNEXT_TEST = TEST_PREDS_DIR / "convnext_test.csv"
EFFNET_TEST = TEST_PREDS_DIR / "effb3_test.csv"  # Note: might be effb3 or effb4
RESNET_TEST = TEST_PREDS_DIR / "resnet50_test.csv"

# Ground truth for training
TRAIN_WIDE = Path("data/processed/train_wide.csv")

TARGETS = [
    "Dry_Total_g",
    "Dry_Green_g",
    "Dry_Dead_g",
    "Dry_Clover_g",
    "GDM_g",
]

ALPHA = 1.0  # Ridge regularization


def load_and_prepare_oof(oof_path, name):
    """Load OOF predictions and prepare for stacking."""
    df = pd.read_csv(oof_path)
    # Ensure we have 'id' column
    if 'id' not in df.columns and 'image_path' in df.columns:
        df['id'] = df['image_path'].apply(lambda x: Path(x).stem)
    return df.set_index('id')[TARGETS].add_suffix(f'_{name}')


def load_and_prepare_test(test_path, name):
    """Load test predictions and prepare for stacking."""
    df = pd.read_csv(test_path)
    # Split sample_id to get image_id and target_name
    df[['image_id', 'target_name']] = df['sample_id'].str.split('__', expand=True)
    
    # Pivot to wide format
    wide = df.pivot(index='image_id', columns='target_name', values='target')
    wide.columns = [f'{col}_{name}' for col in wide.columns]
    
    return wide


def main():
    print("\n" + "="*60)
    print("STACKING ENSEMBLE")
    print("="*60)
    
    # ==================== TRAIN STACKER ====================
    print("\n1. Loading OOF predictions...")
    
    # Load OOF predictions
    conv_oof = load_and_prepare_oof(CONVNEXT_OOF, "convnext")
    eff_oof = load_and_prepare_oof(EFFNET_OOF, "effnet")
    res_oof = load_and_prepare_oof(RESNET_OOF, "resnet")
    
    # Align indices
    common_ids = (
        set(conv_oof.index) &
        set(eff_oof.index) &
        set(res_oof.index)
    )
    
    conv_oof = conv_oof.loc[common_ids].sort_index()
    eff_oof = eff_oof.loc[common_ids].sort_index()
    res_oof = res_oof.loc[common_ids].sort_index()
    
    # Load ground truth
    gt = pd.read_csv(TRAIN_WIDE)
    if 'id' not in gt.columns:
        gt['id'] = gt['image_path'].apply(lambda x: Path(x).stem)
    gt = gt.set_index('id').loc[common_ids].sort_index()[TARGETS]
    
    print(f"   Aligned {len(common_ids)} samples")
    
    # ==================== TRAIN STACKER PER TARGET ====================
    print("\n2. Training stacker per target...")
    
    stacker_weights = {}
    stacked_oof = pd.DataFrame(index=common_ids)
    
    for target in TARGETS:
        # Prepare features (OOF predictions from base models)
        X = np.column_stack([
            conv_oof[f'{target}_convnext'].values,
            eff_oof[f'{target}_effnet'].values,
            res_oof[f'{target}_resnet'].values,
        ])
        
        y = gt[target].values
        
        # Train Ridge regressor
        stacker = Ridge(alpha=ALPHA)
        stacker.fit(X, y)
        
        # Predict OOF
        y_pred = stacker.predict(X)
        r2 = r2_score(y, y_pred)
        
        # Store
        stacked_oof[target] = y_pred
        stacker_weights[target] = {
            'convnext': stacker.coef_[0],
            'effnet': stacker.coef_[1],
            'resnet': stacker.coef_[2],
            'intercept': stacker.intercept_,
            'r2': r2,
        }
        
        print(f"   {target}: R² = {r2:.4f}")
        print(f"      Weights: ConvNeXt={stacker.coef_[0]:.3f}, "
              f"EffNet={stacker.coef_[1]:.3f}, ResNet={stacker.coef_[2]:.3f}")
    
    # Save stacked OOF
    stacked_oof.index.name = 'id'
    stacked_oof.to_csv(OOF_DIR / "stacked_oof_ridge.csv")
    print(f"\n   Saved: {OOF_DIR / 'stacked_oof_ridge.csv'}")
    
    # Save stacker weights
    weights_df = pd.DataFrame(stacker_weights).T
    weights_df.to_csv(OOF_DIR / "stacker_weights_ridge.csv")
    print(f"   Saved: {OOF_DIR / 'stacker_weights_ridge.csv'}")
    
    # ==================== APPLY TO TEST ====================
    print("\n3. Applying stacker to test predictions...")
    
    # Load test predictions
    try:
        conv_test = load_and_prepare_test(CONVNEXT_TEST, "convnext")
        eff_test = load_and_prepare_test(EFFNET_TEST, "effnet")
        res_test = load_and_prepare_test(RESNET_TEST, "resnet")
    except FileNotFoundError as e:
        print(f"   Warning: {e}")
        print("   Make sure test predictions exist. Run inference scripts first.")
        return
    
    # Align test indices
    test_common_ids = (
        set(conv_test.index) &
        set(eff_test.index) &
        set(res_test.index)
    )
    
    conv_test = conv_test.loc[test_common_ids].sort_index()
    eff_test = eff_test.loc[test_common_ids].sort_index()
    res_test = res_test.loc[test_common_ids].sort_index()
    
    # Stack predictions
    stacked_test = pd.DataFrame(index=test_common_ids)
    
    for target in TARGETS:
        X_test = np.column_stack([
            conv_test[f'{target}_convnext'].values,
            eff_test[f'{target}_effnet'].values,
            res_test[f'{target}_resnet'].values,
        ])
        
        # Get stacker for this target
        weights = stacker_weights[target]
        stacker = Ridge(alpha=ALPHA)
        stacker.coef_ = np.array([weights['convnext'], weights['effnet'], weights['resnet']])
        stacker.intercept_ = weights['intercept']
        
        stacked_test[target] = stacker.predict(X_test)
    
    # ==================== CREATE SUBMISSION ====================
    print("\n4. Creating submission file...")
    
    submission_records = []
    for img_id in stacked_test.index:
        for target in TARGETS:
            submission_records.append({
                'sample_id': f"{img_id}__{target}",
                'target': stacked_test.loc[img_id, target],
            })
    
    submission = pd.DataFrame(submission_records)
    submission.to_csv("submission_stacked.csv", index=False)
    
    print(f"   Saved: submission_stacked.csv")
    print(f"   Total rows: {len(submission)}")
    print("\n" + submission.head(10).to_string())
    
    print("\n✅ Stacking complete!")


if __name__ == "__main__":
    main()

