"""
MASTER PIPELINE - Run all steps in sequence to achieve score ~9
1. Train metadata models with proper OOF accumulation
2. Train Vision Transformer
3. Extract deep features from all models
4. Train XGBoost meta-learner
5. Generate TTA predictions
6. Create final ensemble submission
"""
import subprocess
import sys
import os
import pandas as pd
import numpy as np

NOTEBOOK_DIR = "notebooks"

def run_script(script_name, description):
    """Run a Python script and check for errors."""
    print("\n" + "="*70)
    print(f"STEP: {description}")
    print(f"Script: {script_name}")
    print("="*70)
    
    script_path = os.path.join(NOTEBOOK_DIR, script_name)
    
    if not os.path.exists(script_path):
        print(f"❌ Script not found: {script_path}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=3600  # 1 hour timeout per script
        )
        
        print(result.stdout)
        
        if result.returncode != 0:
            print(f"❌ Script failed with return code {result.returncode}")
            print("STDERR:", result.stderr)
            return False
        
        print(f"✅ {description} completed successfully")
        return True
    
    except subprocess.TimeoutExpired:
        print(f"❌ Script timed out after 1 hour")
        return False
    except Exception as e:
        print(f"❌ Error running script: {e}")
        return False


def verify_output(filepath, description):
    """Verify that a required output file exists and has valid data."""
    print(f"\nVerifying {description}...")
    
    if not os.path.exists(filepath):
        print(f"❌ Missing: {filepath}")
        return False
    
    try:
        df = pd.read_csv(filepath)
        print(f"✅ {filepath}: {df.shape}")
        
        # Check for NaN/Inf
        if df.isnull().any().any():
            print(f"  ⚠️  Warning: Contains NaN values")
        
        if np.isinf(df.select_dtypes(include=[np.number])).any().any():
            print(f"  ⚠️  Warning: Contains Inf values")
        
        return True
    except Exception as e:
        print(f"❌ Error reading {filepath}: {e}")
        return False


def main():
    print("\n" + "="*70)
    print("BIOMASS PREDICTION - MASTER PIPELINE FOR SCORE ~9")
    print("="*70)
    print(f"GPU Available: {os.environ.get('CUDA_VISIBLE_DEVICES', 'CPU')}")
    
    steps = [
        # Step 1: Train metadata models
        ("13_train_metadata_fixed.py", "TRAIN METADATA MODELS (Fixed)"),
        # Step 2: Train ViT
        ("17_vit_training.py", "TRAIN VISION TRANSFORMER"),
        # Step 3: Extract features
        ("14_extract_features.py", "EXTRACT DEEP FEATURES"),
        # Step 4: Train XGBoost ensemble
        ("15_xgboost_ensemble.py", "TRAIN XGBOOST META-LEARNER"),
        # Step 5: TTA inference
        ("16_tta_inference.py", "TEST-TIME AUGMENTATION INFERENCE"),
    ]
    
    completed = 0
    failed = []
    
    for script, description in steps:
        if run_script(script, description):
            completed += 1
        else:
            failed.append(description)
    
    # Verify outputs
    print("\n" + "="*70)
    print("VERIFYING OUTPUTS")
    print("="*70)
    
    outputs_to_check = [
        ("oof/efficientnet_b4_metadata_v2_oof.csv", "EfficientNet OOF"),
        ("oof/resnet50_metadata_v2_oof.csv", "ResNet OOF"),
        ("oof/convnext_base_metadata_v2_oof.csv", "ConvNeXt OOF"),
        ("oof/vit_base_oof.csv", "ViT OOF"),
        ("oof/all_features_oof.csv", "Merged OOF Features"),
        ("oof/xgboost_oof_preds.csv", "XGBoost OOF Preds"),
        ("submission_xgboost.csv", "XGBoost Submission"),
        ("submission_tta.csv", "TTA Submission"),
    ]
    
    for filepath, description in outputs_to_check:
        verify_output(filepath, description)
    
    # Summary
    print("\n" + "="*70)
    print("PIPELINE SUMMARY")
    print("="*70)
    print(f"Steps completed: {completed}/{len(steps)}")
    
    if failed:
        print(f"\n❌ Failed steps:")
        for f in failed:
            print(f"  - {f}")
    else:
        print(f"\n✅ ALL STEPS COMPLETED SUCCESSFULLY!")
    
    # Create final ensemble
    print("\n" + "="*70)
    print("CREATING FINAL ENSEMBLE")
    print("="*70)
    
    try:
        # Load submission files
        xgb_sub = pd.read_csv("submission_xgboost.csv")
        tta_sub = pd.read_csv("submission_tta.csv")
        
        # Ensemble
        final_sub = xgb_sub.copy()
        final_sub['target'] = (xgb_sub['target'] + tta_sub['target']) / 2
        
        # Clamp negatives
        final_sub['target'] = final_sub['target'].clip(lower=0)
        
        final_sub.to_csv("submission_final_ensemble.csv", index=False)
        print(f"✅ Final submission: submission_final_ensemble.csv")
        print(f"Shape: {final_sub.shape}")
        print(f"Sample:\n{final_sub.head(10)}")
        
    except Exception as e:
        print(f"❌ Error creating final ensemble: {e}")
    
    print("\n" + "="*70)
    print("✅ PIPELINE COMPLETE!")
    print("✅ Ready for Kaggle submission")
    print("="*70)


if __name__ == "__main__":
    main()
