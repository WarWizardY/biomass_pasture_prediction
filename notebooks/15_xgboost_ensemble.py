"""
XGBoost Meta-Learner
Trains XGBoost on OOF features to make final predictions.
This should significantly improve over simple averaging.
"""
import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import joblib
from tqdm import tqdm

SEED = 42

def compute_weighted_r2(y_true, y_pred, weights):
    """Compute weighted R² like Kaggle scoring."""
    residuals = (y_true - y_pred) ** 2
    ss_res = np.sum(weights * residuals)
    weighted_mean = np.sum(weights * y_true) / np.sum(weights)
    ss_tot = np.sum(weights * (y_true - weighted_mean) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0


def train_xgboost_ensemble():
    """Train XGBoost on OOF features."""
    print("="*60)
    print("XGBOOST META-LEARNER TRAINING")
    print("="*60)
    
    # Load OOF features
    print("\nLoading OOF features...")
    oof_features = pd.read_csv("oof/all_features_oof.csv")
    print(f"Shape: {oof_features.shape}")
    
    # Load OOF targets
    print("Loading OOF targets...")
    raw_df = pd.read_csv("data/raw/train.csv")
    
    # Create mapping from image_id to targets
    img_to_targets = {}
    for _, row in raw_df.iterrows():
        img_id = os.path.splitext(os.path.basename(row['image_path']))[0]
        if img_id not in img_to_targets:
            img_to_targets[img_id] = {
                "Dry_Total_g": row["Dry_Total_g"],
                "Dry_Green_g": row["Dry_Green_g"],
                "Dry_Dead_g": row["Dry_Dead_g"],
                "Dry_Clover_g": row["Dry_Clover_g"],
                "GDM_g": row["GDM_g"],
            }
    
    # Prepare training data
    X = oof_features.drop("image_id", axis=1).values
    targets = ["Dry_Total_g", "Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g"]
    weights_dict = {
        "Dry_Total_g": 0.5,
        "Dry_Green_g": 0.1,
        "Dry_Dead_g": 0.1,
        "Dry_Clover_g": 0.1,
        "GDM_g": 0.2,
    }
    
    models = {}
    oof_preds = {target: np.zeros(len(oof_features)) for target in targets}
    
    for target in targets:
        print(f"\n{'='*40}")
        print(f"Training XGBoost for {target}")
        print(f"{'='*40}")
        
        # Prepare y
        y = np.array([img_to_targets.get(img_id, {}).get(target, 0) 
                     for img_id in oof_features["image_id"]])
        
        # CV training
        kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Create and train model
            model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=SEED,
                n_jobs=-1,
                verbosity=0,
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=20,
                verbose=False
            )
            
            # Predict OOF
            oof_preds[target][val_idx] = model.predict(X_val)
            
            # Score
            val_score = r2_score(y_val, model.predict(X_val))
            cv_scores.append(val_score)
            print(f"  Fold {fold+1}: R² = {val_score:.4f}")
        
        # Train final model on all data
        model = xgb.XGBRegressor(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X, y)
        models[target] = model
        
        avg_cv = np.mean(cv_scores)
        print(f"  Avg CV R²: {avg_cv:.4f}")
        
        # Save model
        os.makedirs("models/xgboost_ensemble", exist_ok=True)
        joblib.dump(model, f"models/xgboost_ensemble/{target}_model.pkl")
        print(f"✅ Saved: models/xgboost_ensemble/{target}_model.pkl")
    
    # Compute overall weighted R²
    all_y = []
    all_preds = []
    all_weights = []
    
    for idx, img_id in enumerate(oof_features["image_id"]):
        for target in targets:
            all_y.append(img_to_targets.get(img_id, {}).get(target, 0))
            all_preds.append(oof_preds[target][idx])
            all_weights.append(weights_dict[target])
    
    all_y = np.array(all_y)
    all_preds = np.array(all_preds)
    all_weights = np.array(all_weights)
    
    weighted_r2 = compute_weighted_r2(all_y, all_preds, all_weights)
    print(f"\n{'='*40}")
    print(f"Overall Weighted R² (OOF): {weighted_r2:.4f}")
    print(f"{'='*40}")
    
    # Save OOF predictions
    oof_output = oof_features[["image_id"]].copy()
    for target in targets:
        oof_output[f"xgb_{target}"] = oof_preds[target]
    
    oof_output.to_csv("oof/xgboost_oof_preds.csv", index=False)
    print(f"✅ Saved OOF predictions: oof/xgboost_oof_preds.csv")
    
    return models, weighted_r2


def predict_test_xgboost(models):
    """Use trained XGBoost to predict test set."""
    print("\n" + "="*60)
    print("XGBOOST TEST PREDICTION")
    print("="*60)
    
    # Load test features
    test_features = pd.read_csv("oof/all_features_test.csv")
    X_test = test_features.drop("image_id", axis=1).values
    
    print(f"Test set shape: {test_features.shape}")
    
    predictions = {}
    targets = ["Dry_Total_g", "Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g"]
    
    for target in targets:
        if target in models:
            predictions[target] = models[target].predict(X_test)
            print(f"✅ Predicted {target}: shape {predictions[target].shape}")
    
    # Create submission format
    test_df = pd.read_csv("data/raw/test.csv")
    unique_images = test_df.drop_duplicates(subset=['image_path']).reset_index(drop=True)
    
    submission_rows = []
    for _, row in unique_images.iterrows():
        img_id = os.path.splitext(os.path.basename(row['image_path']))[0]
        
        # Find index in test_features
        idx = (test_features["image_id"] == img_id).argmax()
        
        for target in targets:
            sample_id = f"{img_id}__{target}"
            pred_val = predictions[target][idx] if target in predictions else 0.0
            pred_val = max(0, pred_val)  # Clamp negative values
            
            submission_rows.append({
                "sample_id": sample_id,
                "target": pred_val
            })
    
    submission = pd.DataFrame(submission_rows)
    submission.to_csv("submission_xgboost.csv", index=False)
    print(f"\n✅ Saved submission: submission_xgboost.csv")
    print(f"Shape: {submission.shape}")
    print(f"Sample:\n{submission.head(10)}")
    
    return submission


if __name__ == "__main__":
    models, oof_r2 = train_xgboost_ensemble()
    submit = predict_test_xgboost(models)
    print("\n" + "="*60)
    print("✅ XGBoost ensemble complete!")
    print(f"OOF R²: {oof_r2:.4f}")
    print("="*60)
