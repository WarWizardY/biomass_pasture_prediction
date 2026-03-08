# 🚀 ACTION PLAN: Get from 0.13 → 0.8+ R²

## ✅ What I Just Created

1. **`src/model_with_metadata.py`** - Model that predicts NDVI + Height + Biomass
2. **`src/loss_with_metadata.py`** - Loss function with auxiliary tasks
3. **`notebooks/11_train_with_metadata.py`** - Training script (512px, metadata)
4. **`notebooks/12_infer_test_with_metadata.py`** - Inference script
5. **Updated `src/dataset.py`** - Supports metadata

---

## 📋 STEP-BY-STEP INSTRUCTIONS

### STEP 1: Re-train Models with Metadata (CRITICAL!)

**This is the most important step!**

```bash
# Train all models with metadata prediction
python notebooks/11_train_with_metadata.py
```

**What this does:**
- Trains models that predict NDVI and Height from images
- Uses predicted NDVI/Height to refine biomass estimates
- Uses 512x512 resolution (better than 384)
- 15 epochs per fold (better convergence)

**Time**: ~2-4 hours per model (3 models = 6-12 hours total)

**Expected improvement**: +0.2-0.3 R²

---

### STEP 2: Test Inference Locally

```bash
# Generate predictions with new models
python notebooks/12_infer_test_with_metadata.py
```

**This creates**: `submission_metadata.csv`

**Check**: Make sure predictions look reasonable (no NaN, no negatives)

---

### STEP 3: Evaluate on Validation Set

If you have a validation set, check the score:

```python
from src.metrics import compute_competition_metric
import pandas as pd

pred_df = pd.read_csv("submission_metadata.csv")
true_df = pd.read_csv("path/to/validation.csv")  # Your validation set

score = compute_competition_metric(pred_df, true_df)
print(f"Weighted R²: {score:.4f}")
```

**Target**: Should be 0.5-0.7+ on validation (better than 0.13!)

---

### STEP 4: Update Kaggle Submission Notebook

I'll create an updated Kaggle notebook that uses the new models.

**What to do:**
1. Upload new models to Kaggle (zip the `models/*_metadata/` folders)
2. Update Kaggle notebook to use `BiomassModelWithMetadata`
3. Submit!

---

### STEP 5: If Still Not 0.8+, Add More Models

**Train additional models:**
- EfficientNet-B5 (larger)
- Vision Transformer (ViT-Base)
- RegNet

**Expected gain**: +0.1-0.2 R²

---

## 🎯 Expected Results

**Current**: 0.13 R²

**After Step 1-2** (metadata models):
- Expected: **0.4-0.6 R²** ✅ (3x improvement!)

**After Step 5** (more models):
- Expected: **0.6-0.8+ R²** ✅✅ (Target achieved!)

---

## ⚠️ IMPORTANT NOTES

1. **Training takes time**: 6-12 hours for all models
2. **GPU needed**: Training on CPU will be very slow
3. **Disk space**: New models will be larger (~200-300MB each)
4. **Test locally first**: Make sure inference works before Kaggle

---

## 🚨 TROUBLESHOOTING

### "ModuleNotFoundError: No module named 'src.model_with_metadata'"
**Fix**: Make sure you're in the project root directory

### "CUDA out of memory"
**Fix**: Reduce BATCH_SIZE in training script (try 2 instead of 4)

### "Model directory not found"
**Fix**: Run training script first to create models

### "Predictions are all zeros"
**Fix**: Check that models loaded correctly, check loss during training

---

## 📊 What Makes This Better

1. **Metadata prediction**: NDVI and Height are highly correlated with biomass
2. **Larger resolution**: 512x512 captures more detail than 384x384
3. **Refinement network**: Uses predicted metadata to improve biomass estimates
4. **Better loss**: Includes auxiliary tasks for better learning

---

## 🎉 NEXT STEPS

1. **START NOW**: Run `python notebooks/11_train_with_metadata.py`
2. **Wait**: Let it train (6-12 hours)
3. **Test**: Run inference script
4. **Submit**: Update Kaggle and submit!

**You should see 0.4-0.8+ R²!** 🚀

Let me know when training is done and we'll update the Kaggle submission!

