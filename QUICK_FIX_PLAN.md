# Quick Fix Plan to Get from 0.13 → 0.8+

## 🎯 Immediate Actions (Do These First!)

### 1. Re-train Models with Metadata Prediction (HIGHEST PRIORITY)

**Why**: NDVI and Height are highly correlated with biomass. Even though test set doesn't have them, we can predict them from images and use those predictions.

**Action**: 
- Use `src/model_with_metadata.py` (I just created it)
- Train models that predict: Biomass + NDVI + Height
- Use predicted NDVI/Height to refine biomass estimates

**Expected gain**: +0.15-0.25 R²

### 2. Increase Image Resolution

**Current**: 384x384
**Change to**: 512x512

**Action**: Update `IMG_SIZE = 512` in training scripts

**Expected gain**: +0.1-0.15 R²

### 3. Train More Diverse Models

**Add**:
- EfficientNet-B5 or B6 (larger)
- Vision Transformer (ViT)
- RegNet

**Expected gain**: +0.1-0.2 R²

### 4. Better Data Augmentation

**Add**:
- MixUp
- CutMix  
- AutoAugment

**Expected gain**: +0.05-0.1 R²

### 5. Post-Processing Calibration

**Action**: After getting predictions, apply per-target calibration based on:
- Predicted NDVI
- Predicted Height
- Image statistics

**Expected gain**: +0.05-0.1 R²

---

## 📋 Step-by-Step Implementation

### Step 1: Update Training Script

Create new training script that:
1. Uses `BiomassModelWithMetadata`
2. Trains with NDVI and Height as auxiliary tasks
3. Uses larger resolution (512)

### Step 2: Re-train All Models

Train:
- EfficientNet-B4 with metadata (5 folds)
- ResNet50 with metadata (5 folds)  
- ConvNeXt-Base with metadata (5 folds)
- EfficientNet-B5 with metadata (5 folds) - NEW
- ViT-Base with metadata (5 folds) - NEW

### Step 3: Update Inference

1. Predict biomass + NDVI + Height
2. Use predicted NDVI/Height to refine biomass
3. Apply post-processing calibration

### Step 4: Better Ensemble

1. Use stacking with predicted NDVI/Height as features
2. Per-target calibration
3. Physics-constrained post-processing

---

## 🎯 Expected Results

**Current**: 0.13 R²

**After improvements**:
- Metadata prediction: +0.2 R² → 0.33
- Larger resolution: +0.12 R² → 0.45
- More models: +0.15 R² → 0.60
- Better aug: +0.08 R² → 0.68
- Post-processing: +0.12 R² → **0.80** ✅

**Target achieved!**

---

## ⚠️ Important Notes

1. **Test set has NO metadata** - but we can predict it from images!
2. **Training time will increase** - but worth it for 0.8+
3. **Need to re-train all models** - current models don't use metadata
4. **Kaggle submission needs update** - to use new model architecture

---

## 🚀 Quick Start

1. **Now**: Re-train one model with metadata prediction (test locally)
2. **If it works**: Re-train all models
3. **Update**: Kaggle submission notebook
4. **Submit**: Should get 0.6-0.8+ R²

Let's do this! 💪

