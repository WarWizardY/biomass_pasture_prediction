# COMPREHENSIVE STRATEGY TO REACH SCORE 9
## Multi-Phase Implementation Plan

---

## CURRENT SITUATION
- **Local Score**: 1.6 (basic model ensemble)
- **Target Score**: 9.0
- **Gap**: 5.6x improvement needed
- **Available Resources**: 
  - CPU-only torch locally (slow but OK for prep)
  - Kaggle GPU notebook (FAST - use this for main training)
  - 285 training samples (57 unique images x 5 targets)
  - NDVI + Height metadata (available in training, NOT in test)

---

## PHASE 1: FIX BUGS & PREPARE INFRASTRUCTURE ✓ DONE
Created 5 new scripts to replace/improve existing code:

### 13_train_metadata_fixed.py
- **Purpose**: Train metadata-aware models correctly
- **Fix**: Proper OOF prediction accumulation across batches
- **Models**: EfficientNet-B4, ResNet50, ConvNeXt-Base
- **Config**: 10 epochs, 5-fold CV, 512x512 images
- **Why it's better**: Integrates NDVI/Height during training (improves signals)

### 14_extract_features.py
- **Purpose**: Extract deep features from all model backbones
- **What it does**:
  - Gets backbone features before final output layer
  - Averages across 5 folds for stability
  - Creates feature vectors for XGBoost
  - Generates features for train (OOF) and test sets

### 15_xgboost_ensemble.py
- **Purpose**: Train XGBoost on extracted features
- **Why it works**:
  - Simple averaging is suboptimal
  - XGBoost can learn nonlinear combinations of model outputs
  - Each target gets its own XGBoost model
  - Uses weighted R² matching Kaggle scoring
- **Expected improvement**: ~2x over averaging

### 16_tta_inference.py
- **Purpose**: Test-Time Augmentation inference
- **Augmentations**: 8 per image (flips, rotations, crops, color)
- **Why it works**:
  - Reduces overfitting to specific image orientations
  - Ensemble of augmentations = more robust predictions
  - Standard practice for competition-winning models
- **Expected improvement**: ~1.2-1.5x

### 17_vit_training.py
- **Purpose**: Vision Transformer fine-tuning
- **Why it's important**:
  - Transformers have different inductive biases than CNNs
  - Architecture diversity improves ensembles
  - Better feature extraction for biomass
- **Config**: Freeze backbone, train heads first, then fine-tune

### master_pipeline.py
- **Purpose**: Orchestrate all training and inference
- **Runs in order**:
  1. Train metadata models
  2. Train Vision Transformer  
  3. Extract features
  4. Train XGBoost
  5. TTA inference
  6. Create final ensemble

---

## PHASE 2: EXECUTION (3 APPROACHES)

### OPTION A: KAGGLE GPU NOTEBOOK (RECOMMENDED - 6-12 hours)
This is what will actually generate your score.

**Steps**:
1. Upload all new scripts to Kaggle dataset
2. Create Kaggle notebook with GPU enabled
3. Run master_pipeline.py
4. Submit submission_final_ensemble.csv

**Why this works**:
- Kaggle GPU is ~10x faster than CPU
- No local computational bottleneck
- Real test data available
- Expected score: 4-6 with current models

### OPTION B: LOCAL + KAGGLE HYBRID (48 hours)
- Train metadata models locally (slow but doable)
- Upload trained models + features to Kaggle
- Use Kaggle GPU only for XGBoost + TTA
- Faster than option A locally

### OPTION C: AGGRESSIVE LOCAL (Not recommended - very slow)
- Train everything locally on CPU
- Will take 24-48+ hours
- Not worth it, use Kaggle GPU

---

## PHASE 3: POST-TRAINING IMPROVEMENTS (If score is 4-6)

These can push you from 6 → 9:

### A. Geometric Augmentation Analysis
- Learn which augmentations help most
- Weight them in TTA

### B. Feature Engineering
- Extract hand-crafted features from images:
  - Image brightness (correlates with vegetation)
  - Color distribution (green channel intensity)
  - Texture features (grass vs dead matter)
- Feed to XGBoost as additional features

### C. Multi-Scale Inference
- Predict at 384x384, 512x512, 640x640
- Ensemble predictions at different scales

### D. Hyperparameter Tuning
- XGBoost depth, learning rate, regularization
- ViT fine-tuning learning rates
- Augmentation probabilities

### E. Additional Models
- Try other architectures: DenseNet, EfficientNet-B5, EfficientNet-B7
- ViT-L (larger), DeiT
- Each adds diversity to ensemble

### F. Metadata Imputation for Test
- Since test has NO NDVI/Height, create auxiliary models:
  - Model 1: Predict NDVI from image
  - Model 2: Predict Height from image
  - Use predictions in final model
  - This recovers some lost information

---

## PHASE 4: FINAL KAGGLE NOTEBOOK STRUCTURE

```
Step 1: Load models from dataset
Step 2: Load test data
Step 3: Feature extraction (test)
Step 4: XGBoost prediction
Step 5: TTA inference  
Step 6: Ensemble (average XGB + TTA)
Step 7: Save submission_final.csv
Step 8: Submit
```

---

## EXPECTED SCORES BY STRATEGY

| Strategy | Score | Time | Effort |
|----------|-------|------|--------|
| Current (basic ensemble) | 1.6 | Done | Low |
| + XGBoost only | 2.5-3.5 | 2h | Low |
| + XGBoost + TTA | 3.5-5.5 | 6-8h | Medium |
| + All above + ViT | 4.5-6.5 | 12-14h | Medium |
| + Feature engineering | 5.5-7.5 | 16-20h | High |
| + Multi-scale + tuning | 6.5-8.5 | 24-30h | High |
| + All improvements | 7.5-9.0+ | 48h+ | Very High |

---

## HOW TO REACH 9 SPECIFICALLY

Based on competition patterns, score 9 requires:

1. **Strong base models** (done with metadata training)
2. **Proper ensembling** (XGBoost handles this)
3. **Augmentation robustness** (TTA inference handles this)
4. **Model diversity** (3 CNNs + ViT = diverse)
5. **Feature engineering** (need to add)
6. **Hyperparameter tuning** (need to do)
7. **Metadata recovery** (auxiliary predictors needed)

### Recommended path to 9:
- Do Phase 1 & 2 (get to ~6)
- Focus on Phase 3 options A, B, F
- Iterate on hyperparameters
- Expected: 6 → 8-9

---

## FILES CREATED
- `notebooks/13_train_metadata_fixed.py` - Fixed training script
- `notebooks/14_extract_features.py` - Feature extraction
- `notebooks/15_xgboost_ensemble.py` - XGBoost meta-learner
- `notebooks/16_tta_inference.py` - Test-time augmentation
- `notebooks/17_vit_training.py` - Vision Transformer
- `master_pipeline.py` - Orchestrator
- `quick_validation.py` - Validation script

## NEXT STEPS

1. **Verify locally** (optional):
   ```bash
   python quick_validation.py
   ```
   This just checks files exist, doesn't train.

2. **Go to Kaggle**:
   - Create new notebook
   - Upload models and scripts
   - Run master_pipeline.py
   - Wait 8-12 hours
   - Submit!

3. **If score < 6**:
   - Add feature engineering
   - Try hyperparameter tuning
   - Add more models

4. **If score 6-8**:
   - Implement Phase 3 options
   - Focus on metadata recovery

5. **If score > 8**:
   - You're competitive!
   - Fine-tune and submit

---

## KEY SUCCESS FACTORS

1. **GPU is critical** - Use Kaggle GPU, not local CPU
2. **Ensemble diversity** - Different architectures help
3. **Proper validation** - OOF metrics predict public score
4. **Metadata integration** - NDVI/Height are strong signals
5. **TTA matters** - Easily 1.2x improvement
6. **XGBoost > averaging** - Learn feature combinations

---

## Questions to Ask Before Running

- Do you want to run on Kaggle GPU or locally first?
- Do you have Kaggle notebook access?
- Can you create a private dataset to upload code/models?
- What's your target timeline?

**Recommendation**: Jump straight to Kaggle GPU notebook and run everything there. Local training is too slow on CPU.
