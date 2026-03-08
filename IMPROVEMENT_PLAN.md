# Improvement Plan for CSIRO Biomass Competition

## Current Status
- **Current Score**: 0.16 R²
- **Top Score**: 7.9 R²
- **Gap**: ~50x improvement needed

## Key Issues Identified

1. **Evaluation Metric Mismatch**: The competition uses a **globally weighted R²** where all rows are combined with per-row weights, not per-target R² averaged. This is critical!

2. **Simple Ensemble**: Currently using basic weighted averaging. Stacking with Ridge regression should perform better.

3. **No Test-Time Augmentation**: Missing TTA which can improve robustness.

4. **Loss Function**: Current loss doesn't perfectly match competition weights.

5. **Image Resolution**: Using 384x384, could benefit from larger resolution (512 or 640).

## Implemented Improvements

### ✅ 1. Proper Weighted R² Metric (`src/metrics.py`)
- Implemented `weighted_r2_global()` matching competition formula exactly
- Computes single R² over all (image, target) pairs with per-row weights
- Formula: R² = 1 - (SS_res / SS_tot) where both are weighted

### ✅ 2. Model Output Conversion (`src/metrics.py`)
- `convert_model_outputs_to_biomass()` utility
- Converts log_total + fractions to actual biomass values
- Works with both PyTorch tensors and NumPy arrays

### ✅ 3. Test-Time Augmentation (`notebooks/09_infer_test_with_tta.py`)
- Multiple augmentations: original, horizontal flip, center crop
- Averages predictions across augmentations for robustness
- Should improve generalization

### ✅ 4. Stacking Ensemble (`notebooks/10_ensemble_stacking.py`)
- Uses Ridge regression to learn optimal model weights
- Trains on OOF predictions, applies to test
- Per-target stacking (different weights for each target)
- Should outperform simple averaging

### ✅ 5. Kaggle Submission Notebook (`kaggle_submission.ipynb`)
- Ready-to-use notebook for Kaggle submission
- Loads models from `/kaggle/input/biomass-models/`
- Generates `submission.csv` in correct format
- Includes validation checks

## Recommended Next Steps

### 1. Re-train Models with Better Loss (Priority: HIGH)
Update loss function to exactly match competition weights:
- Dry_Total_g: 0.5
- GDM_g: 0.2
- Others: 0.1 each

### 2. Increase Image Resolution (Priority: MEDIUM)
- Current: 384x384
- Try: 512x512 or 640x640
- May require reducing batch size or using gradient accumulation

### 3. Use Metadata Features (Priority: MEDIUM)
- NDVI values available in training data
- Height measurements available
- Could add as auxiliary inputs to model

### 4. Better Data Augmentation (Priority: MEDIUM)
- Current: RandomResizedCrop, HorizontalFlip, ColorJitter
- Add: MixUp, CutMix, or other advanced augmentations

### 5. Larger Models (Priority: LOW)
- Current: EfficientNet-B4, ResNet50, ConvNeXt-Base
- Try: EfficientNet-B5/B6, ResNet101, ConvNeXt-Large
- Trade-off: Training time vs. performance

### 6. Pseudo-Labeling (Priority: LOW)
- Use confident test predictions to augment training
- Can help with limited data

## How to Use

### Local Testing
1. Run inference with TTA:
   ```bash
   python notebooks/09_infer_test_with_tta.py
   ```

2. Create stacking ensemble:
   ```bash
   python notebooks/10_ensemble_stacking.py
   ```

3. Evaluate using proper metric:
   ```python
   from src.metrics import compute_competition_metric
   score = compute_competition_metric(pred_df, true_df)
   ```

### Kaggle Submission
1. Upload models as Kaggle dataset: `/kaggle/input/biomass-models/`
2. Upload code (src/ folder) to Kaggle notebook
3. Run `kaggle_submission.ipynb`
4. Submit `submission.csv`

## Expected Improvements

With these changes, we expect:
- **TTA**: +0.1-0.3 R²
- **Stacking**: +0.2-0.5 R²
- **Better loss**: +0.1-0.2 R²
- **Larger resolution**: +0.2-0.4 R²

**Total expected improvement**: +0.6-1.4 R² → **Target: 0.8-1.6 R²**

Still far from 7.9, but significant progress. Further improvements will require:
- Better architectures
- More sophisticated training strategies
- Possibly external data or pre-trained models on similar tasks

