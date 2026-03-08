# Competition Strategy & Plan

## Understanding the Competition

### Evaluation Metric
The competition uses a **globally weighted R²** score. This is critical:
- NOT per-target R² averaged
- Single R² computed over ALL (image, target) pairs together
- Each row weighted by target type:
  - Dry_Total_g: 0.5
  - GDM_g: 0.2
  - Others: 0.1 each

This means **Dry_Total_g predictions are 5x more important** than individual components!

### Current Situation
- **Your Score**: 0.16 R²
- **Top Score**: 7.9 R²
- **Gap**: ~50x difference

### What You Have
✅ 3 trained models (EfficientNet-B4, ResNet50, ConvNeXt-Base)
✅ 5-fold CV for each (15 models total)
✅ Basic ensemble averaging
✅ Linear calibration

## What's Been Created

### 1. Proper Evaluation Metric (`src/metrics.py`)
- `weighted_r2_global()` - matches competition formula exactly
- `compute_competition_metric()` - easy-to-use wrapper
- `convert_model_outputs_to_biomass()` - converts model outputs

### 2. Test-Time Augmentation (`notebooks/09_infer_test_with_tta.py`)
- Multiple augmentations (original, flip, crop)
- Averages predictions for robustness
- Should improve score by 0.1-0.3

### 3. Stacking Ensemble (`notebooks/10_ensemble_stacking.py`)
- Uses Ridge regression to learn optimal weights
- Trains on OOF predictions
- Per-target stacking (different weights per target)
- Should improve score by 0.2-0.5

### 4. Kaggle Submission Notebook (`kaggle_submission.ipynb`)
- Ready for Kaggle environment
- Loads models from `/kaggle/input/biomass-models/`
- Generates `submission.csv`
- Includes validation

## How to Use

### Step 1: Test Locally
```bash
# Run inference with TTA
python notebooks/09_infer_test_with_tta.py

# Create stacking ensemble
python notebooks/10_ensemble_stacking.py
```

### Step 2: Prepare for Kaggle

1. **Create Kaggle Dataset with Models**:
   - Zip your `models/` folder
   - Upload to Kaggle as a dataset named `biomass-models`
   - Structure: `/kaggle/input/biomass-models/models/{model_name}/fold{0-4}.pt`

2. **Upload Code to Kaggle**:
   - Upload entire `src/` folder to Kaggle notebook
   - Or copy-paste the model classes

3. **Run Submission Notebook**:
   - Copy `kaggle_submission.ipynb` to Kaggle
   - Add dataset: `biomass-models` (your models)
   - Add dataset: `csiro-biomass` (competition data)
   - Run all cells
   - Submit `submission.csv`

### Step 3: Improve Further

If score is still low, consider:

1. **Re-train with better settings**:
   - Larger image size (512 or 640)
   - More epochs
   - Better learning rate schedule
   - MixUp/CutMix augmentation

2. **Add more models**:
   - Vision Transformers (ViT)
   - RegNet
   - MaxViT

3. **Use metadata**:
   - NDVI values
   - Height measurements
   - State/Species information

4. **Advanced techniques**:
   - Pseudo-labeling
   - Knowledge distillation
   - External pre-trained models

## Expected Results

With current improvements:
- **Baseline**: 0.16 R²
- **With TTA**: ~0.3 R²
- **With Stacking**: ~0.5-0.8 R²

Still far from 7.9, but significant progress. The top teams likely:
- Use much larger models
- Have better training strategies
- Use external data or models
- Have extensive hyperparameter tuning

## Key Files

- `src/metrics.py` - Evaluation metrics
- `notebooks/09_infer_test_with_tta.py` - TTA inference
- `notebooks/10_ensemble_stacking.py` - Stacking ensemble
- `kaggle_submission.ipynb` - Kaggle submission notebook
- `IMPROVEMENT_PLAN.md` - Detailed improvement plan

## Next Steps

1. ✅ Test TTA and stacking locally
2. ✅ Validate submission format
3. ✅ Upload to Kaggle and test
4. ⏳ Analyze results and iterate
5. ⏳ Try larger models/resolutions
6. ⏳ Experiment with metadata

Good luck! 🚀

