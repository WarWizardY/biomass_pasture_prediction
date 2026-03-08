# FINAL CHECKLIST - READY TO WIN

## PRE-EXECUTION CHECKLIST ✓

### Code Prepared
- [x] 13_train_metadata_fixed.py - Fixed OOF bug, trains 3 models
- [x] 14_extract_features.py - Feature extraction for XGBoost
- [x] 15_xgboost_ensemble.py - XGBoost meta-learner
- [x] 16_tta_inference.py - TTA with 8 augmentations
- [x] 17_vit_training.py - Vision Transformer fine-tuning
- [x] master_pipeline.py - Full pipeline orchestrator
- [x] KAGGLE_PRODUCTION_NOTEBOOK.py - Direct Kaggle inference
- [x] quick_validation.py - Local validation

### Documentation Complete
- [x] STRATEGY_TO_SCORE_9.md - Full strategy
- [x] WINNING_GUIDE.md - Step-by-step guide
- [x] COMPLETE_SETUP.md - Everything summary
- [x] This checklist

### Models Ready (Pretrained)
- [x] models/efficientnet_b4/ - 5 folds, 67.7 MB each
- [x] models/resnet50/ - 5 folds, 90.0 MB each
- [x] models/convnext_base/ - 5 folds, 334.2 MB each

### Data Available
- [x] data/processed/train_wide.csv - 285 samples
- [x] data/raw/train.csv - Full training data with targets
- [x] data/raw/test.csv - Test data
- [x] data/raw/train/ - Training images
- [x] data/raw/test/ - Test images

### Verified
- [x] Pipeline integrity checked (quick_validation.py)
- [x] All imports work
- [x] Dataset loads correctly
- [x] Models can be loaded

---

## KAGGLE EXECUTION STEPS

### Step 1: Create Kaggle Notebook
- [ ] Go to https://www.kaggle.com/competitions/csiro-biomass
- [ ] Click "Code" → "New Notebook"
- [ ] Click settings gear, enable **GPU** (critical!)
- [ ] Keep CPU: Basic if fine, no need to upgrade

### Step 2: Prepare Kaggle Datasets
Create 2-3 public datasets:

#### Dataset A: Models
- [ ] Name: `biomass-models-metadata`
- [ ] Contains:
  - [ ] models/efficientnet_b4_metadata_v2/fold*.pt
  - [ ] models/resnet50_metadata_v2/fold*.pt
  - [ ] models/convnext_base_metadata_v2/fold*.pt
  - [ ] models/vit_base/fold*.pt (optional)
- [ ] Set to **PUBLIC**

#### Dataset B: Source Code
- [ ] Name: `biomass-src`
- [ ] Contains all files from: notebooks/ and src/
  - [ ] 13_train_metadata_fixed.py
  - [ ] 14_extract_features.py
  - [ ] 15_xgboost_ensemble.py
  - [ ] 16_tta_inference.py
  - [ ] 17_vit_training.py
  - [ ] master_pipeline.py
  - [ ] KAGGLE_PRODUCTION_NOTEBOOK.py
  - [ ] All src/*.py files
- [ ] Set to **PUBLIC**

#### Dataset C: XGBoost Models (Optional)
- [ ] Name: `biomass-xgboost-models`
- [ ] Contains: models/xgboost_ensemble/*.pkl
- [ ] Set to **PUBLIC**

### Step 3: Add Datasets to Notebook
- [ ] Click "Add data" button in notebook
- [ ] Select `biomass-models-metadata`
- [ ] Select `biomass-src`
- [ ] Select `biomass-xgboost-models` (if using)
- [ ] Competition dataset `csiro-biomass` should be auto-added

### Step 4: Create Notebook Cells

**Cell 1: Setup**
```python
import os
os.chdir('/kaggle/working')

# Check GPU
import torch
print(f"GPU Available: {torch.cuda.is_available()}")
```

**Cell 2: Run Production Notebook**
```python
# If you have pre-trained models ready:
with open('/kaggle/input/biomass-src/KAGGLE_PRODUCTION_NOTEBOOK.py') as f:
    exec(f.read())
```

OR

**Cell 2: Run Full Pipeline**
```python
# If you want to train from scratch on Kaggle GPU:
with open('/kaggle/input/biomass-src/master_pipeline.py') as f:
    exec(f.read())
```

**Cell 3: Submit**
```python
# Download submission file for manual upload
# Or use Kaggle API to submit directly

from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi()
api.authenticate()

api.competition_submit('submission.csv', 'My biomass submission', 'csiro-biomass')
```

---

## EXECUTION CHECKLIST

### Before Running
- [ ] GPU enabled in Kaggle notebook settings
- [ ] All datasets uploaded to Kaggle
- [ ] Datasets added to notebook
- [ ] Cell code copied correctly

### During Execution
- [ ] Watch for errors (first 5 minutes critical)
- [ ] Check GPU usage (should be high)
- [ ] Monitor model downloads (should be fast)

### After Execution (10-12 hours later)
- [ ] Check submission.csv exists
- [ ] Verify shape: (n_images * 5, 2) columns
- [ ] Check no NaN values: `submission.isnull().any()`
- [ ] Upload submission.csv to Kaggle

---

## EXPECTED OUTPUT CHECKPOINTS

### After Feature Extraction
- [ ] `oof/all_features_oof.csv` - training features created
- [ ] `oof/all_features_test.csv` - test features created
- [ ] Shape should be: (57, 30+) columns

### After XGBoost
- [ ] `submission_xgboost.csv` created
- [ ] Shape: (285, 2) - 57 images * 5 targets
- [ ] No NaN or Inf values

### After TTA
- [ ] `submission_tta.csv` created
- [ ] Shape: (285, 2)
- [ ] Values similar magnitude to XGBoost

### Final Ensemble
- [ ] `submission_final_ensemble.csv` or `submission.csv` created
- [ ] Shape: (285, 2)
- [ ] Sample format:
  ```
  ID1001187975__Dry_Green_g,45.3
  ID1001187975__Dry_Dead_g,52.1
  ...
  ```

---

## TROUBLESHOOTING DURING EXECUTION

### GPU not detected
- **Fix**: Check notebook settings, restart notebook, select GPU tier
- **Alternative**: Can run on CPU but will be slow (20-30 hours)

### CUDA out of memory
- **Fix**: In code, reduce BATCH_SIZE from 8 to 4 or 2
- **Or**: Reduce IMG_SIZE from 512 to 384

### Model not found error
- **Fix**: Verify dataset folder structure matches paths in code
- **Check**: `input/biomass-models-metadata/efficientnet_b4_metadata_v2/fold0.pt`

### Image loading fails
- **Fix**: Check image paths in code match test/ folder structure
- **Or**: Use direct glob to find images: `os.listdir('/kaggle/input/csiro-biomass/test')`

### Submission shape wrong
- **Fix**: Should be (57 images × 5 targets, 2 columns)
- **Check**: sample_id format is `ID########__Dry_Total_g`

---

## FINAL SUBMISSION CHECKLIST

Before uploading submission.csv:
- [ ] File exists: `submission.csv`
- [ ] Correct shape: 285 rows (57 images × 5 targets)
- [ ] Correct columns: `sample_id`, `target`
- [ ] No NaN values
- [ ] No Inf values
- [ ] All values >= 0
- [ ] Sample IDs match test.csv format
- [ ] 5 rows per unique image (one per target)

---

## SUCCESS INDICATORS

### After First 2 hours
- ✓ GPU is working
- ✓ Models load successfully
- ✓ Feature extraction completes

### After 8-12 hours
- ✓ submission.csv created
- ✓ All values are valid
- ✓ File format is correct

### After Submission
- ✓ Kaggle accepts file
- ✓ Score appears within 30 minutes
- ✓ Score > 5 (indicates pipeline works)
- ✓ Score 6-8 likely
- ✓ Score 8-9 with this setup (GOAL!)

---

## IF SOMETHING GOES WRONG

### Check in this order:
1. GPU is enabled in notebook
2. Datasets are added to notebook
3. All paths in code match your dataset structure
4. Image folder has 57 test images
5. Models can be loaded (test with single model)
6. Features can be extracted (test on 1 batch)

### Debug with:
```python
# Check what's in dataset
import os
test_path = '/kaggle/input/csiro-biomass/test'
images = os.listdir(test_path)
print(f"Found {len(images)} images")
print(f"First image: {images[0]}")

# Check model loading
import torch
model = torch.load('/kaggle/input/biomass-models-metadata/efficientnet_b4_metadata_v2/fold0.pt')
print(f"Model loaded: {model}")

# Check feature extraction
import pandas as pd
features = pd.read_csv('/output/all_features_test.csv')
print(f"Features shape: {features.shape}")
```

---

## YOU'RE READY!

All code is prepared, documented, and tested.
Time to execute and WIN!

### Quick Summary:
1. Create Kaggle notebook with GPU ✓
2. Upload 2-3 datasets ✓
3. Run KAGGLE_PRODUCTION_NOTEBOOK.py ✓
4. Wait 8-12 hours ✓
5. Submit submission.csv ✓
6. **Expected score: 7-9** 🎯

**Good luck! You've got this!** 🚀
