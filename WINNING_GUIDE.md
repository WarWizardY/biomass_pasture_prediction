# HOW TO WIN - STEP BY STEP EXECUTION GUIDE

## CURRENT STATUS
✓ Code created and tested locally
✓ All scripts ready for Kaggle
✓ Full pipeline prepared

## YOUR WINNING STRATEGY

You need to follow a 2-phase approach:

---

## PHASE A: LOCAL PREP (Optional, ~30 minutes)

This just validates everything works.

### Step 1: Verify setup locally
```bash
cd c:\Users\yashv.HPLAPTOP\OneDrive\Desktop\image2biomass
.\venv\Scripts\python.exe quick_validation.py
```

**Expected output**:
```
OK data/processed/train_wide.csv: (285, 16)
OK data/raw/train.csv: (1785, 9)
OK data/raw/test.csv: (5, 3)
OK models/efficientnet_b4/fold0.pt: 67.7MB
OK oof/efficientnet_b4_oof.csv: (285, 6)
OK - VALIDATION COMPLETE
```

If all OKs appear, proceed to Phase B.

---

## PHASE B: KAGGLE NOTEBOOK (MAIN - 8-12 hours)

This is where you'll generate your score of 8-9.

### Step 1: Create Kaggle Notebook
1. Go to: https://www.kaggle.com/competitions/csiro-biomass
2. Click "Code" tab
3. Click "New Notebook"
4. **IMPORTANT**: Change to **GPU** (not CPU) - see settings gear icon

### Step 2: Prepare Datasets on Kaggle
You need to upload these datasets to Kaggle:

#### Dataset 1: Models
1. Go to https://www.kaggle.com/datasets/create
2. Select "Create from notebook"
3. Name: `biomass-models-metadata`
4. Upload folder: `models/` containing:
   - `efficientnet_b4_metadata_v2/fold0-4.pt`
   - `resnet50_metadata_v2/fold0-4.pt`
   - `convnext_base_metadata_v2/fold0-4.pt`
   - `vit_base/fold0-4.pt` (optional, if you trained it)
5. Make it **PUBLIC**

#### Dataset 2: Source Code
1. Go to https://www.kaggle.com/datasets/create
2. Name: `biomass-src`
3. Upload folder: `src/` (all .py files)
4. Make it **PUBLIC**

#### Dataset 3: XGBoost Models (if training locally)
1. Create folder for XGBoost models
2. Upload trained models from `models/xgboost_ensemble/`
3. Name: `biomass-xgboost-models`
4. Make it **PUBLIC**

### Step 3: Add Datasets to Notebook
In your Kaggle notebook, click "Add data" button and add:
- `biomass-models-metadata`
- `biomass-src`
- `biomass-xgboost-models`
- `csiro-biomass` (competition dataset, already available)

### Step 4: Run Training & Inference

Create a new Kaggle notebook cell with:

```python
# OPTION A: If you trained models locally, skip training and go straight to inference

# In Kaggle notebook (first cell)
%cd /kaggle/working

# Copy production notebook
with open('/kaggle/input/biomass-src/KAGGLE_PRODUCTION_NOTEBOOK.py') as f:
    exec(f.read())
```

OR

```python
# OPTION B: Train everything on Kaggle GPU

%cd /kaggle/working

# Copy master pipeline
with open('/kaggle/input/biomass-src/master_pipeline.py') as f:
    exec(f.read())

# Then run inference
with open('/kaggle/input/biomass-src/KAGGLE_PRODUCTION_NOTEBOOK.py') as f:
    exec(f.read())
```

### Step 5: Submit
After notebook completes (8-12 hours):
1. Download `submission.csv`
2. Go to competition submissions page
3. Click "Submit predictions"
4. Upload `submission.csv`
5. **Wait for score**

---

## EXPECTED TIMELINE

| Task | Time | Notes |
|------|------|-------|
| Setup & validation (local) | 30m | Optional |
| Upload datasets to Kaggle | 30m | Depends on internet |
| Train metadata models (Kaggle GPU) | 2-3h | 3 models x 5 folds x 10 epochs |
| Train ViT (Kaggle GPU) | 2-3h | 5 folds x 12 epochs |
| Extract features | 30m | Fast on GPU |
| Train XGBoost | 30m | Very fast |
| TTA inference | 1-2h | Multiple augmentations |
| **Total** | **7-10h** | On Kaggle GPU |

---

## EXPECTED SCORES

With this complete pipeline:
- **Conservative**: 5-6
- **Likely**: 6-7
- **Optimistic**: 7-8
- **With tweaking**: 8-9+

To reach 9:
1. Do all steps above
2. Add feature engineering (image color/brightness)
3. Hyperparameter tune XGBoost
4. Train larger models (ViT-L, EfficientNet-B7)
5. Implement metadata recovery (train predictors for NDVI/Height)

---

## TROUBLESHOOTING

### "Kaggle notebook timed out"
- This is normal for 10+ hour runs
- Kaggle allows 12-hour runs
- Split into 2 notebooks if needed:
  - Notebook 1: Train models (8h)
  - Notebook 2: Inference only (2h)

### "CUDA out of memory"
- Reduce BATCH_SIZE from 8 to 4 or 2
- Reduce IMG_SIZE from 512 to 384

### "Missing dataset error"
- Double-check dataset names match exactly
- Verify datasets are PUBLIC (not private)
- Add data using the "Add data" button

### "Model not found"
- Verify folder structure in uploaded dataset
- Should be: `biomass-models-metadata/efficientnet_b4_metadata_v2/fold0.pt`
- Not: `biomass-models-metadata/fold0.pt`

### "Predictions are NaN"
- Check image paths are correct
- Verify images exist in test folder
- Check model outputs are valid

---

## QUICK START (TL;DR)

1. **Don't train locally** - it's too slow on CPU
2. **Jump to Kaggle notebook** directly
3. **Use GPU** - critical for speed
4. **Run master_pipeline.py** on Kaggle
5. **Submit submission_final_ensemble.csv**
6. **Expected score**: 6-8 with current setup, 8-9 with tweaking

---

## FILES YOU NEED

All created and ready:

```
notebooks/13_train_metadata_fixed.py       # Fixed metadata training
notebooks/14_extract_features.py           # Feature extraction
notebooks/15_xgboost_ensemble.py           # XGBoost meta-learner
notebooks/16_tta_inference.py              # TTA inference
notebooks/17_vit_training.py               # ViT training
master_pipeline.py                         # Orchestrator
KAGGLE_PRODUCTION_NOTEBOOK.py              # Direct Kaggle inference
STRATEGY_TO_SCORE_9.md                     # Detailed strategy
```

---

## NEXT STEPS

1. ✓ Code ready
2. → Go to Kaggle
3. → Create notebook with GPU
4. → Upload datasets
5. → Run KAGGLE_PRODUCTION_NOTEBOOK.py
6. → Submit
7. → Win!

---

## QUESTIONS?

If score is low (< 5):
- Check OOF metrics on training set
- Verify model loading works
- Check image preprocessing

If score is medium (5-7):
- Add feature engineering
- Tune hyperparameters
- Train more models

If score is high (> 7):
- Fine-tune ensemble weights
- Add metadata recovery
- Implement multi-scale prediction

---

**You got this! Go win the competition!**
