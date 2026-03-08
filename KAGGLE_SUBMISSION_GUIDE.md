# Kaggle Submission Guide - Step by Step

## Option 1: Test Locally First (RECOMMENDED)

### Why test locally?
- Catch errors before using Kaggle GPU time
- Verify file paths and model loading
- Check that submission format is correct
- Save Kaggle notebook runs (limited)

### Steps:

1. **Test inference locally**:
   ```bash
   python notebooks/09_infer_test_with_tta.py
   ```
   This will create `test_preds/ensemble_tta.csv`

2. **Test stacking** (if you have OOF predictions):
   ```bash
   python notebooks/10_ensemble_stacking.py
   ```
   This will create `submission_stacked.csv`

3. **Verify submission format**:
   - Check that `submission.csv` has exactly the right number of rows
   - Check sample_id format matches test.csv
   - Ensure no NaN or negative values

---

## Option 2: Direct to Kaggle (If you're confident)

If you're sure everything works, you can go straight to Kaggle.

---

## Kaggle Submission Steps

### Step 1: Prepare Files for Upload

#### A. Create Models Dataset
1. **Zip your models folder**:
   ```bash
   # On Windows (PowerShell)
   Compress-Archive -Path models -DestinationPath models.zip
   
   # Or use 7-Zip/WinRAR to create models.zip
   ```
   
2. **Upload to Kaggle**:
   - Go to https://www.kaggle.com/datasets
   - Click "New Dataset"
   - Upload `models.zip`
   - Name it: `biomass-models`
   - Make it **Public** (required for competitions)
   - Wait for processing

#### B. Create Source Code Dataset (Alternative to copying code)
1. **Zip your src folder**:
   ```bash
   Compress-Archive -Path src -DestinationPath src.zip
   ```

2. **Upload to Kaggle**:
   - Go to https://www.kaggle.com/datasets
   - Click "New Dataset"
   - Upload `src.zip`
   - Name it: `biomass-src`
   - Make it **Public**
   - Wait for processing

### Step 2: Create Kaggle Notebook

1. Go to the competition: https://www.kaggle.com/competitions/csiro-biomass
2. Click "Code" tab
3. Click "New Notebook"
4. Make sure it's set to **GPU** (not CPU)

### Step 3: Add Datasets to Notebook

In your Kaggle notebook, click **"+ Add data"** and add:
1. ✅ `csiro-biomass` (competition data - should be auto-added)
2. ✅ `biomass-models` (your models dataset)
3. ✅ `biomass-src` (your source code - if you uploaded it)

### Step 4: Add Code to Notebook

**You have TWO options:**

#### Option A: Upload the .ipynb file (EASIER - RECOMMENDED)
1. In Kaggle notebook, click **"File" → "Upload Notebook"**
2. Upload `kaggle_submission.ipynb`
3. All cells will be loaded automatically
4. Just run all cells!

#### Option B: Copy-Paste Code (Manual)
1. Open `kaggle_submission.ipynb` locally
2. Copy each cell's code
3. Paste into corresponding Kaggle notebook cells
4. Make sure cell types match (markdown vs code)

### Step 5: Modify Paths (If Needed)

The notebook expects:
- Models at: `/kaggle/input/biomass-models/models/{model_name}/fold{0-4}.pt`
- Source code at: `/kaggle/working/src/` (if you uploaded src.zip, unzip it first)

**If you uploaded src.zip as a dataset:**
Add this cell at the beginning:
```python
# Unzip src folder
import zipfile
import os

if not os.path.exists('/kaggle/working/src'):
    with zipfile.ZipFile('/kaggle/input/biomass-src/src.zip', 'r') as zip_ref:
        zip_ref.extractall('/kaggle/working')
```

**If you want to copy src files directly:**
You can also just copy-paste the model files directly into notebook cells (less clean but works).

### Step 6: Run the Notebook

1. Click **"Run All"** or run cells one by one
2. Wait for completion (should take 10-30 minutes depending on test set size)
3. Check that `submission.csv` is created
4. Verify the output

### Step 7: Submit

1. Click **"Save Version"** → **"Save"**
2. Click **"Submit"** button (should be enabled if all requirements met)
3. Wait for scoring
4. Check your score!

---

## Quick Checklist

Before submitting:
- [ ] Models uploaded as `biomass-models` dataset
- [ ] Source code accessible (either as dataset or copied)
- [ ] Notebook runs without errors
- [ ] `submission.csv` is created
- [ ] Submission has correct number of rows (5 per image)
- [ ] No NaN or negative values
- [ ] Sample IDs match format: `{image_id}__{target_name}`
- [ ] File named exactly `submission.csv`

---

## Troubleshooting

### "ModuleNotFoundError: No module named 'src'"
**Solution**: Make sure src folder is in `/kaggle/working/src/`
- If you uploaded as dataset, unzip it first
- Or copy-paste model files directly into notebook

### "FileNotFoundError: Model not found"
**Solution**: Check model paths match your dataset structure
- Models should be at: `/kaggle/input/biomass-models/models/{name}/fold{0-4}.pt`
- Verify dataset structure matches

### "Submission validation failed"
**Solution**: Check submission format
- Must have exactly 2 columns: `sample_id`, `target`
- Must match test.csv row count
- No duplicates

### Notebook runs too long (>9 hours)
**Solution**: Optimize inference
- Reduce batch size
- Process fewer folds
- Skip TTA (if implemented)

---

## Recommended Workflow

1. ✅ **Test locally first** (catch errors early)
2. ✅ **Upload models.zip** to Kaggle datasets
3. ✅ **Upload src.zip** to Kaggle datasets (or copy code)
4. ✅ **Upload kaggle_submission.ipynb** to Kaggle notebook
5. ✅ **Add datasets** to notebook
6. ✅ **Run and verify**
7. ✅ **Submit**

Good luck! 🚀

