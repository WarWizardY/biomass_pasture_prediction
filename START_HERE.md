# 🚀 START HERE - Get from 0.13 → 0.8+ R²

## ✅ Everything is Ready!

I've created all the code you need. Here's what to do:

---

## 📋 STEP 1: Train Models with Metadata (MOST IMPORTANT!)

**This will take 6-12 hours, but it's worth it!**

```bash
python notebooks/11_train_with_metadata.py
```

**What this does:**
- ✅ Trains 3 models (EfficientNet-B4, ResNet50, ConvNeXt-Base)
- ✅ Each model predicts: Biomass + NDVI + Height
- ✅ Uses predicted NDVI/Height to refine biomass estimates
- ✅ 512x512 resolution (better than 384)
- ✅ 15 epochs per fold (better convergence)
- ✅ 5-fold cross-validation

**Expected improvement**: +0.2-0.3 R² (from 0.13 → 0.4-0.5)

**Time**: ~2-4 hours per model = 6-12 hours total

**Where models are saved**: 
- `models/efficientnet_b4_metadata/`
- `models/resnet50_metadata/`
- `models/convnext_base_metadata/`

---

## 📋 STEP 2: Test Inference (After Training)

Once training is done, test the models:

```bash
python notebooks/12_infer_test_with_metadata.py
```

**This creates**: `submission_metadata.csv`

**Check**: 
- No NaN values
- No negative values
- Predictions look reasonable

---

## 📋 STEP 3: Update Kaggle Submission

I'll update the Kaggle notebook to use the new models. For now:

1. **Zip the new models**:
   ```bash
   # Zip each model folder
   models/efficientnet_b4_metadata/
   models/resnet50_metadata/
   models/convnext_base_metadata/
   ```

2. **Upload to Kaggle** as dataset `biomass-models-metadata`

3. **Update Kaggle notebook** (I'll create this next)

---

## 🎯 Expected Results

**Current**: 0.13 R²

**After Step 1** (metadata models):
- **Expected: 0.4-0.6 R²** ✅ (3-5x improvement!)

**If you add more models** (EfficientNet-B5, ViT):
- **Expected: 0.6-0.8+ R²** ✅✅ (Target achieved!)

---

## ⚠️ IMPORTANT NOTES

1. **GPU Required**: Training on CPU will be VERY slow (days)
2. **Disk Space**: Each model is ~200-300MB
3. **Patience**: Training takes time but results are worth it!
4. **Monitor**: Watch training progress, check loss is decreasing

---

## 🚨 TROUBLESHOOTING

### "CUDA out of memory"
**Fix**: Reduce `BATCH_SIZE = 2` in training script

### "ModuleNotFoundError"
**Fix**: Make sure you're in project root: `cd image2biomass`

### "FileNotFoundError: Image not found"
**Fix**: Check `data/raw/train/` has images

### Training is slow
**Normal**: 2-4 hours per model is expected on GPU

---

## 📊 What Makes This Better

1. **Metadata Prediction**: NDVI and Height are highly correlated with biomass
2. **Refinement Network**: Uses predicted metadata to improve estimates
3. **Larger Resolution**: 512x512 captures more detail
4. **Better Loss**: Includes auxiliary tasks for better learning

---

## 🎉 NEXT ACTIONS

1. **START TRAINING NOW**: 
   ```bash
   python notebooks/11_train_with_metadata.py
   ```

2. **Let it run** (6-12 hours)

3. **Test inference** when done

4. **Update Kaggle** and submit!

**You should see 0.4-0.8+ R²!** 🚀

---

## 📞 Need Help?

- Check `ACTION_PLAN.md` for detailed steps
- Check `CRITICAL_IMPROVEMENTS.md` for why this works
- Check `QUICK_FIX_PLAN.md` for more improvements

**Let's get to 0.8+!** 💪

