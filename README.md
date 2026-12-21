<div align="center">

# 💧 Water Bottle Level Detection

**Estimating the amount of water in a bottle from a single photo using AI**

![Status](https://img.shields.io/badge/status-in%20progress-yellow)
![Type](https://img.shields.io/badge/type-university%20project-blue)
![Python](https://img.shields.io/badge/python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-orange)

</div>

---

## 📖 About

This project was created as part of the **AI Project** course at OTH Amberg-Weiden. The goal is to build a model that looks at a photo of one of four bottles and predicts **how many grams (≈ ml) of water** are inside.

The professor provides a **validation set** (40 photos with the true water weight). The final grade uses a **new, hidden test set** from the professor. He allowed preprocessing and fine-tuning on the validation photos.

**Best single model:** `resnet34_v24` (ResNet-34, our photos + a second dataset, crops and input **768 × 576**, **12-band pooling**, zoom/shift, perspective and strong light augmentation, 100 epochs) with **34.9 g MAE** on the professor's 40 photos (84 % better than always guessing the average), **92.5 %** within ±100 g, median 18.5 g, **below 100 g only 9.7 g**. Honest estimate (average of the last 10 epochs): **46.0 g**. Without the two hardest photos: **23.1 g**.

**Best overall:** the **average of four models** (v21 ResNet-50 at 512, v22, v23, v24 ResNet-34 at 768): **33.6 g MAE, median 13.5 g**, 75 % within ±25 g, 87.5 % within ±50 g.

---

## 🚀 Progress

| Step | Stage | Status |
| :---: | :--- | :---: |
| – | 📸 Dataset collection | ✅ Empty to full for all bottles (frozen) |
| – | 🏷️ Data labeling (`labels_all.csv`, all datasets) | ✅ Done |
| 1 | 🖼️ Image preparation (rotation + resizing) | ✅ Done |
| 2 | 🔢 Data pipeline (tensors, augmentation, DataLoader) | ✅ Done |
| 3 | 🔍 Model inspection (ResNet-18 layers, filters, feature maps) | ✅ Done |
| 4 | 🧠 Model training | ✅ Done (v1–v12) |
| 5 | 📊 Evaluation on the professor's validation set | ✅ Done (v1–v12) |
| 6 | 🔥 Grad-CAM: where does the model look? | ✅ Done (v4, v5) |
| 7 | ✂️ Crop the bottle with YOLO11x | ✅ Done (17 of 2870 photos without a detected bottle) |
| 8 | 🧱 Configurable regression head (`model.py`) | ✅ Done (v7, v8) |
| 9 | 🤝 Second dataset from another student | ✅ Prepared, v6 and v11 trained |
| 10 | 🎯 Fine-tuning on the professor's photos (5-fold cross-validation) | ⏸️ Dropped: his photos are now the validation set |
| 11 | 🧪 Preprocessing (grayscale, CLAHE, horizontal edges) | 🟡 Preview done, training run not done |
| – | 🔁 New data setup: train on all photos, validate on the professor's photos every epoch | ✅ Done (v10–v12) |
| – | ➕ Combine both datasets + head | ✅ Done (v12) |
| – | 🔍 Higher input resolution (512 × 384) | ✅ Done (v13) |
| – | 📉 Cosine learning-rate schedule (50 epochs) | ✅ Tested (v14): stable, but worse |
| – | 📏 Band pooling (8 horizontal bands) | ✅ Done (v15) |
| – | 🔄 Zoom/shift augmentation | ✅ Done (v16, best result) |
| – | ⚡ Parallel data loading (4 workers) | ✅ Done: about 3× faster training |
| – | 🏷️ Bottle-type output | ✅ Tested (v17): worse |
| – | 🤝 Teammate's head + OneCycle + SmoothL1 + flip TTA | ✅ Tested (v18): most stable, not better |
| – | 🧠 Deeper backbone: ResNet-34 (v19, v20), ResNet-50 (v21) | ✅ Done: ResNet-34 better, ResNet-50 same |
| – | 🔍 Crops and input 768 × 576, mixed precision | ✅ Done (v22, best single model) |
| – | 🔄 Perspective + stronger light augmentation | ✅ Done (v23) |
| – | 📏 12 bands at 768 × 576, 100 epochs | ✅ Done (v24, best single model) |
| – | 🤝 Ensemble of 4 models | ✅ Calculated: 33.6 g, median 13.5 g |
| – | 📸 Photos of the hard cases, fine-tuning on the professor's photos, EMA, test script | ⚪ Final steps |

---

## 🍶 Dataset

Photos of **4 bottles**, each filled with a known amount of water (weighed on a kitchen scale, 1 ml ≈ 1 g).

| ID | Bottle | Size | Material |
| :---: | :--- | :---: | :---: |
| A | Labertaler Stephanie Medium | 1.0 L | PET |
| B | Kondrauer Prickelnd | 0.7 L | Glass |
| C | Staatl. Fachingen Medium | 0.75 L | Glass |
| D | Labertaler Stephanie Mild | 0.5 L | Glass |

### Our dataset

- 📷 **2870 photos**, from empty to full for every bottle (full = up to the company's fill line)
- 💡 Different backgrounds, lighting, angles and distances (mostly one university lab)
- 🔀 Train / test split **by fill level** (all photos of one level stay together): 2304 train, 566 test (2294 / 559 after removing photos without a detected bottle). Used up to v8; **since v10 all 2853 photos are used for training** (see [Data setup](#-data-setup-since-v10))
- 🧊 **Frozen** since v4, so all later experiments use the same data

| Bottle | Test levels |
| :---: | :--- |
| A | 138, 300, 550, 799 g |
| B | 153, 313, 565 g |
| C | 150, 313, 588 g |
| D | 100, 281, 500 g |

Level folders must be named like `0123gm`; `make_labels.py` skips any other folder name.

### Second dataset (provided by another student)

- 📷 **2796 photos**, 12–22 levels per bottle, including **near-empty levels** (25, 50, 75 g for A; 50 g for B, C, D)
- 🔍 **Duplicate check** with image fingerprints: **0** copies of the professor's validation photos
- ✂️ YOLO crops: median confidence 0.94, only 2 photos without a detected bottle
- Used in v6, v11 (alone) and v12 (together with ours)
- Its folder names differ from ours (`kondrauer_700ml/25ml` instead of `Bottle_B/0025gm`); the `DATASETS` table in `src/config.py` describes each format, and `make_labels.py` converts both to the same columns (bottle folders → A/B/C/D, `25ml` → 25 g, since 1 ml of water = 1 g)

**Folder structure** (both stored outside the repository, paths in `src/config.py`):

```
Bottle_dataset/                       D:\photos\  (second dataset)
├── Bottle_A/0000gm/, 0021gm/, ...     ├── labertaler_pet_1000ml/0ml/, 25ml/, ...
├── Bottle_B/ ...                      ├── kondrauer_700ml/ ...
├── Bottle_C/ ...                      ├── fachingen_750ml/ ...
├── Bottle_D/ ...                      └── labertaler_glass_500ml/ ...

D:\AI_Project\labels_all.csv   ← labels of all datasets (make_labels.py)
```

### Adding a dataset

All datasets are listed in `DATASETS` in `src/config.py` (photo folder, crop folder, bottle folder names, unit `gm` or `ml`). A new dataset is one more entry; then `make_labels.py` and `step7_make_crops.py` include it automatically (step 7 only crops photos that have no crop yet), and `DATA_SOURCES` in `step4_train.py` selects which datasets to train on.

`labels_all.csv` columns: `filename` (relative to the dataset's photo folder), `bottle_id`, `water_g`, `source` (dataset name).

---

## 🧠 Approach

```
photo → upright (EXIF) → YOLO11x bottle crop (saved 768×576 since v22) → resize to the model's input size → augmentation (train only)
      → normalise → ResNet-18 (ImageNet) → head 512→256→64→1 → grams
```

- **Bottle crop:** pretrained YOLO11x (COCO class "bottle"), larger margin on top, padding instead of cutting the bottle
- **Transfer learning:** a ResNet pretrained on ImageNet (via `timm`), all layers fine-tuned: ResNet-18 (v1–v18), **ResNet-34 (v19, v20, v22)**, ResNet-50 (v21). Set with `MODEL_NAME`; `INIT_FROM` continues training from a saved model (v20 = v19 + 30 epochs)
- **Pooling:** v1–v14 average the whole final feature map (global pooling, 512 numbers). **Since v15: band pooling**: the 512 × 16 × 12 feature map is averaged per **horizontal band** (8 bands from top to bottom), giving 512 × 8 = 4096 numbers. The head then knows **at which height** features appear, i.e. where the water surface is. Set with `BANDS` in `step4_train.py` (0 = global); implemented in `model.py` (`BandModel`, works with any `timm` backbone)
- **Head (v7 onwards):** `Linear 512→256 → ReLU → Dropout 0.3 → Linear 256→64 → ReLU → Dropout 0.3 → Linear 64→1` (147,841 learnable numbers; with band pooling the first layer takes 4096 inputs, 1,065,345 numbers); v1–v6 used a single `Linear 512→1`. ResNet's original 1000-class layer is removed
- **Input size:** v1–v12 384 × 288, v13–v21 512 × 384 (crops saved at 512 × 384), **v22: 768 × 576** (crops re-made at 768 × 576 in new folders `…_crops768`; `CROP_SIZE` in `crop.py`). Set in `src/data.py` (`IMG_HEIGHT, IMG_WIDTH`); to re-evaluate an older model, set the size and crop folders back. New models store their input size in `models/<run>.json`
- **Mixed precision** (`USE_AMP`, since v22): most calculations in 16-bit numbers, about half the GPU memory and faster; needed for 768 × 576 on an 8 GB GPU
- **Augmentation:** horizontal flip, rotation ±8°, colour jitter (never vertical flip). **Since v16 also zoom/shift** (`RandomAffine`: scale 0.75–1.05, shift up to 5 % sideways and 8 % up/down; empty areas black like padded crops), so the bottle appears at different sizes and heights
- **Target:** the model predicts **grams directly** (one output = grams ÷ 1000): a **regression** model, no classes and no softmax
- **Training:** L1 loss (= MAE), AdamW, constant learning rate 1e-4 (`LR_SCHEDULE = "cosine"` optional), batch size 16, 4 data-loading workers (`NUM_WORKERS`, about 45 s per epoch instead of 135 s). v1–v8: 30 epochs (v8: 150), the epoch with the lowest **test** MAE is kept. **Since v10:** 50 epochs, the epoch with the lowest **validation** MAE (professor's photos) is kept

### 🔁 Data setup (since v10)

As required by the professor:

| Role | Before (v1–v8) | Since v10 |
| :--- | :--- | :--- |
| **Training** | About 80 % of the photos | **All** photos of the chosen dataset(s) |
| **Validation** (chooses the best epoch) | Our own test levels | **The professor's 40 photos**, checked after every epoch |
| **Final test** | – | **The professor's hidden test set** (never used for any decision) |

Because the best epoch is chosen on the 40 validation photos, its MAE is slightly optimistic. The script therefore also reports the **average validation MAE of the last 10 epochs** as an honest estimate.
- **Metrics:** MAE in grams, share of photos within ±25 / 50 / 100 g, R², slope of predicted vs true

---

## 🪜 Scripts

| Script | What it does |
| :--- | :--- |
| `src/config.py` | All paths in one place, including the `DATASETS` table |
| `src/make_labels.py` | Reads the folders of **all** datasets and creates one `labels_all.csv` (`filename, bottle_id, water_g, source`) |
| `src/step1_prepare_images.py` | EXIF rotation + small copies (max 512 px) in a cache folder |
| `src/step2_check_data.py` | Shows how one photo becomes a tensor, augmentation preview, one batch |
| `src/step3_look_at_model.py` | ResNet-18 parts, tensor shape per layer, first-layer filters, feature maps |
| `src/data.py` | Shared data code: photo loading, transforms, `BottleDataset` |
| `src/crop.py` | YOLO11x bottle detection and cropping (shared by steps 7 and 9) |
| `src/step7_make_crops.py` | Crops the photos of **all** datasets and the professor's photos (skips photos already cropped), checks for copies of the professor's photos, one log `results/step7_crop_log.csv`, previews |
| `src/model.py` | Builds the network (backbone + head) in one place; saves/loads `models/<run>.json` |
| `src/step4_train.py` | Trains a run on all usable photos of the datasets in `DATA_SOURCES` (e.g. `["ours", "other"]`), validates on the professor's photos after every epoch, saves the best epoch, results by range, learning curve, logs to `results/experiments.csv`; also writes `step5_validation_<run>.csv` for `compare_runs.py` |
| `src/step5_evaluate.py` | Tests a run on the professor's 40 photos: MAE by range, near-empty vs rest, tolerance accuracy, baselines |
| `src/step6_gradcam.py` | Grad-CAM heatmaps for best/worst validation photos and some test photos |
| `src/compare_runs.py` | Compares all evaluated runs on the professor's photos (MAE, accuracy, R², slope), with plots |
| `src/preprocess.py` | Grayscale, CLAHE, horizontal edges (Sobel-y), adaptive threshold, Canny, 3-view input |
| `src/step11_preview_preprocessing.py` | Shows the preprocessing methods side by side on the professor's crops |
| `src/memory_test.py` | Measures GPU memory and time per training step at different image sizes |
| `src/tta_check.py` | Evaluates a trained model on the professor's photos normally, mirrored, and with flip test-time augmentation |

---

## 🧪 Experiments

Each experiment changes **one thing**, so we know what caused the difference.

| Run | What changed | Train / test photos | Epochs | Best epoch |
| :---: | :--- | :---: | :---: | :---: |
| v1 | First model, data 0–258 g + full | 1069 / 111 | 15 | 10 |
| v2 | **More data** (14 levels per bottle) | 1901 / 397 | 15 | 13 |
| v3 | **Train longer** (same data as v2) | 1901 / 397 | 30 | 28 |
| v4 | **Full dataset** (all bottles up to full) | 2304 / 566 | 30 | 29 |
| v5 | **Bottle crops** (YOLO) instead of whole photos | 2294 / 559 | 30 | 30 |
| v6 | **Second dataset only** (crops) *(branch)* | 2321 / 473 | 30 | 30 |
| v7 | **Head 512→256→64→1** with dropout (crops, our data) | 2294 / 559 | 30 | 26 |
| v8 | **Same as v7, trained 150 epochs** | 2294 / 559 | 150 | 135 |
| v10 | **New data setup:** all our photos for training, professor's photos for validation | 2853 / – | 50 (stopped at 47) | 38 |
| v11 | Same as v10, but **second dataset only** *(branch)* | 2794 / – | 50 | 35 |
| v12 | Same as v10, but **both datasets** | 5647 / – | 50 | 40 |
| v13 | Same as v12, but **input 512 × 384** (instead of 384 × 288) | 5647 / – | 50 | 45 |
| v14 | Same as v13, but **cosine learning-rate schedule** | 5647 / – | 50 | 44 |
| v15 | Same as v13, but **8-band pooling** | 5647 / – | 50 | 47 |
| v16 | Same as v15, plus **zoom/shift augmentation** | 5647 / – | 50 | 38 |
| v17 | Same as v16, plus **bottle-type output** (A–D, weight 0.1) | 5647 / – | 50 | 30 |
| v18 | v16 with the **teammate's head**, OneCycle (3e-4 / 1e-3), SmoothL1, flip TTA | 5647 / – | 25 | 24 |
| v19 | v16 with **ResNet-34** | 5647 / – | 50 | 50 |
| v20 | **v19 continued** for 30 more epochs | 5647 / – | 50 + 30 | 30 (80) |
| v21 | v16 with **ResNet-50** | 5647 / – | 80 | 67 |
| v22 | ResNet-34, **crops and input 768 × 576**, mixed precision | 5647 / – | 80 | 56 |
| v23 | v22 + **perspective** and **stronger light** augmentation | 5647 / – | 80 | 74 |
| **v24** | v23 with **12 bands** | 5647 / – | 100 | 97 |

> An earlier v4 run (before the last data round) was retrained under the same name; in the CSV logs the two v4 rows can be told apart by date and photo counts.

---

## 📊 Results on Our Test Split

| Run | Baseline (always guess the train mean) | ResNet-18 | Improvement over baseline |
| :---: | :---: | :---: | :---: |
| v1 | 98.3 g | 56.9 g | +42 % |
| v2 | 48.6 g | 68.9 g | −42 % |
| v3 | 48.6 g | 59.6 g | −23 % |
| v4 | 151.8 g | 75.7 g | +50 % |
| v5 | 151.2 g | 73.6 g | +51 % |
| v6 | 206.4 g | 64.5 g | +69 % *(own test split of the second dataset)* |
| v7 | 151.2 g | 68.5 g | +55 % |
| **v8** | 151.2 g | **52.8 g** | **+65 %** |

> Since v10 there is no own test split (all photos are used for training), so v10–v12 appear only in the validation results.

> ⚠️ Test splits differ between data versions, so test numbers are only comparable on the same data (v2 vs v3; v5 vs v7 vs v8). The professor's validation set below is the fair comparison across all runs.

**v8 per test level:** most levels within 34–42 g (B 313 g, B 565 g, C 588 g, D 100 g, D 281 g, A 799 g); still weak for A at 138 g (→ 282 g on average) and D full (500 g → 443 g).

Plots: `results/step4_learning_curve_<run>.png`, `results/step4_test_scatter_<run>.png`, `results/step4_test_examples_<run>.png`

---

## 🎯 Validation Results (professor's 40 photos)

This set never changes, so all runs can be compared directly. Baseline = always guessing the training mean.

| Run | 0–250 g (15) | 251–520 g (12) | > 520 g (13) | **All (40)** | Baseline | Improvement |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 | **93.5 g** | 271.1 g | 462.3 g | 266.7 g | 233.7 g | −14 % |
| v2 | 173.1 g | 80.4 g | 190.5 g | 151.0 g | 219.7 g | 31 % |
| v3 | 141.1 g | 135.4 g | 186.8 g | 154.2 g | 219.7 g | 30 % |
| v4 | 195.1 g | 106.0 g | 85.7 g | 132.8 g | 212.5 g | 37.5 % |
| v5 | 228.0 g | 87.6 g | 81.8 g | 138.4 g | 212.5 g | 35 % |
| v6 | 143.3 g | 112.7 g | 132.8 g | 130.7 g | 212.5 g | 38.5 % |
| v7 | 194.7 g | 84.9 g | 112.5 g | 135.1 g | 212.5 g | 36 % |
| v8 | 184.7 g | 74.3 g | 69.6 g | 114.2 g | 212.5 g | 46 % |
| v10 | 147.8 g | 92.4 g | 77.4 g | 108.3 g | 212.5 g | 49 % |
| v11 | **85.7 g** | 116.8 g | 65.1 g | 88.3 g | 212.5 g | 58 % |
| v12 | 123.1 g | **44.3 g** | 53.6 g | 76.9 g | 212.5 g | 64 % |
| v13 | 96.6 g | **53.1 g** | 42.5 g | 66.0 g | 212.5 g | 69 % |
| v14 | 87.7 g | 89.2 g | 53.3 g | 77.0 g | 212.5 g | 64 % |
| v15 | 60.3 g | 111.2 g | 40.6 g | 69.2 g | 212.5 g | 67 % |
| v16 | 57.4 g | 65.7 g | 33.4 g | 52.1 g | 212.5 g | 75 % |
| v17 | 69.1 g | 69.2 g | 68.5 g | 68.9 g | 212.5 g | 68 % |
| v18 | 82.4 g | 50.2 g | 32.9 g | 56.6 g | 212.5 g | 73 % |
| v19 | 77.7 g | 58.2 g | 37.8 g | 58.9 g | 212.5 g | 72 % |
| v20 | 52.8 g | 44.8 g | 36.0 g | 45.0 g | 212.5 g | 79 % |
| v21 | 67.1 g | **36.7 g** | 31.1 g | 46.2 g | 212.5 g | 78 % |
| v22 | 40.0 g | 43.6 g | 41.8 g | 41.7 g | 212.5 g | 80 % |
| v23 | **31.3 g** | 53.1 g | 32.5 g | 38.2 g | 212.5 g | 82 % |
| **v24** | 33.8 g | 39.9 g | 31.4 g | **34.9 g** | 212.5 g | **84 %** |
| *Average v20 + v21 + v22* | *49.0 g* | *36.2 g* | *26.7 g* | *37.9 g* | *212.5 g* | *82 %* |
| *Average v21 + v22 + v23 + v24* | *39.2 g* | ***37.5 g*** | ***23.4 g*** | ***33.6 g*** | *212.5 g* | ***84 %*** |

Honest estimate (average validation MAE of the last 10 epochs): v10 ≈ 118.6 g, v11 95.7 g, v12 84.2 g, v13 69.8 g, v14 78.3 g, v15 76.3 g, v16 63.1 g, v17 76.6 g, v18 60.3 g, v19 65.3 g, v20 59.5 g, v21 58.4 g, v22 53.1 g, v23 50.7 g, **v24 46.0 g**.

### Accuracy and "is it still guessing?" (from `compare_runs.py`)

| Run | Within ±25 g | Within ±50 g | Within ±100 g | MAE < 100 g (7 photos) | R² | Slope | Prediction for an empty bottle |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 | 10 % | 12.5 % | 22.5 % | 80 g | −0.70 | 0.09 | 126 g |
| v2 | 17.5 % | 27.5 % | 35 % | 217 g | 0.43 | 0.35 | 220 g |
| v3 | 7.5 % | 17.5 % | 30 % | 192 g | 0.48 | 0.45 | 146 g |
| v4 | 10 % | 35 % | 50 % | 275 g | 0.46 | 0.58 | 180 g |
| v5 | 15 % | 27.5 % | 47.5 % | 304 g | 0.40 | 0.48 | 245 g |
| v6 | 10 % | 25 % | 52.5 % | **202 g** | 0.53 | 0.61 | **128 g** |
| v7 | 7.5 % | 20 % | 47.5 % | 268 g | 0.53 | 0.52 | 198 g |
| v8 | 22.5 % | 35 % | 62.5 % | 241 g | 0.54 | 0.66 | 173 g |
| v10 | 10 % | 35 % | 55 % | 193 g | 0.68 | 0.71 | 130 g |
| v11 | 20 % | 37.5 % | 57.5 % | 124 g | **0.78** | 0.78 | **72 g** |
| v12 | 30 % | 62.5 % | **82.5 %** | **110 g** | 0.73 | **0.83** | 108 g |
| v13 | 32.5 % | 65 % | 82.5 % | 123 g | 0.83 | 0.78 | 94 g |
| v14 | 35 % | 50 % | 67.5 % | 102 g | 0.81 | 0.83 | 64 g |
| v15 | 37.5 % | 67.5 % | 82.5 % | **79 g** | 0.78 | 0.86 | **33 g** |
| v16 | 40 % | 70 % | 90 % | 89 g | 0.88 | 0.89 | 37 g |
| v17 | 22.5 % | 52.5 % | 85 % | 95 g | 0.84 | 0.77 | 65 g |
| v18 | 47.5 % | 75 % | 85 % | 120 g | 0.83 | 0.82 | 70 g |
| v19 | 35 % | 67.5 % | 85 % | 62 g | 0.84 | 0.84 | 71 g |
| v20 | **60 %** | 80 % | 90 % | 39 g | 0.90 | 0.88 | 36 g |
| v21 | 57.5 % | **82.5 %** | 87.5 % | 52 g | 0.88 | 0.87 | 59 g |
| v22 | 55 % | 80 % | 92.5 % | 26 g | 0.92 | 0.90 | 35 g |
| v23 | 52.5 % | 82.5 % | 90 % | 32 g | **0.93** | **0.93** | **18 g** |
| **v24** | 62.5 % | 85 % | **92.5 %** | **10 g** | **0.93** | **0.93** | 28 g |
| *Average v20 + v21 + v22* | *65 %* | *87.5 %* | *87.5 %* | *37 g* | *0.91* | *0.88* | *43 g* |
| *Average v21 + v22 + v23 + v24* | ***75 %*** | ***87.5 %*** | *90 %* | *27 g* | ***0.93*** | *0.90* | *35 g* |

*v10–v24 R², slope and empty-bottle prediction calculated from the printed predictions; `compare_runs.py` gives the exact values.*

*R²: 1 = perfect, 0 = as good as always guessing the average. Slope: 1 = predictions follow the truth, below 1 = squeezed towards the middle.*

### What we learned

- ✅ **More data helps exactly where it is added:** 251–520 g dropped from 271 g (v1) to 80 g (v2); > 520 g from 462 g (v1) to 86 g (v4)
- ➖ **Cropping the bottle (v5) did not improve accuracy** (138 vs 133 g, not significant), but made Grad-CAM heatmaps sharper
- ➖ **The second dataset alone (v6) is about as good overall** (131 g), but **much better for near-empty bottles** (202 vs 304 g) and squeezes less (slope 0.61); our data is better above 520 g
- ✅ **The deeper head needs long training:** after 30 epochs (v7) it was no better than v5, but after 150 epochs (v8) it reached **114.2 g**, the best result. Bootstrap check v8 vs v7: 96 % probability that v8 is better (mean gain 21 g)
- ❌ **Near-empty bottles remain the main error:** in v8, six photos between 3 and 141 g are predicted at 370–530 g and cause about half of the total error; the other 34 photos have an MAE of about 69 g
- ✅ **Training on all photos and choosing the epoch on the professor's photos (v10) helped:** 108.3 g after 38 epochs, better than v8 after 150, with clearly better R² (0.68) and slope (0.71)
- ✅ **The second dataset is better than ours for the professor's photos (v11):** 88.3 g vs 108.3 g with identical settings (bootstrap: 95 % probability that v11 is better, mean gain 20 g). It fixed most near-empty photos (e.g. 3 g: 302 → 136 g, 141 g: 426 → 177 g), but was worse in the middle range
- ✅ **Both datasets together (v12) give the best result:** 76.9 g, **82.5 % within ±100 g**, middle range 44 g. Bootstrap: 99 % vs v10 (mean gain 31 g), 75 % vs v11 (mean gain 11 g, not proven with 40 photos). **More varied data helped more than any change to the model**
- ❌ **Four near-empty photos still cause 45 % of v12's error** (141 g → 614 g, 137 g → 537 g, 3 g → 283 g, 36 g → 261 g); the other 36 photos have an MAE of about 47 g. All four have busy backgrounds (plants, windows, coloured light) seen through the nearly empty glass. MAE (76.9 g) is much higher than the median error (41 g) because of these few large misses
- ➖ **Averaging v11 and v12 predictions** gives 75.2 g, almost no gain over v12 alone
- ✅ **Higher input resolution (v13, 512 × 384) helped:** best epoch 76.9 → 66.0 g, and more importantly the honest last-10 average 84.2 → **69.8 g**, with a much calmer end of training (last 10 epochs between 66 and 73 g instead of 77–91 g). Bootstrap on the best epoch: 78 % probability that v13 is better (mean gain 11 g). Costs about 1.4× the training time (135 s instead of 95 s per epoch)
- ➖ **But resolution did not fix the near-empty case:** below 100 g stayed at about 120 g. The gain came from heavy bottles (> 520 g: 53.6 → 42.5 g) and two problem photos (3 g: 283 → 24 g, 141 g: 614 → 270 g). Three photos fail in almost every model: 36 g (large label), 137 g (plant behind the bottle) and 90 g (blue light)
- ➖ **A cosine learning-rate schedule over 50 epochs (v14) made the end of training very stable** (last 10 epochs within 77–80 g) **but worse:** 77.0 g, last-10 78.3 g (bootstrap: 94 % that v13 is better). The learning rate fell too early, so the model stopped learning (train MAE stuck at about 41 g vs 36 g in v13). A cosine schedule needs more epochs; planned for the final training
- ✅ **Band pooling (v15) fixed the "impossible" near-empty photos:** 137 g (plant behind the bottle): 425 → 140 g, 90 g (blue light): 296 → 106 g; below 100 g 123 → 79 g. **But three middle photos were predicted as almost empty** (359 → 115 g, 368 → 95 g, 467 → 134 g), so the overall MAE did not improve (69.2 g). In those photos the waterline lines up with a label edge, or the photo was taken from a low angle
- ✅ **Zoom/shift augmentation made band pooling work (v16):** 52.1 g, honest last-10 **63.1 g**, 90 % within ±100 g. Bootstrap: 98.5 % better than v15 (mean gain 17 g) and 91 % better than v13 (mean gain 14 g). The model now reads the waterline relative to the bottle instead of at fixed bands (e.g. 467 g: 134 → 372 g, 536 g: 456 → 537 g). Remaining large errors: 36 g → 403 g (large label; without this photo the MAE is 43.9 g) and 368 g → 109 g (waterline exactly at the label edge). Validation still varies between 56 and 70 g in the last 10 epochs
- ✅ **Parallel data loading (4 workers) made training about 3× faster** (135 → 45 s per epoch): before, the GPU waited for the CPU to decode and augment the photos; now the GPU is used about 90–100 %
- 🤝 **Comparison with a teammate's model** (EfficientNet-B0, whole photos 384 × 288, 1×1 conv to 128 channels + 8 bands + global features, sigmoid, bottle-type output, SmoothL1, OneCycle with 3e-4 / 1e-3, flip TTA): best epoch 52.0 g on the professor's photos, chosen on those photos like ours. With band pooling and zoom/shift, our ResNet-18 reached the same level (v16: 52.1 g); ResNet-34 at 768 × 576 (v22) is now clearly better (41.7 g)
- ❌ **A bottle-type output (v17) made the grams worse:** 68.9 g vs 52.1 g (bootstrap 99.9 %), honest 76.6 g vs 63.1 g. Telling the four bottles apart is easy (99 % after 6 epochs), so the shared backbone learned "which bottle" features (labels, shape) instead of "where is the water". The teammate weights this task much lower (grams 10×, bottle 0.3×)
- ➖ **The teammate's head and training recipe (v18) gave the most stable training** (last 10 epochs within 57–62 g, honest 60.3 g, 25 epochs only), but not a lower best epoch (56.6 g). Its global features brought back the background errors on near-empty bottles (90 g → 349 g, 137 g → 365 g)
- ➖ **Flip test-time augmentation did not help v16:** the mirrored photos gave 69.2 g instead of 52.1 g, the average 58.8 g. It shows how much luck is in a best epoch chosen on 40 photos: the same model is 17 g worse on the mirror images
- ✅ **ResNet-34 instead of ResNet-18 helped, but needs longer training:** after 50 epochs (v19) the best epoch was the last one (58.9 g); continuing for 30 more epochs (v20) gave **45.0 g**, median 22 g, 60 % within ±25 g, and fixed the 36 g photo with the large label (403 → 187 g). The validation MAE still jumped between 45 and 76 g in the last 10 epochs
- ➖ **ResNet-50 (v21) was no better than ResNet-34:** 46.2 g, honest 58.4 g (bootstrap: a tie), but almost twice as slow (124 s per epoch) and 6.8 GB GPU memory instead of 3 GB. The gain from a deeper backbone has flattened out
- ✅ **Crops and input at 768 × 576 (v22) gave the best single model:** 41.7 g, honest **53.1 g** (v20: 59.5 g), below 100 g only 25.7 g, the 36 g photo with the large label now 85 g. With mixed precision, ResNet-34 at 768 × 576 takes 93 s per epoch. Re-cropping all 5,706 photos with YOLO took 36 minutes
- ✅ **Averaging strong models helps:** v20 + v21 + v22 give **37.9 g, median 16.8 g**. Unlike the earlier v11 + v12 average, these models are strong and make different mistakes on the hard photos. Like every best epoch, it is somewhat optimistic, but averaging also reduces the luck of each single model
- ❌ **Two photos fail in every model since v4:** 137 g with a plant behind the nearly empty bottle (v22: 373 g) and 368 g with the waterline exactly at the top edge of the label (v22: 126 g). They add about 12 g to the MAE; without them, the 3-model average is at 26.2 g. They need training photos of these situations, not a different model
- ⚠️ **The duplicate check found 5 false "copies" in our own photos** when it was first run on all datasets (similar office scenes give similar 9 × 8 fingerprints; the weights did not match). The flags for our own photos were cleared, so v22 trains on the same 5,647 photos as before
- 🔁 **Run-to-run variation is real:** an interrupted and a restarted v19 with identical settings differed by 5–15 g per epoch
- ✅ **Perspective and stronger light augmentation (v23) fixed the backlit and unusual-pose photos:** 536 g in front of a window 87 → 2 g off, low camera angle 49 → 16 g, tilted bottle 67 → 26 g, and the 137 g photo with a plant behind the bottle 236 → 10 g off. Best epoch 38.2 g, honest 50.7 g (v22: 53.1 g)
- ✅ **12 bands and 100 epochs (v24) gave the best single model:** 34.9 g, honest **46.0 g**, median 18.5 g, and near-empty bottles **below 100 g only 9.7 g** off (the 36 g photo with the large label: 5 g off). At 768 × 576 the feature map has 24 rows, so 12 bands keep 2 rows per band, like 8 bands at 512 × 384. The validation MAE flattened at about 46 g in the last 20 epochs
- ⚠️ **Two photos remain:** 368 g with the waterline exactly at the label edge (v24: 89 g) and 137 g with a plant behind the bottle (v24: 376 g; v23 had it right at 127 g). That photo flips between models, a sign it sits on a "decision border" and needs more training examples of this kind. Without these two photos, v24 is at **23.1 g**
- 🤝 **Average of four models** (v21–v24): **33.6 g, median 13.5 g**, 75 % within ±25 g. The four models were chosen in advance (all strong ones), not as the best of many tried combinations, which would be optimistic on 40 photos
- ✅ **The YOLO crops are correct** for all 40 validation photos: the remaining errors come from what the photos show, not from cropping
- ⚠️ With only 40 photos, MAE differences below ~10–20 g can be chance

Plots: `results/step5_validation_scatter_<run>.png`, `results/step5_best_worst_<run>.png`, `results/compare_runs_ranges.png`, `results/compare_runs_trends.png`

---

## 🔥 Grad-CAM: Where Does the Model Look?

Grad-CAM colours the image areas that pushed the predicted grams **up** (red = strong influence), from the last convolution block (12 × 9 grid).

**v4 (whole photos)**

1. ✅ **The model does not use the background:** the heat is on the bottle, not on the floor, desk or walls
2. ⚠️ **It looks at the bottle, but not specifically at the water:** for nearly empty bottles predicted too high, the heat is on **empty glass, dimpled glass texture and labels**
3. ⚠️ **Transparent bottles show what is behind them:** a plant seen through a nearly empty bottle made it look "full" (137 → 601 g)

**v5 (crops)**

- ✅ For good predictions, the heat sits **on the water** (549 → 544 g, 585 → 592 g, 150 → 165 g)
- ❌ For the worst cases (all nearly empty), the heat is on the **empty middle of the bottle**, where window bars, plants, a hand or reflections are seen through the glass

**Conclusion:** the model reads the water when it is clearly visible, but cannot yet tell **empty glass with something behind it** from water.

Pictures: `results/step6_gradcam_best_<run>.png`, `results/step6_gradcam_worst_<run>.png`, `results/step6_gradcam_test_<run>.png`

---

## 🧪 Preprocessing Preview (Step 11)

Compared on the professor's crops: grayscale, CLAHE, horizontal edges (Sobel-y), adaptive threshold, Canny.

| Method | Verdict |
| :--- | :--- |
| Grayscale | ✅ Removes colour distractions (plants, coloured furniture) |
| CLAHE | ✅ Best single method: water regions become darker and more separated |
| Horizontal edges | ➖ Shows some waterlines, but label text lights up just as strongly |
| Adaptive threshold | ❌ Background textures turn into noise |
| Canny | ❌ Clean bottle outline, but the waterline is mostly not detected |

**Conclusion:** no method makes the waterline stand out on its own. A training run with three views (grayscale, CLAHE, horizontal edges) is prepared to test whether the combination helps.

Picture: `results/step11_preprocessing_preview.png`

---

## 📚 Related Work

| Paper | Approach | Relevance |
| :--- | :--- | :--- |
| Mottaghi et al., *See the Glass Half Full*, ICCV 2017 | ResNet-18 classifies fill level (6 classes) from a photo | Same direct approach as ours; about 32 % accuracy shows it is hard even with large data |
| Wu et al., *Liquid Content Detection in Transparent Containers*, Sensors 2023 | YOLO detects containers and classifies empty / little / half / much / full | Coarse classes, still far from perfect |
| Schober et al., *Vision-based robot manipulation of transparent liquid containers*, arXiv 2024 | Two steps: segment vessel + liquid, then a second network predicts mL (scale labels) | RMSE ~38 mL, ~18 mL when the container volume is known: finding the liquid first works better |
| Narasimhan et al., *Self-supervised Transparent Liquid Segmentation for Robotic Pouring*, 2022 | Segments clear water; fill level = water height ÷ cup height | Same "waterline → height → amount" idea |
| Eppel & Kachman, *Recognition of liquid surfaces in transparent vessels* | Searches for a curved line spanning the vessel width | Explains how to tell a liquid surface from label edges |
| Qiao et al., *Water Level Measurement Based on YOLOv5s*, Sensors 2022 | YOLO + waterline row from a binarised profile | Under 1 cm error in 95 % of daylight images, but only 45 % with **transparent water** |
| Cobo et al., *Artificial intelligence to estimate wine volume from single-view images*, Heliyon 2022 | Regression CNN (Xception, 528 × 528 px, one linear output) on 24,305 photos of red wine | MAE 8 mL, but on a random split of the same lab photos; busy backgrounds lowered accuracy. Supports regression, higher resolution and more background variety |

---

## 🌿 Branches

| Branch | Contains |
| :--- | :--- |
| `main` | Our dataset, crops, `model.py` head, v1–v5, v7, v8, preprocessing preview |
| `experiment-other-dataset` | Second dataset (step 9), `DATA_SOURCE` option (ours / other / both), v6, v11, fine-tuning script (step 10) |
| `experiment-combined` | Copy of `experiment-other-dataset` + v12 (both datasets, best result); **merged into `main`** |

The branches keep the main code safe; if an experiment is kept, it is merged into `main`. After the merge, `main` was cleaned into **one pipeline for all datasets** (the separate step 9 for the second dataset was removed); the branches stay as a record of the experiments. Tag `before-other-dataset` marks the state before the experiment.

---

## 📁 Project Structure

```
Water_bottle_level_detection_AIP/
├── src/
│   ├── config.py, data.py, crop.py, model.py, preprocess.py
│   ├── make_labels.py
│   ├── step1_prepare_images.py … step7_make_crops.py
│   ├── step11_preview_preprocessing.py
│   ├── compare_runs.py
│   └── memory_test.py
├── results/              ← plots, predictions, step7_crop_log.csv, experiments.csv, validation_log.csv, compare_runs.csv
├── models/               ← trained weights (.pt) + head settings (.json), not in Git
├── check_gpu.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Run

1. Create and activate a virtual environment
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install PyTorch with CUDA (command from [pytorch.org](https://pytorch.org/get-started/locally/)), then the rest:
   ```bash
   pip install -r requirements.txt
   ```
3. Set the dataset and validation paths in `src/config.py`
4. Prepare the data (once, and again after adding photos or a dataset):
   ```bash
   python src/make_labels.py
   python src/step7_make_crops.py
   ```
5. For every experiment (set `RUN_NAME` and `DATA_SOURCES` in `step4_train.py`); step 4 validates on the professor's photos itself:
   ```bash
   python src/step4_train.py
   python src/compare_runs.py
   ```
   `step5_evaluate.py` and `step6_gradcam.py` are optional (extra plots, Grad-CAM).

---

## 🔜 Next Steps

The model keeps predicting **grams directly**. Ordered by expected gain:

- 📸 **New photos of the hard cases**: near-empty bottles (0–150 g) in front of plants, windows and coloured light, waterlines at the top edge of a label, low camera angles. Added as one more entry in `DATASETS`
- 📸 **v25 = v24's settings + the new photos** of the hard cases; check above all the label-edge photo (368 g) and the plant photo (137 g)
- 🎯 **Final step 1: fine-tuning on the professor's 40 photos** (allowed), with 5-fold cross-validation for an honest number, then on all 40
- 📉 **Final step 2: EMA weight averaging** so the final model is stable
- 🧪 **Final step 3: one-command test script** for the professor's test folder (YOLO crop, each model at its own input size, ensemble average, MAE if labels are given)
- 🧪 **Preprocessing run** (grayscale + CLAHE + horizontal edges)
- 📏 **Waterline approach:** label the waterline on ~400 crops, train a model to find it, convert height to grams per bottle (supported by the related work)
- 📝 Report and presentation

---

## 🛠️ Tech Stack

Python · PyTorch · timm · torchvision · ultralytics (YOLO11) · OpenCV · Pillow · pandas · matplotlib · tqdm

---

<div align="center">

🎓 *Made for the AI Project course at OTH Amberg-Weiden*

</div>
