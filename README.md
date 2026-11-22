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

The professor provides a separate **validation set** (40 photos with the true water weight), which is used as the final test.

---

## 🚀 Progress

| Step | Stage | Status |
| :---: | :--- | :---: |
| – | 📸 Dataset collection | ✅ Levels from empty to full for all bottles (dataset now frozen) |
| – | 🏷️ Data labeling (`labels.csv`) | ✅ Done |
| 1 | 🖼️ Image preparation (rotation + resizing) | ✅ Done |
| 2 | 🔢 Data pipeline (tensors, augmentation, DataLoader) | ✅ Done |
| 3 | 🔍 Model inspection (ResNet-18 layers, filters, feature maps) | ✅ Done |
| 4 | 🧠 Model training | ✅ Done (v1–v4) |
| 5 | 📊 Evaluation on the professor's validation set | ✅ Done (v1–v4) |
| 6 | 🔥 Grad-CAM: where does the model look? | ✅ Done (v4) |
| 7 | ✂️ Crop the bottle with YOLO, then train v5 | ⚪ Next |

---

## 🍶 Dataset

Photos of **4 bottles**, each filled with a known amount of water (weighed on a kitchen scale, 1 ml ≈ 1 g).

| ID | Bottle | Size | Material |
| :---: | :--- | :---: | :---: |
| A | Labertaler Stephanie Medium | 1.0 L | PET |
| B | Kondrauer Prickelnd | 0.7 L | Glass |
| C | Staatl. Fachingen Medium | 0.75 L | Glass |
| D | Labertaler Stephanie Mild | 0.5 L | Glass |

**Current state**

- 📷 **2870 photos**, from empty to full for every bottle (full = up to the company's fill line)
- 💡 Different backgrounds, lighting, angles and distances (mostly one university lab, newer photos in more varied places)
- 🔀 Train / test split **by fill level** (all photos of one level stay together): **2304 train, 566 test**
- 🧊 **Dataset frozen** from v4 on, so all following experiments are compared on the same data

| Bottle | Test levels |
| :---: | :--- |
| A | 138, 300, 550, 799 g |
| B | 153, 313, 565 g |
| C | 150, 313, 588 g |
| D | 100, 281, 500 g |

Level folders must be named like `0123gm` (`make_labels.py` skips any other folder name, so stray folders like `New folder` can never be read as a weight).

**Folder structure** (stored outside the repository, path set in `src/config.py`):

```
Bottle_dataset/
├── Bottle_A/
│   ├── 0000gm/   ← water weight in grams
│   ├── 0021gm/
│   └── ...
├── Bottle_B/ ...
├── Bottle_C/ ...
├── Bottle_D/ ...
└── labels.csv    ← created by src/make_labels.py
```

`labels.csv` columns: `filename`, `bottle_id`, `water_g`, `split`.

---

## 🧠 Approach

```
photo → upright + resize → augmentation (train only) → tensor → normalise → ResNet-18 → grams
```

- **Transfer learning:** ResNet-18 pretrained on ImageNet (via `timm`), last layer replaced by **one output** (water in grams ÷ 1000)
- **Input:** 384 × 288 px (portrait), normalised with ImageNet mean/std
- **Augmentation:** horizontal flip, rotation ±8°, colour jitter (never vertical flip)
- **Target:** the model predicts **grams directly** (one output = grams ÷ 1000)
- **Training:** L1 loss (= MAE), AdamW, learning rate 1e-4, batch size 16, 30 epochs (15 in v1/v2), all layers fine-tuned; the epoch with the lowest test MAE is kept
- **Metric:** MAE (mean absolute error) in grams

---

## 🪜 Steps

| Script | What it does |
| :--- | :--- |
| `src/make_labels.py` | Reads the dataset folders (`0123gm` names only) and creates `labels.csv` with the train/test split; prints gaps and a baseline |
| `src/step1_prepare_images.py` | Applies the phone's EXIF rotation and saves small copies (max 512 px) in a cache folder |
| `src/step2_check_data.py` | Shows how one photo becomes a tensor, saves an augmentation preview, checks one batch |
| `src/step3_look_at_model.py` | Lists the ResNet-18 parts, traces the tensor shape through every layer, shows first-layer filters and feature maps |
| `src/step4_train.py` | Trains the model, saves the best weights, plots, prints results per bottle and level, and logs the run in `results/experiments.csv` |
| `src/step5_evaluate.py` | Tests a saved model on the professor's validation photos, reports MAE by range (0–250 / 251–520 / > 520 g) against baselines, saves best/worst examples and logs to `results/validation_log.csv` |
| `src/step6_gradcam.py` | Grad-CAM heatmaps for the best and worst validation photos and some of our test photos: shows which image areas pushed the predicted grams up |
| `src/data.py` | Shared data code: photo loading, transforms and `BottleDataset` (used by steps 2–5) |
| `src/config.py` | All paths in one place |

---

## 🧪 Experiments

Each experiment changes **one thing**, so we know what caused the difference. `RUN_NAME` in `step4_train.py` and `step5_evaluate.py` names the run.

| Run | What changed | Train / test photos | Epochs | Best epoch |
| :---: | :--- | :---: | :---: | :---: |
| v1 | First model, data 0–258 g + full | 1069 / 111 | 15 | 10 |
| v2 | **More data** (14 levels per bottle) | 1901 / 397 | 15 | 13 |
| v3 | **Train longer** (same data as v2) | 1901 / 397 | 30 | 28 |
| v4-old | High levels for B, C, part of A | 2157 / 493 | 30 | 25 |
| **v4** | **Full dataset** (all bottles up to full, same settings as v3) | 2304 / 566 | 30 | 29 |

> v4-old was retrained on the full dataset under the same name; its numbers are kept here for comparison. In `results/experiments.csv` and `validation_log.csv` the two v4 rows can be told apart by date and photo counts.

---

## 📊 Results on Our Test Split

| Run | Baseline (always guess the train mean) | ResNet-18 | Improvement over baseline |
| :---: | :---: | :---: | :---: |
| v1 | 98.3 g | **56.9 g** | +42 % |
| v2 | 48.6 g | 68.9 g | −42 % |
| v3 | 48.6 g | 59.6 g | −23 % |
| v4-old | 112.5 g | 75.1 g | +33 % |
| **v4** | 151.8 g | **75.7 g** | **+50 %** |

> ⚠️ The test split changes whenever new levels are added, so test numbers are only comparable within the same data (v2 vs v3). The validation set below is the fair comparison across all runs.

**v4 per test level:** middle and high levels are predicted well (B 565 g → 531 g, C 588 g → 588 g, A 799 g → 782 g); low levels are predicted too high for every bottle (A 138 g → 306 g on average); the small bottle D when full is predicted far too low (500 g → 298 g), so the model mixes up bottle sizes.

Plots: `results/step4_learning_curve.png`, `results/step4_test_scatter.png`, `results/step4_test_examples.png`

---

## 🎯 Validation Results (professor's 40 photos)

The validation photos were taken by the professor in other places, so they show how the model works on **truly new** photos. This set never changes, so all runs can be compared directly.

| Run | 0–250 g (15) | 251–520 g (12) | > 520 g (13) | **All (40)** | Baseline (mean guess) | Improvement |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| v1 | **93.5 g** | 271.1 g | 462.3 g | 266.7 g | 233.7 g | −14 % |
| v2 | 173.1 g | **80.4 g** | 190.5 g | 151.0 g | 219.7 g | 31 % |
| v3 | 141.1 g | 135.3 g | 186.7 g | 154.2 g | 219.7 g | 30 % |
| v4-old | 210.9 g | 90.4 g | 139.6 g | 151.7 g | 213.5 g | 29 % |
| **v4** | 195.1 g | 105.9 g | **85.7 g** | **132.8 g** | 212.5 g | **37.5 %** |

**What we learned**

- ✅ **More data helps exactly where it is added:** 251–520 g dropped from 271 g (v1) to 80 g (v2); > 520 g dropped from 462 g (v1) to **86 g** (v4), e.g. 588 → 586 g, 650 → 696 g, 680 → 640 g, 926 → 816 g
- ✅ **v4 (full dataset) is the best model so far:** 132.8 g overall, 37.5 % better than guessing, breaking the ~151 g plateau of v2–v4-old
- ➖ **Training longer did not help** (v2 vs v3, same data)
- ❌ **Low weights are still predicted far too high** in every version since v2 (v4: 3 → 325 g, 90 → 576 g, 137 → 601 g)
- ⚠️ **Predictions are pulled towards the training average:** as more high levels were added (average 244 → 376 g), nearly empty bottles were predicted higher

Plots: `results/step5_validation_scatter_<run>.png`, `results/step5_best_worst_<run>.png`

---

## 🔥 Grad-CAM: Where Does the Model Look? (v4)

Grad-CAM colours the image areas that pushed the predicted grams **up** (red = strong influence). It uses the last convolution block (12 × 9 grid), so the heatmap shows regions, not exact lines.

**Findings**

1. ✅ **The model does not use the background:** in almost all photos the heat is on the bottle, not on the floor, desk or walls (the varied photo locations worked)
2. ⚠️ **It looks at the bottle, but not specifically at the water:** in good predictions the heat is on the water (189 → 179 g, 406 → 428 g); for nearly empty bottles predicted too high, the heat is on **empty glass, dimpled glass texture and labels** (36 g → 381 g: heat on the Kondrauer label)
3. ⚠️ **Transparent bottles show what is behind them:** a plant seen through a nearly empty bottle made it look "full" (137 → 601 g); cropping cannot remove what is seen *through* the bottle
4. ⚠️ One correct prediction was right for the wrong reason (100 → 68 g, heat scattered over the background)

**Conclusion:** the core problem is that the model cannot yet reliably tell **water from empty glass**, and it mixes up bottle sizes.

Pictures: `results/step6_gradcam_best_<run>.png`, `results/step6_gradcam_worst_<run>.png`, `results/step6_gradcam_test_<run>.png`

---

## 📁 Project Structure

```
Water_bottle_level_detection_AIP/
├── src/
│   ├── config.py
│   ├── data.py
│   ├── make_labels.py
│   ├── step1_prepare_images.py
│   ├── step2_check_data.py
│   ├── step3_look_at_model.py
│   ├── step4_train.py
│   ├── step5_evaluate.py
│   └── step6_gradcam.py
├── results/              ← plots, predictions, experiments.csv, validation_log.csv
├── models/               ← trained weights (.pt), not in Git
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
4. Run the steps in order:
   ```bash
   python src/make_labels.py
   python src/step1_prepare_images.py
   python src/step2_check_data.py
   python src/step3_look_at_model.py
   python src/step4_train.py
   python src/step5_evaluate.py
   python src/step6_gradcam.py
   ```

---

## 🔜 Next Steps

The model keeps predicting **grams directly**. Each run changes one thing, on the frozen dataset:

- ✂️ **v5 – Step 7:** crop the bottle with a pretrained YOLO detector so it fills the whole input image (the waterline gets many more pixels)
- 🍶 **v6:** add a second training task (bottle type A/B/C/D) next to the grams output, so the model learns bottle size (fixes D full 500 g → 298 g)
- 🚀 **v7:** higher resolution and/or a stronger backbone (EfficientNet, ConvNeXt)
- 🔁 Test-time augmentation (average original + mirrored photo) in evaluation
- 🔥 Grad-CAM after each change to check whether the heat moves to the waterline
- 📝 Report and presentation

---

## 🛠️ Tech Stack

Python · PyTorch · timm · torchvision · Pillow · pandas · matplotlib · tqdm

---

<div align="center">

🎓 *Made for the AI Project course at OTH Amberg-Weiden*

</div>