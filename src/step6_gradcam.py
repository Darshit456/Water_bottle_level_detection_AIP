"""
Step 6: See what the model looks at (Grad-CAM).

For each photo, Grad-CAM colours the areas that pushed the predicted grams UP:
  red  = strong influence, blue = little influence.
If the red is on the water / waterline, the model uses the water.
If it is on the background, floor, cap or labels, it uses shortcuts.

Saves three pictures in results/:
  step6_gradcam_best_<run>.png    6 best validation predictions
  step6_gradcam_worst_<run>.png   6 worst validation predictions
  step6_gradcam_test_<run>.png    6 photos from our own test split

Needs results/step5_validation_<run>.csv (run step 5 for this model first).

Run from the project folder:
    python src/step6_gradcam.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import CACHE_DIR, CROP_DIR, LABELS_CSV, MODELS_DIR, RESULTS_DIR, VAL_CROP_DIR, VAL_DIR
from data import IMG_HEIGHT, IMG_WIDTH, SCALE, eval_transform, load_photo

# ---------- Settings ----------
RUN_NAME = "resnet18_v5"       # which saved model to explain
USE_CROPS = True               # must match how the model was trained (v1-v4: False)
MODEL_NAME = "resnet18"
N_PER_PICTURE = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- Load the model ----------
model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
model.load_state_dict(torch.load(MODELS_DIR / f"{RUN_NAME}.pt", map_location=DEVICE))
model = model.to(DEVICE).eval()

# Grad-CAM looks at the LAST convolution block (512 maps of 12 x 9)
cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
targets = [ClassifierOutputTarget(0)]   # our single output = predicted water


def explain(img):
    """img: upright PIL photo -> (picture with heatmap, predicted grams)."""
    x = eval_transform(img).unsqueeze(0).to(DEVICE)        # (1, 3, 384, 288)
    heat = cam(input_tensor=x, targets=targets)[0]         # (384, 288), values 0..1
    with torch.no_grad():
        pred = max(model(x).item() * SCALE, 0.0)
    shown = np.asarray(img.resize((IMG_WIDTH, IMG_HEIGHT))) / 255.0   # same size as the model saw
    overlay = show_cam_on_image(shown.astype(np.float32), heat, use_rgb=True)
    return shown, overlay, pred


def save_grid(items, title, filename):
    """items: list of (PIL image, true grams). Top row: photo, bottom row: heatmap."""
    n = len(items)
    plt.figure(figsize=(3 * n, 8))
    for k, (img, true_g) in enumerate(items):
        shown, overlay, pred = explain(img)
        plt.subplot(2, n, k + 1)
        plt.imshow(shown)
        plt.title(f"true {true_g} g", fontsize=10)
        plt.axis("off")
        plt.subplot(2, n, n + k + 1)
        plt.imshow(overlay)
        plt.title(f"pred {pred:.0f} g", fontsize=10)
        plt.axis("off")
    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=100)
    plt.close()
    print(f"Saved results/{filename}")


# ---------- Validation photos: best and worst ----------
val = pd.read_csv(RESULTS_DIR / f"step5_validation_{RUN_NAME}.csv").sort_values("error_g")
def load_val(f):
    return Image.open(VAL_CROP_DIR / f).convert("RGB") if USE_CROPS else load_photo(VAL_DIR / f)


best = [(load_val(r.filename), r.water_g) for r in val.head(N_PER_PICTURE).itertuples()]
worst = [(load_val(r.filename), r.water_g) for r in val.tail(N_PER_PICTURE).itertuples()]
save_grid(best, f"{RUN_NAME}: BEST validation predictions (red = pushed prediction up)",
          f"step6_gradcam_best_{RUN_NAME}.png")
save_grid(worst, f"{RUN_NAME}: WORST validation predictions (red = pushed prediction up)",
          f"step6_gradcam_worst_{RUN_NAME}.png")

# ---------- Our own test photos (one or two per bottle) ----------
test = pd.read_csv(LABELS_CSV).query("split == 'test'")
sample = test.groupby("bottle_id").sample(2, random_state=1).head(N_PER_PICTURE)
image_dir = CROP_DIR if USE_CROPS else CACHE_DIR
ours = [(Image.open(image_dir / r.filename).convert("RGB"), r.water_g) for r in sample.itertuples()]
save_grid(ours, f"{RUN_NAME}: our test photos (red = pushed prediction up)",
          f"step6_gradcam_test_{RUN_NAME}.png")