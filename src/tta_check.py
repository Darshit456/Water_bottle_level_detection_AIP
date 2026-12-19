"""
tta_check.py
Does test-time flip help? Evaluates a trained model on the professor's 40 crops
  1. normally
  2. with flip TTA: predict the photo AND its mirror image, take the average
Nothing is trained or saved.

Run from the project folder (data.py must have the image size the model was trained with):
    python src/tta_check.py
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image

from config import VAL_CROP_DIR, VAL_DIR
from data import SCALE, eval_transform
from model import load_trained_model

RUN_NAME = "resnet18_v16"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    model = load_trained_model(RUN_NAME, device=DEVICE)
    val = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])
    normal, flipped = [], []
    with torch.no_grad():
        for f in val["filename"]:
            x = eval_transform(Image.open(VAL_CROP_DIR / f).convert("RGB")).unsqueeze(0).to(DEVICE)
            normal.append(model(x).item() * SCALE)
            flipped.append(model(torch.flip(x, dims=[3])).item() * SCALE)   # mirror image (left <-> right)
    true = val["water_g"].values
    normal, flipped = np.clip(normal, 0, None), np.clip(flipped, 0, None)
    tta = (normal + flipped) / 2
    for name, pred in [("normal", normal), ("mirror only", flipped), ("flip TTA (average)", tta)]:
        err = np.abs(pred - true)
        print(f"{RUN_NAME} {name:20s}: MAE {err.mean():6.1f} g | median {np.median(err):5.1f} g | "
              f"within 50 / 100 g: {(err <= 50).mean() * 100:4.1f} % / {(err <= 100).mean() * 100:4.1f} %")


if __name__ == "__main__":
    main()
