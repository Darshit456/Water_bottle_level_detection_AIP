"""
Step 4: Train the model (transfer learning with ResNet-18).

Data setup (as required by the professor):
  TRAIN      : ALL our photos (no own train/test split any more)
  VALIDATION : the professor's 40 photos, checked after EVERY epoch
               -> the epoch with the lowest validation MAE is kept
  TEST       : the professor's hidden test set (evaluated later, never used here)

Each epoch:
  1. TRAIN: show all training photos (with augmentation) in batches of 16,
     and after every batch adjust the weights a little
  2. VALIDATE: predict the professor's 40 photos (no augmentation), measure the MAE
  3. SAVE: keep the weights of the epoch with the lowest validation MAE (<run>.pt)

At the end:
  - validation results by weight range and tolerance accuracy (best epoch)
  - plots: learning curve, predicted vs true, example photos
  - one row added to results/experiments.csv

Run from the project folder:
    python src/step4_train.py
"""
import random
import subprocess
import time
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader

from config import CACHE_DIR, CROP_DIR, LABELS_CSV, MODELS_DIR, RESULTS_DIR, VAL_CROP_DIR, VAL_DIR
from data import IMG_HEIGHT, IMG_WIDTH, SCALE, BottleDataset, eval_transform, train_transform
from model import build_model, save_model_info

# ---------- Settings (change these for new experiments) ----------
RUN_NAME = "resnet18_v10"      # name for the saved model, plots and log (must be NEW)
MODEL_NAME = "resnet18"
EPOCHS = 50                    # how many times the model sees all training photos
BATCH_SIZE = 16                # photos per weight update
LEARNING_RATE = 1e-4           # how big each weight change is (0.0001)
SEED = 42                      # same seed -> (almost) same result every run
USE_CROPS = True               # must be True: the professor's photos are used as crops
IMAGE_DIR = CROP_DIR if USE_CROPS else CACHE_DIR
HEAD_SIZES = [256, 64]         # hidden layers between global pooling and the output; [] = 512 -> 1
DROPOUT = 0.3                  # share of hidden neurons switched off per training step
RANGES = [(0, 250, "0-250 g"), (251, 520, "251-520 g"), (521, 100_000, "> 520 g")]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, optimizer):
    """One pass over all training photos. Returns the average error in grams."""
    model.train()                                   # learning mode
    total_error, count = 0.0, 0
    for images, targets in loader:
        images, targets = images.to(DEVICE), targets.to(DEVICE)

        preds = model(images).squeeze(1)            # 1. FORWARD: guess 16 values
        loss = F.l1_loss(preds, targets)            # 2. LOSS: how wrong on average?

        optimizer.zero_grad()                       #    forget last batch's directions
        loss.backward()                             # 3. BACKWARD: direction for every weight
        optimizer.step()                            # 4. UPDATE: small step in that direction

        total_error += loss.item() * len(images)
        count += len(images)
    return total_error / count * SCALE


@torch.no_grad()                                    # predicting only, no learning
def predict(model, loader):
    model.eval()                                    # use mode
    preds = []
    for images, _ in loader:
        preds.append(model(images.to(DEVICE)).squeeze(1).cpu())
    grams = torch.cat(preds).numpy() * SCALE
    return np.clip(grams, 0, None)                  # water can't be negative


def report(name, val_df, pred):
    """Print validation MAE by range, near-empty, and tolerance accuracy. Returns the MAE."""
    true = val_df["water_g"].values
    err = np.abs(pred - true)
    print(f"\n{name}: validation MAE {err.mean():.1f} g")
    for lo, hi, label in RANGES:
        inside = (true >= lo) & (true <= hi)
        print(f"  {label:10s} ({inside.sum():2d} photos): {err[inside].mean():6.1f} g")
    print(f"  below 100 g ({(true < 100).sum():2d} photos): {err[true < 100].mean():6.1f} g")
    print(f"  within +/-25 / 50 / 100 g: {(err <= 25).mean() * 100:.1f} % / "
          f"{(err <= 50).mean() * 100:.1f} % / {(err <= 100).mean() * 100:.1f} %")
    return err.mean()


def plot_learning_curve(history, baseline, best_epoch):
    plt.figure(figsize=(8, 4))
    plt.plot(history["epoch"], history["train_mae"], label="train MAE (all our photos)")
    plt.plot(history["epoch"], history["val_mae"], label="validation MAE (professor's 40 photos)")
    plt.axhline(baseline, color="gray", ls="--", label=f"baseline ({baseline:.0f} g)")
    plt.axvline(best_epoch, color="red", ls=":", label=f"best epoch ({best_epoch})")
    plt.xlabel("epoch")
    plt.ylabel("average error (g)")
    plt.title(f"Learning curve: {RUN_NAME}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"step4_learning_curve_{RUN_NAME}.png", dpi=120)
    plt.close()


def plot_scatter(val_df):
    plt.figure(figsize=(6, 6))
    plt.scatter(val_df["water_g"], val_df["pred_g"], s=30, alpha=0.75)
    top = max(val_df["water_g"].max(), val_df["pred_g"].max()) * 1.05
    plt.plot([0, top], [0, top], "k--", lw=1, label="perfect prediction")
    plt.xlabel("true water (g)")
    plt.ylabel("predicted water (g)")
    plt.title(f"Validation (best epoch): {RUN_NAME}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"step4_val_scatter_{RUN_NAME}.png", dpi=120)
    plt.close()


def plot_examples(val_df):
    ordered = val_df.sort_values("error_g")
    picks = pd.concat([ordered.head(4), ordered.tail(4)])
    plt.figure(figsize=(12, 8))
    for k, (_, r) in enumerate(picks.iterrows(), start=1):
        plt.subplot(2, 4, k)
        plt.imshow(Image.open(VAL_CROP_DIR / r["filename"]))
        tag = "BEST" if k <= 4 else "WORST"
        plt.title(f"{tag}: true {r['water_g']} g\npred {r['pred_g']:.0f} g", fontsize=10)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"step4_val_examples_{RUN_NAME}.png", dpi=110)
    plt.close()


def log_experiment(row):
    """Append one line to results/experiments.csv."""
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    row["git_commit"] = commit
    log_path = RESULTS_DIR / "experiments.csv"
    pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


def main():
    # Safety check: never overwrite a model that already exists
    if (MODELS_DIR / f"{RUN_NAME}.pt").exists():
        print(f"STOP: models/{RUN_NAME}.pt already exists.")
        print("Change RUN_NAME at the top of this file (e.g. the next version number) and run again.")
        return
    if not USE_CROPS:
        raise SystemExit("Validation on the professor's photos uses crops: set USE_CROPS = True")

    set_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # ---------- Data ----------
    # TRAIN: all our photos (the old 'split' column is ignored)
    train_df = pd.read_csv(LABELS_CSV)
    log = pd.read_csv(RESULTS_DIR / "step7_crop_log_train.csv")
    no_bottle = set(log.loc[log["fallback"], "filename"])   # YOLO found no bottle -> not a crop
    train_df = train_df[~train_df["filename"].isin(no_bottle)].reset_index(drop=True)
    print(f"Using crops from {CROP_DIR} ({len(no_bottle)} photos without a detected bottle left out)")

    # VALIDATION: the professor's 40 photos (crops from step 7)
    val_df = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])

    train_loader = DataLoader(BottleDataset(train_df, train_transform, IMAGE_DIR),
                              batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(SEED))
    val_loader = DataLoader(BottleDataset(val_df, eval_transform, VAL_CROP_DIR),
                            batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    baseline = np.abs(val_df["water_g"] - train_df["water_g"].mean()).mean()
    print(f"Device: {DEVICE}")
    print(f"Train photos: {len(train_df)} (all our photos, {len(train_loader)} batches)")
    print(f"Validation photos: {len(val_df)} (professor)")
    print(f"Baseline (always guess {train_df['water_g'].mean():.0f} g): validation MAE = {baseline:.1f} g")

    # ---------- Model + optimiser ----------
    model = build_model(MODEL_NAME, HEAD_SIZES, DROPOUT).to(DEVICE)   # pretrained backbone + head
    save_model_info(RUN_NAME, MODEL_NAME, HEAD_SIZES, DROPOUT)          # models/<run>.json
    print(f"Head: {model.fc}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # ---------- Training loop ----------
    best_mae, best_epoch = float("inf"), 0
    best_path = MODELS_DIR / f"{RUN_NAME}.pt"
    history = {"epoch": [], "train_mae": [], "val_mae": []}

    print(f"\nTraining {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        train_mae = train_one_epoch(model, train_loader, optimizer)
        val_mae = np.abs(predict(model, val_loader) - val_df["water_g"].values).mean()

        history["epoch"].append(epoch)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)

        note = ""
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            torch.save(model.state_dict(), best_path)        # save the weights
            note = "  <- best so far, saved"
        print(f"Epoch {epoch:3d}/{EPOCHS} | train MAE {train_mae:6.1f} g | "
              f"val MAE {val_mae:6.1f} g | {time.time() - start:3.0f} s{note}")

    pd.DataFrame(history).to_csv(RESULTS_DIR / f"step4_history_{RUN_NAME}.csv", index=False)

    # ---------- Results ----------
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    val_df["pred_g"] = predict(model, val_loader)
    val_df["error_g"] = (val_df["pred_g"] - val_df["water_g"]).abs()
    val_df.to_csv(RESULTS_DIR / f"step4_val_predictions_{RUN_NAME}.csv", index=False)

    print(f"\nBaseline: validation MAE {baseline:.1f} g")
    report(f"BEST epoch {best_epoch}", val_df, val_df["pred_g"].values)

    plot_learning_curve(history, baseline, best_epoch)
    plot_scatter(val_df)
    plot_examples(val_df)
    log_experiment({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "run": RUN_NAME, "model": MODEL_NAME + " (crops)",
        "setup": "train=all ours, val=professor",
        "image_size": f"{IMG_HEIGHT}x{IMG_WIDTH}",
        "head": str(HEAD_SIZES), "dropout": DROPOUT,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "train_photos": len(train_df), "val_photos": len(val_df),
        "baseline_mae": round(baseline, 1), "best_epoch": best_epoch,
        "val_mae_best": round(best_mae, 1),
    })

    print(f"\nModel saved : {best_path}")
    print(f"Plots       : results/step4_learning_curve_{RUN_NAME}.png, step4_val_scatter_{RUN_NAME}.png, "
          f"step4_val_examples_{RUN_NAME}.png")
    print("Log         : results/experiments.csv (one new row)")


if __name__ == "__main__":
    main()
