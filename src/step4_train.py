"""
Step 4: Train the model (transfer learning with a pretrained ResNet; MODEL_NAME below).

Data setup (as required by the professor):
  TRAIN      : ALL photos of the datasets in DATA_SOURCES (names from config.DATASETS),
               read from labels_all.csv (make_labels.py) and the crop log (step 7),
               without photos where no bottle was found and without copies of validation photos
  VALIDATION : the professor's 40 photos, checked after EVERY epoch
               -> the epoch with the lowest validation MAE is kept
  TEST       : the professor's hidden test set (evaluated later, never used here)

Run from the project folder:
    python src/step4_train.py
"""
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from config import ALL_LABELS_CSV, DATASETS, MODELS_DIR, RESULTS_DIR, VAL_CROP_DIR, VAL_DIR
from data import IMG_HEIGHT, IMG_WIDTH, SCALE, eval_transform, train_transform
from model import build_model, save_model_info

# ---------- Settings (change these for new experiments) ----------
RUN_NAME = "resnet34_v24"      # name for the saved model, plots and log (must be NEW)
DATA_SOURCES = ["ours", "other"]   # which datasets to train on (keys of config.DATASETS)
MODEL_NAME = "resnet34"
INIT_FROM = None               # continue from these saved weights (same architecture); None = start from ImageNet
EPOCHS = 100                    # how many times the model sees all training photos
BATCH_SIZE = 16                # photos per weight update
LEARNING_RATE = 1e-4           # constant / cosine: learning rate for all layers (0.0001)
LR_SCHEDULE = "constant"       # "onecycle": warm up to the max below, then fall (per batch); "cosine"; "constant"
MAX_LR_BACKBONE = 3e-4         # onecycle only: peak learning rate of the pretrained backbone
MAX_LR_HEAD = 1e-3             # onecycle only: peak learning rate of the new layers (bands, head)
WEIGHT_DECAY = 1e-4            # AdamW weight decay (onecycle only; constant/cosine use the AdamW default)
LOSS = "l1"                    # "l1" (v1-v17) or "smoothl1" (like L2 below 50 g, like L1 above)
TTA = False                    # validation: average the prediction of each photo and its mirror image
MIN_LR = 1e-6                  # smallest learning rate at the end (cosine only)
SEED = 42                      # same seed -> (almost) same result every run
BANDS = 12                      # 0 = global pooling (v1-v14); 8 = average per horizontal band (keeps the height)
DESIGN = "ours"                # band head: "ours" (v15-v17) or "partner" (128-channel bands + global features + sigmoid)
BOTTLES = []                   # bottle types for the second output; [] = grams only (v1-v16)
CLASS_WEIGHT = 0.1             # how much the bottle-type error counts next to the grams error
HEAD_SIZES = [256, 64]         # hidden layers between pooling and the output; [] = directly -> 1
DROPOUT = 0.3                  # share of hidden neurons switched off per training step
RANGES = [(0, 250, "0-250 g"), (251, 520, "251-520 g"), (521, 100_000, "> 520 g")]
USE_AMP = True                 # mixed precision: 16-bit computing on the GPU, about half the memory and faster
NUM_WORKERS = 4                # CPU processes preparing photos in parallel (speed only); 0 if errors occur
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class CropDataset(Dataset):
    """Every row has its own folder (image_dir), so ours and theirs can be mixed."""

    def __init__(self, df, transform):
        self.paths = [Path(d) / f for d, f in zip(df["image_dir"], df["filename"])]
        self.targets = (df["water_g"].values / SCALE).astype("float32")
        # bottle type as a number (A=0, B=1, ...); -1 if unknown (professor's photos have no bottle label)
        if "bottle_id" in df.columns and BOTTLES:
            self.bottles = df["bottle_id"].map({b: k for k, b in enumerate(BOTTLES)}).fillna(-1).astype(int).values
        else:
            self.bottles = [-1] * len(self.paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.transform(img), torch.tensor(self.targets[i]), torch.tensor(self.bottles[i])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_training_photos():
    """All photos of DATA_SOURCES, without 'no bottle found' photos and validation copies."""
    unknown = set(DATA_SOURCES) - set(DATASETS)
    if unknown:
        raise SystemExit(f"Unknown dataset(s) in DATA_SOURCES: {unknown}. Known: {list(DATASETS)}")
    labels = pd.read_csv(ALL_LABELS_CSV)
    log = pd.read_csv(RESULTS_DIR / "step7_crop_log.csv", keep_default_na=False)
    df = labels[labels["source"].isin(DATA_SOURCES)].merge(
        log[["source", "filename", "fallback", "duplicate_of"]], on=["source", "filename"], how="left")
    if df["fallback"].isna().any():
        raise SystemExit("Some photos have no crop yet: run python src/step7_make_crops.py first")
    usable = (~df["fallback"].astype(bool)) & (df["duplicate_of"] == "")
    print(f"Left out: {(~usable).sum()} photos (no bottle found or copy of a validation photo)")
    df = df[usable].reset_index(drop=True)
    df["image_dir"] = df["source"].map(lambda s: str(DATASETS[s]["crop_dir"]))
    return df


def grams_loss_fn(preds, targets):
    if LOSS == "smoothl1":
        return F.smooth_l1_loss(preds, targets, beta=0.05)   # 0.05 = 50 g
    return F.l1_loss(preds, targets)


SCALER = torch.amp.GradScaler("cuda", enabled=USE_AMP and DEVICE == "cuda")


def autocast():
    """Mixed precision only on the GPU and only if USE_AMP."""
    return torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP and DEVICE == "cuda")


def train_one_epoch(model, loader, optimizer, batch_scheduler=None):
    """One pass over all training photos. Returns (average grams error, bottle accuracy or None)."""
    model.train()
    total_error, correct, count = 0.0, 0, 0
    for images, targets, bottles in loader:
        images, targets, bottles = images.to(DEVICE), targets.to(DEVICE), bottles.to(DEVICE)
        with autocast():                                         # 16-bit where it is safe
            if BOTTLES:
                preds, scores = model.forward_both(images)      # 1. FORWARD: grams and bottle scores
                preds = preds.squeeze(1).float()
                grams_loss = grams_loss_fn(preds, targets)       # 2. LOSS: grams error ...
                bottle_loss = F.cross_entropy(scores.float(), bottles)   # ... + bottle-type error
                loss = grams_loss + CLASS_WEIGHT * bottle_loss
                correct += (scores.argmax(1) == bottles).sum().item()
            else:
                preds = model(images).squeeze(1).float()
                grams_loss = loss = grams_loss_fn(preds, targets)
        optimizer.zero_grad()
        SCALER.scale(loss).backward()               # 3. BACKWARD (scaled, so small 16-bit numbers don't vanish)
        SCALER.step(optimizer)                      # 4. UPDATE
        SCALER.update()
        if batch_scheduler is not None:
            batch_scheduler.step()                  # onecycle: new learning rate after every batch
        total_error += (preds.detach() - targets).abs().sum().item()   # grams error (MAE), whatever the loss
        count += len(images)
    return total_error / count * SCALE, (correct / count if BOTTLES else None)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    preds = []
    for images, *_ in loader:
        images = images.to(DEVICE)
        with autocast():
            p = model(images).squeeze(1).float()
            if TTA:                                 # also predict the mirror image, take the average
                p = (p + model(torch.flip(images, dims=[3])).squeeze(1).float()) / 2
        preds.append(p.cpu())
    return np.clip(torch.cat(preds).numpy() * SCALE, 0, None)   # water can't be negative


def report(name, val_df):
    true, err = val_df["water_g"].values, val_df["error_g"].values
    print(f"\n{name}: validation MAE {err.mean():.1f} g")
    for lo, hi, label in RANGES:
        inside = (true >= lo) & (true <= hi)
        print(f"  {label:10s} ({inside.sum():2d} photos): {err[inside].mean():6.1f} g")
    print(f"  below 100 g ({(true < 100).sum():2d} photos): {err[true < 100].mean():6.1f} g")
    print(f"  within +/-25 / 50 / 100 g: {(err <= 25).mean() * 100:.1f} % / "
          f"{(err <= 50).mean() * 100:.1f} % / {(err <= 100).mean() * 100:.1f} %")
    print("\nEvery photo (sorted by true weight):")
    for r in val_df.sort_values("water_g").itertuples():
        print(f"  {r.filename:>8s} {r.water_g:6d} {r.pred_g:7.0f} {r.error_g:7.0f}")


def plot_learning_curve(history, baseline, best_epoch):
    plt.figure(figsize=(8, 4))
    plt.plot(history["epoch"], history["train_mae"], label=f"train MAE ({' + '.join(DATA_SOURCES)})")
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


def log_experiment(row):
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = ""
    row["git_commit"] = commit
    log_path = RESULTS_DIR / "experiments.csv"
    pd.DataFrame([row]).to_csv(log_path, mode="a", header=not log_path.exists(), index=False)


def main():
    if (MODELS_DIR / f"{RUN_NAME}.pt").exists():
        print(f"STOP: models/{RUN_NAME}.pt already exists. Change RUN_NAME and run again.")
        return
    set_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # ---------- Data ----------
    train_df = load_training_photos()
    print(f"Data sources: {' + '.join(DATA_SOURCES)} -> " +
          ", ".join(f"{s}: {n} photos" for s, n in train_df["source"].value_counts().items()))
    val_df = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])
    val_df["image_dir"] = str(VAL_CROP_DIR)

    workers = dict(num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0, pin_memory=True)
    train_loader = DataLoader(CropDataset(train_df, train_transform), batch_size=BATCH_SIZE,
                              shuffle=True, generator=torch.Generator().manual_seed(SEED), **workers)
    val_loader = DataLoader(CropDataset(val_df, eval_transform), batch_size=BATCH_SIZE,
                            shuffle=False, **workers)

    baseline = np.abs(val_df["water_g"] - train_df["water_g"].mean()).mean()
    print(f"Device: {DEVICE}")
    print(f"Train photos: {len(train_df)} ({len(train_loader)} batches), validation photos: {len(val_df)}")
    print(f"Baseline (always guess {train_df['water_g'].mean():.0f} g): validation MAE = {baseline:.1f} g")

    # ---------- Model + optimiser ----------
    model = build_model(MODEL_NAME, HEAD_SIZES, DROPOUT, bands=BANDS, classes=len(BOTTLES),
                        design=DESIGN).to(DEVICE)
    save_model_info(RUN_NAME, MODEL_NAME, HEAD_SIZES, DROPOUT, BANDS, len(BOTTLES), DESIGN)
    if INIT_FROM:
        model.load_state_dict(torch.load(MODELS_DIR / f"{INIT_FROM}.pt", map_location=DEVICE))
        print(f"Continuing from models/{INIT_FROM}.pt")
    print(f"Pooling: {f'{BANDS} horizontal bands' if BANDS else 'global'}")
    print(f"Head: {model.fc}")
    print(f"Bottle-type output: {BOTTLES} (weight {CLASS_WEIGHT})" if BOTTLES else "Bottle-type output: none")
    print(f"Design: {DESIGN} | loss: {LOSS} | lr schedule: {LR_SCHEDULE} | validation flip TTA: {TTA} | "
          f"mixed precision: {USE_AMP and DEVICE == 'cuda'}")
    batch_scheduler = scheduler = None
    if LR_SCHEDULE == "onecycle":
        # two learning rates: small for the pretrained backbone, bigger for the new layers
        backbone = list(model.backbone.parameters())
        ids = {id(q) for q in backbone}
        head = [q for q in model.parameters() if id(q) not in ids]
        optimizer = torch.optim.AdamW([{"params": backbone, "lr": MAX_LR_BACKBONE},
                                       {"params": head, "lr": MAX_LR_HEAD}], weight_decay=WEIGHT_DECAY)
        batch_scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=[MAX_LR_BACKBONE, MAX_LR_HEAD],
            total_steps=EPOCHS * len(train_loader), pct_start=0.1)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        if LR_SCHEDULE == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=MIN_LR)

    # ---------- Training loop ----------
    best_mae, best_epoch = float("inf"), 0
    best_path = MODELS_DIR / f"{RUN_NAME}.pt"
    history = {"epoch": [], "train_mae": [], "val_mae": []}
    print(f"\nTraining {EPOCHS} epochs...")
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        lr_used = optimizer.param_groups[0]["lr"]          # backbone learning rate at the start of this epoch
        train_mae, bottle_acc = train_one_epoch(model, train_loader, optimizer, batch_scheduler)
        if scheduler is not None:
            scheduler.step()                                # lower it a little for the next epoch
        val_mae = np.abs(predict(model, val_loader) - val_df["water_g"].values).mean()
        history["epoch"].append(epoch)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        note = ""
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            torch.save(model.state_dict(), best_path)
            note = "  <- best so far, saved"
        acc_text = f"bottle {bottle_acc * 100:5.1f} % | " if bottle_acc is not None else ""
        print(f"Epoch {epoch:3d}/{EPOCHS} | lr {lr_used:.1e} | train MAE {train_mae:6.1f} g | {acc_text}"
              f"val MAE {val_mae:6.1f} g | {time.time() - start:3.0f} s{note}")
        # save the curve every epoch, so it survives an interrupted run
        pd.DataFrame(history).to_csv(RESULTS_DIR / f"step4_history_{RUN_NAME}.csv", index=False)

    # ---------- Results with the best weights ----------
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    val_df["pred_g"] = predict(model, val_loader)
    val_df["error_g"] = (val_df["pred_g"] - val_df["water_g"]).abs()
    out = val_df.drop(columns="image_dir")
    out.to_csv(RESULTS_DIR / f"step4_val_predictions_{RUN_NAME}.csv", index=False)
    out.to_csv(RESULTS_DIR / f"step5_validation_{RUN_NAME}.csv", index=False)   # for compare_runs.py

    print(f"\nBaseline: validation MAE {baseline:.1f} g")
    last10 = np.mean(history["val_mae"][-10:])
    print(f"Average validation MAE of the last 10 epochs: {last10:.1f} g (honest estimate)")
    report(f"BEST epoch {best_epoch}", val_df)

    plot_learning_curve(history, baseline, best_epoch)
    log_experiment({
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": RUN_NAME,
        "model": MODEL_NAME + " (crops)", "setup": f"train=all {'+'.join(DATA_SOURCES)}, val=professor",
        "image_size": f"{IMG_HEIGHT}x{IMG_WIDTH}", "bands": BANDS, "head": str(HEAD_SIZES), "dropout": DROPOUT,
        "epochs": EPOCHS, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "lr_schedule": LR_SCHEDULE if LR_SCHEDULE != "onecycle" else f"onecycle {MAX_LR_BACKBONE}/{MAX_LR_HEAD}",
        "design": DESIGN, "loss": LOSS, "tta": TTA, "init_from": INIT_FROM or "", "amp": USE_AMP,
        "augmentation": "flip, rot 8, affine t0.05/0.08 s0.75-1.05, perspective 0.2 p0.3, jitter b0.5 c0.5",
        "bottle_output": f"{len(BOTTLES)} classes, weight {CLASS_WEIGHT}" if BOTTLES else "none",
        "train_photos": len(train_df), "val_photos": len(val_df),
        "baseline_mae": round(baseline, 1), "best_epoch": best_epoch,
        "val_mae_best": round(best_mae, 1), "val_mae_last10": round(last10, 1),
    })
    print(f"\nModel saved : {best_path}")
    print(f"Results     : results/step5_validation_{RUN_NAME}.csv (compare_runs.py reads it)")


if __name__ == "__main__":
    main()
