"""
Step 7: Find the bottle in every photo with YOLO and save a crop, for ALL datasets.

  1. Every photo in labels_all.csv (all datasets in config.DATASETS):
     open the ORIGINAL (up to 2048 px), find the bottle, crop it (margin + 3:4 shape),
     save 384 x 512 in that dataset's crop_dir
  2. Duplicate check: is the photo (or a near-copy) one of the professor's 40 validation photos?
     (64-bit image fingerprint; such photos must never be used for training)
  3. The professor's 40 validation photos -> VAL_CROP_DIR
  4. Logs: results/step7_crop_log.csv (all datasets) and results/step7_crop_log_val.csv
  5. Previews: lowest-confidence crops (check these!) and all validation crops

Photos that already have a crop AND a log entry are skipped, so a new dataset only
costs the time for its own photos. Delete a crop (or the log) to make it again.

Run from the project folder:
    python src/step7_make_crops.py
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import ALL_LABELS_CSV, DATASETS, RESULTS_DIR, VAL_CROP_DIR, VAL_DIR
from crop import crop_photo, load_full

LOG_PATH = RESULTS_DIR / "step7_crop_log.csv"
VAL_LOG_PATH = RESULTS_DIR / "step7_crop_log_val.csv"
LOG_COLUMNS = ["source", "filename", "confidence", "fallback", "duplicate_of"]
SAME_PHOTO_BITS = 10      # fingerprints differing in <= 10 of 64 bits = same / near-same photo


def fingerprint(img):
    """64-bit difference hash: 9x8 grey image, is each pixel brighter than its right neighbour?"""
    small = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).flatten()


def load_log(path, columns):
    # keep_default_na=False: empty cells stay "" (text), not NaN (number)
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=columns)


def still_valid(log, crop_dir_of):
    """Log rows whose crop file still exists (only those are skipped)."""
    keep = np.array([(crop_dir_of(r) / r.filename).exists() for r in log.itertuples()], dtype=bool)
    return log.loc[keep] if len(log) else log


def crop_and_save(img, out):
    crop, conf, fallback, _ = crop_photo(img)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out, quality=92)
    return round(conf, 3), bool(fallback)


def crop_training_photos(val_names, val_prints):
    labels = pd.read_csv(ALL_LABELS_CSV)
    crop_dir = lambda r: DATASETS[r.source]["crop_dir"]
    log = still_valid(load_log(LOG_PATH, LOG_COLUMNS)[LOG_COLUMNS], crop_dir)
    log["duplicate_of"] = log["duplicate_of"].fillna("")
    log = log.merge(labels[["source", "filename"]], on=["source", "filename"])   # drop removed photos
    done = set(zip(log["source"], log["filename"]))
    todo = [r for r in labels.itertuples() if (r.source, r.filename) not in done]
    print(f"Training photos: {len(labels)}, already cropped: {len(log)}, to crop now: {len(todo)}")

    rows = []
    for r in tqdm(todo, desc="Crop + duplicate check"):
        img = load_full(DATASETS[r.source]["photo_dir"] / r.filename)
        bits = (val_prints() != fingerprint(img)).sum(axis=1)   # differing bits to each validation photo
        k = int(bits.argmin())
        conf, fallback = crop_and_save(img, crop_dir(r) / r.filename)
        rows.append({"source": r.source, "filename": r.filename, "confidence": conf, "fallback": fallback,
                     "duplicate_of": val_names[k] if bits[k] <= SAME_PHOTO_BITS else ""})
    log = pd.concat([log, pd.DataFrame(rows, columns=LOG_COLUMNS)], ignore_index=True)
    log = log.merge(labels, on=["source", "filename"])
    log["fallback"] = log["fallback"].astype(bool)
    log.to_csv(LOG_PATH, index=False)
    return log


def crop_validation_photos(val):
    cols = ["filename", "confidence", "fallback"]
    log = still_valid(load_log(VAL_LOG_PATH, cols)[cols], lambda r: VAL_CROP_DIR)
    log = log[log["filename"].isin(val["filename"])]
    todo = val[~val["filename"].isin(log["filename"])]
    print(f"Validation photos: {len(val)}, already cropped: {len(log)}, to crop now: {len(todo)}")
    rows = []
    for f in tqdm(todo["filename"], desc="Validation"):
        conf, fallback = crop_and_save(load_full(VAL_DIR / f), VAL_CROP_DIR / f)
        rows.append({"filename": f, "confidence": conf, "fallback": fallback})
    log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True).merge(val, on="filename")
    log["fallback"] = log["fallback"].astype(bool)
    log.to_csv(VAL_LOG_PATH, index=False)
    return log


def summary(log, name):
    low = (log["confidence"] < 0.5) & ~log["fallback"]
    line = (f"  {name:10s} {len(log):5d} photos | found {(~log['fallback']).sum():5d} | "
            f"low conf (<0.5) {low.sum():4d} | NOT found {log['fallback'].sum():3d} | "
            f"median conf {log['confidence'].median():.2f}")
    if "duplicate_of" in log:
        line += f" | copies of validation photos {(log['duplicate_of'].fillna('') != '').sum()}"
    print(line)


def preview(items, title, filename, cols=6):
    """items: list of (image path, caption)."""
    if not items:
        return
    n_rows = (len(items) + cols - 1) // cols
    plt.figure(figsize=(cols * 2.4, n_rows * 3.6))
    for k, (path, caption) in enumerate(items, start=1):
        plt.subplot(n_rows, cols, k)
        plt.imshow(Image.open(path))
        plt.title(caption, fontsize=9)
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=100)
    plt.close()
    print(f"Preview saved: results/{filename}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    start = time.time()
    val = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])

    prints = []                       # validation fingerprints, computed only if something is cropped
    def val_prints():
        if not prints:
            prints.append(np.stack([fingerprint(load_full(VAL_DIR / f, max_size=256)) for f in val["filename"]]))
        return prints[0]

    log = crop_training_photos(list(val["filename"]), val_prints)
    val_log = crop_validation_photos(val)
    print(f"\nTime: {time.time() - start:.0f} s\n")
    for source, g in log.groupby("source"):
        summary(g, source)
    summary(val_log, "validation")

    dups = log[log["duplicate_of"].fillna("") != ""]
    for r in dups.itertuples():
        print(f"  COPY? {r.source}: {r.filename} ~ validation {r.duplicate_of}  (left out of training)")

    worst = log.sort_values("confidence").head(12)
    preview([(DATASETS[r.source]["crop_dir"] / r.filename,
              f"{r.source} {r.bottle_id} {r.water_g} g | conf {r.confidence:.2f}" + (" | NOT FOUND" if r.fallback else ""))
             for r in worst.itertuples()],
            "Training photos: 12 lowest confidence (check these!)", "step7_crops_lowest.png")
    preview([(VAL_CROP_DIR / r.filename, f"{r.water_g} g | conf {r.confidence:.2f}") for r in val_log.itertuples()],
            "Validation: all 40 crops", "step7_crops_val.png", cols=8)


if __name__ == "__main__":
    main()
