"""
Step 7: Find the bottle in every photo with YOLO and save a crop.

  1. For every photo in labels.csv: open the ORIGINAL (up to 2048 px),
     find the bottle, crop it (margin + 3:4 shape), save 384 x 512 in CROP_DIR
  2. The same for the professor's 40 validation photos -> VAL_CROP_DIR
  3. Logs: results/step7_crop_log_train.csv / _val.csv (confidence, fallback)
  4. Previews: random crops, validation crops, and all fallbacks (if any)

Run from the project folder:
    python src/step7_make_crops.py
"""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import CROP_DIR, DATA_DIR, LABELS_CSV, RESULTS_DIR, VAL_CROP_DIR, VAL_DIR
from crop import crop_photo, load_full


def make_crops(filenames, src_dir, dst_dir, desc):
    """Crop every photo; returns a log table (filename, confidence, fallback)."""
    rows = []
    for f in tqdm(filenames, desc=desc):
        img = load_full(src_dir / f)
        crop, conf, fallback, box = crop_photo(img)
        out = dst_dir / f
        out.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out, quality=92)
        rel = [round(v / s, 4) for v, s in zip(box, (img.width, img.height) * 2)] if box else [None] * 4
        rows.append({"filename": f, "confidence": round(conf, 3), "fallback": fallback,
                     "x1": rel[0], "y1": rel[1], "x2": rel[2], "y2": rel[3]})
    return pd.DataFrame(rows)


def summary(log, name):
    low = (log["confidence"] < 0.5) & ~log["fallback"]
    print(f"\n{name}: {len(log)} photos")
    print(f"  bottle found         : {(~log['fallback']).sum()}")
    print(f"  low confidence (<0.5): {low.sum()}   <- check these in the previews")
    print(f"  NOT found (fallback) : {log['fallback'].sum()}   <- whole photo used")
    print(f"  median confidence    : {log['confidence'].median():.2f}")


def preview(rows, crop_dir, title, filename, cols=6):
    """rows: list of (relative filename, caption)."""
    if not rows:
        return
    n_rows = (len(rows) + cols - 1) // cols
    plt.figure(figsize=(cols * 2.4, n_rows * 3.6))
    for k, (f, caption) in enumerate(rows, start=1):
        plt.subplot(n_rows, cols, k)
        plt.imshow(Image.open(crop_dir / f))
        plt.title(caption, fontsize=9)
        plt.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=100)
    plt.close()
    print(f"Preview saved: results/{filename}")


def preview_boxes(rows, src_dir, title, filename, cols=6):
    """Show the FULL photo with YOLO's box, to see what was detected."""
    if len(rows) == 0:
        return
    n_rows = (len(rows) + cols - 1) // cols
    plt.figure(figsize=(cols * 2.6, n_rows * 3.6))
    for k, r in enumerate(rows.itertuples(), start=1):
        ax = plt.subplot(n_rows, cols, k)
        img = load_full(src_dir / r.filename, max_size=512)
        ax.imshow(img)
        if not r.fallback:
            W, H = img.size
            ax.add_patch(patches.Rectangle((r.x1 * W, r.y1 * H), (r.x2 - r.x1) * W, (r.y2 - r.y1) * H,
                                           fill=False, edgecolor="red", linewidth=2))
        ax.set_title(f"conf {r.confidence:.2f}" + (" FALLBACK" if r.fallback else ""), fontsize=9)
        ax.axis("off")
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / filename, dpi=100)
    plt.close()
    print(f"Preview saved: results/{filename}")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    start = time.time()

    # ---------- 1. Our photos ----------
    df = pd.read_csv(LABELS_CSV)
    train_log = make_crops(df["filename"], DATA_DIR, CROP_DIR, "Our photos")
    train_log = train_log.merge(df, on="filename")
    train_log.to_csv(RESULTS_DIR / "step7_crop_log_train.csv", index=False)

    # ---------- 2. Professor's validation photos ----------
    val = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])
    val_log = make_crops(val["filename"], VAL_DIR, VAL_CROP_DIR, "Validation")
    val_log = val_log.merge(val, on="filename")
    val_log.to_csv(RESULTS_DIR / "step7_crop_log_val.csv", index=False)

    print(f"\nTime: {time.time() - start:.0f} s")
    summary(train_log, "Our photos")
    summary(val_log, "Validation photos")

    # ---------- 3. Previews ----------
    sample = train_log.groupby("bottle_id").sample(3, random_state=7)
    preview([(r.filename, f"{r.bottle_id} {r.water_g} g | conf {r.confidence:.2f}")
             for r in sample.itertuples()],
            CROP_DIR, "Our photos: random crops", "step7_crops_train.png")

    preview([(r.filename, f"{r.water_g} g | conf {r.confidence:.2f}")
             for r in val_log.itertuples()],
            VAL_CROP_DIR, "Validation: all 40 crops", "step7_crops_val.png", cols=8)

    worst = train_log.sort_values("confidence").head(12)
    preview([(r.filename, f"{r.bottle_id} {r.water_g} g | conf {r.confidence:.2f}"
              + (" | FALLBACK" if r.fallback else ""))
             for r in worst.itertuples()],
            CROP_DIR, "Our photos: 12 lowest confidence (check these!)", "step7_crops_lowest.png")
    preview_boxes(worst, DATA_DIR, "Our photos: YOLO box on the full photo (12 lowest confidence)",
                  "step7_boxes_lowest.png")
    preview_boxes(val_log.sort_values("confidence").head(12), VAL_DIR,
                  "Validation: YOLO box on the full photo (12 lowest confidence)", "step7_boxes_val.png")


if __name__ == "__main__":
    main()