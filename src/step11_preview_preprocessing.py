"""
Step 11: Look at different preprocessing methods BEFORE training with them.

For 8 of the professor's cropped photos (the 6 worst and 2 best predictions of PICK_FROM_RUN),
shows side by side:
  original | grayscale | CLAHE | horizontal edges (Sobel-y) | adaptive threshold | Canny | 3 views

Look for: which column makes the WATERLINE clearest, and which makes an EMPTY bottle
look clearly empty (no strong horizontal line in the middle of the bottle).
Nothing is trained or changed.

Run from the project folder:
    python src/step11_preview_preprocessing.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config import RESULTS_DIR, VAL_CROP_DIR, VAL_DIR
from preprocess import adaptive_threshold, canny, clahe, horizontal_edges, three_views, to_gray

PICK_FROM_RUN = "resnet18_v6"      # choose hard photos from this model's step 5 results
N_WORST, N_BEST = 6, 2


def pick_photos():
    csv = RESULTS_DIR / f"step5_validation_{PICK_FROM_RUN}.csv"
    if csv.exists():
        df = pd.read_csv(csv).sort_values("error_g")
        rows = pd.concat([df.tail(N_WORST).iloc[::-1], df.head(N_BEST)])
        return [(r.filename, f"true {r.water_g} g\n{PICK_FROM_RUN}: {r.pred_g:.0f} g") for r in rows.itertuples()]
    val = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])
    return [(r.filename, f"true {r.water_g} g") for r in val.head(N_WORST + N_BEST).itertuples()]


def main():
    photos = pick_photos()
    columns = ["original", "grayscale", "CLAHE", "horizontal edges\n(Sobel-y)",
               "adaptive\nthreshold", "Canny", "3 views\n(gray, CLAHE, edges)"]
    fig, axes = plt.subplots(len(photos), len(columns), figsize=(len(columns) * 2.2, len(photos) * 3.0))
    for i, (filename, caption) in enumerate(photos):
        img = Image.open(VAL_CROP_DIR / filename).convert("RGB")
        rgb = np.asarray(img)
        gray = to_gray(rgb)
        views = [rgb, gray, clahe(gray), horizontal_edges(gray),
                 adaptive_threshold(gray), canny(gray), np.asarray(three_views(img))]
        for j, view in enumerate(views):
            ax = axes[i, j]
            ax.imshow(view, cmap=None if view.ndim == 3 else "gray")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(columns[j], fontsize=10)
        axes[i, 0].set_ylabel(caption, fontsize=9)
    plt.suptitle("Preprocessing preview: which view shows the waterline best?", fontsize=13)
    plt.tight_layout()
    out = RESULTS_DIR / "step11_preprocessing_preview.png"
    plt.savefig(out, dpi=90)
    plt.close()
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
