r"""
Step 9: Prepare the second dataset (another person's photos) like our own.

  1. Labels: G:\photos\<bottle>\<N>ml\photo.jpg -> labels_other.csv
     (bottle folder -> A/B/C/D, N ml -> N g, split by level like make_labels.py)
  2. Duplicate check: is any of the professor's 40 validation photos
     (or a near-copy) inside this dataset? Uses a 64-bit image fingerprint.
  3. Crops: same YOLO cropping as step 7 -> OTHER_CROP_DIR

The original photos are only read, never changed.

Run from the project folder:
    python src/step9_prepare_other.py
"""
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from config import OTHER_CROP_DIR, OTHER_DIR, OTHER_LABELS_CSV, RESULTS_DIR, VAL_DIR
from crop import crop_photo, load_full
from make_labels import assign_split

BOTTLE_MAP = {
    "labertaler_pet_1000ml": "A",
    "kondrauer_700ml": "B",
    "fachingen_750ml": "C",
    "labertaler_glass_500ml": "D",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SAME_PHOTO_BITS = 10      # fingerprints differing in <= 10 of 64 bits = same / near-same photo


# ---------- 1. Labels ----------
def parse_ml(folder_name):
    """'25ml' -> 25, '1000 ml' -> 1000, anything else -> None."""
    match = re.fullmatch(r"(\d+)\s*ml", folder_name.strip(), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def collect_labels():
    rows, problems = [], []
    for bottle_dir in sorted(p for p in OTHER_DIR.iterdir() if p.is_dir()):
        bottle_id = BOTTLE_MAP.get(bottle_dir.name.lower())
        if bottle_id is None:
            problems.append(f"Unknown bottle folder skipped: {bottle_dir.name}")
            continue
        for level_dir in sorted(p for p in bottle_dir.iterdir() if p.is_dir()):
            ml = parse_ml(level_dir.name)
            if ml is None:
                problems.append(f"Skipped folder (name is not like 250ml): {level_dir}")
                continue
            files = [p for p in level_dir.iterdir() if p.is_file()]
            images = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
            others = [p for p in files if p.suffix.lower() not in IMAGE_EXTENSIONS]
            if others:
                problems.append(f"{len(others)} non-image file(s) ignored in {level_dir} (e.g. {others[0].name})")
            if not images:
                problems.append(f"No photos in {level_dir}")
            for img in sorted(images):
                rows.append({"filename": img.relative_to(OTHER_DIR).as_posix(),
                             "bottle_id": bottle_id, "water_g": ml})   # 1 ml of water = 1 g
    return pd.DataFrame(rows), problems


# ---------- 2. Duplicate check ----------
def fingerprint(img):
    """64-bit difference hash: 9x8 grey image, is each pixel brighter than its right neighbour?"""
    small = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    return (small[:, 1:] > small[:, :-1]).flatten()


def main():
    OTHER_LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    start = time.time()

    # ---------- 1. Labels ----------
    df, problems = collect_labels()
    if df.empty:
        print(f"No photos found in {OTHER_DIR}. Check OTHER_DIR in config.py.")
        return
    df = assign_split(df)
    df["source"] = "other"
    df.to_csv(OTHER_LABELS_CSV, index=False)
    print(f"Saved {len(df)} rows to {OTHER_LABELS_CSV}")
    print(f"Train photos: {(df['split'] == 'train').sum()}, test photos: {(df['split'] == 'test').sum()}")
    if problems:
        print(f"\nWarnings ({len(problems)}):")
        for p in problems:
            print("  -", p)
    print("\nPer bottle:")
    for b, g in df.groupby("bottle_id"):
        levels = sorted(g["water_g"].unique())
        print(f"  {b}: {len(g)} photos, {len(levels)} levels: {levels}")

    # ---------- 2. Duplicate check against the professor's 40 photos ----------
    val = pd.read_csv(VAL_DIR / "labels.txt", sep=r"\s+", header=None, names=["filename", "water_g"])
    val_prints = np.stack([fingerprint(load_full(VAL_DIR / f, max_size=256)) for f in val["filename"]])

    # ---------- 3. Crops (the same pass also fingerprints every photo) ----------
    rows, matches = [], []
    for r in tqdm(df.itertuples(), total=len(df), desc="Fingerprint + crop"):
        img = load_full(OTHER_DIR / r.filename)
        bits = (val_prints != fingerprint(img)).sum(axis=1)       # differing bits to each validation photo
        k = int(bits.argmin())
        if bits[k] <= SAME_PHOTO_BITS:
            matches.append({"other_photo": r.filename, "validation_photo": val["filename"][k],
                            "differing_bits": int(bits[k])})
        crop, conf, fallback, _ = crop_photo(img)
        out = OTHER_CROP_DIR / r.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        crop.save(out, quality=92)
        rows.append({"filename": r.filename, "confidence": round(conf, 3), "fallback": fallback})

    log = pd.DataFrame(rows).merge(df, on="filename")
    log.to_csv(RESULTS_DIR / "step9_crop_log_other.csv", index=False)
    pd.DataFrame(matches, columns=["other_photo", "validation_photo", "differing_bits"]).to_csv(
        RESULTS_DIR / "step9_validation_duplicates.csv", index=False)

    print(f"\nTime: {time.time() - start:.0f} s")
    print(f"\nDuplicate check: {len(matches)} photo(s) look like professor's validation photos")
    for m in matches[:20]:
        print(f"  {m['other_photo']}  ~  {m['validation_photo']}  ({m['differing_bits']} bits differ)")
    if matches:
        print("  -> CHECK these by eye (results/step9_validation_duplicates.png). Real copies must be removed!")
    print(f"\nCrops: {len(log)} photos, bottle not found (fallback): {log['fallback'].sum()}, "
          f"median confidence {log['confidence'].median():.2f}")

    # ---------- Previews ----------
    if matches:
        n = min(len(matches), 8)
        plt.figure(figsize=(n * 2.5, 6))
        for k, m in enumerate(matches[:n]):
            plt.subplot(2, n, k + 1)
            plt.imshow(load_full(OTHER_DIR / m["other_photo"], max_size=400))
            plt.title("theirs", fontsize=9)
            plt.axis("off")
            plt.subplot(2, n, n + k + 1)
            plt.imshow(load_full(VAL_DIR / m["validation_photo"], max_size=400))
            plt.title(f"validation {m['validation_photo']}", fontsize=9)
            plt.axis("off")
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "step9_validation_duplicates.png", dpi=100)
        plt.close()

    sample = log.groupby("bottle_id").sample(3, random_state=7)
    plt.figure(figsize=(14, 8))
    for k, r in enumerate(sample.itertuples(), start=1):
        plt.subplot(2, 6, k)
        plt.imshow(Image.open(OTHER_CROP_DIR / r.filename))
        plt.title(f"{r.bottle_id} {r.water_g} g | conf {r.confidence:.2f}", fontsize=9)
        plt.axis("off")
    plt.suptitle("Other dataset: random crops")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "step9_crops_other.png", dpi=100)
    plt.close()
    print("Previews: results/step9_crops_other.png" + (", step9_validation_duplicates.png" if matches else ""))


if __name__ == "__main__":
    main()
