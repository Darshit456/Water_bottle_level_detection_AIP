r"""
make_labels.py
Reads the photo folders of EVERY dataset in config.DATASETS and writes one label file.

Each dataset has the same structure, only the names differ:
    <photo_dir>\<bottle folder>\<level folder>\photo.jpg
      ours : Bottle_A\0012gm\photo.jpg
      other: kondrauer_700ml\25ml\photo.jpg
The bottle folder is translated with the dataset's "bottle_names" (-> A, B, C, D),
the level folder must be a number followed by the dataset's "unit" (gm or ml; 1 ml water = 1 g).

Output: ALL_LABELS_CSV with the columns
    filename   path relative to the dataset's photo_dir
    bottle_id  A, B, C or D
    water_g    grams of water
    source     which dataset (key in config.DATASETS)

Run from the project folder:
    python src/make_labels.py
"""
import re

import pandas as pd

from config import ALL_LABELS_CSV, DATASETS

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_PHOTOS_PER_LEVEL = 3      # warn if a level has fewer photos than this


def parse_level(folder_name, unit):
    """'0012gm' -> 12 (unit 'gm'), '25ml' / '25 ml' -> 25 (unit 'ml'); anything else -> None."""
    match = re.fullmatch(rf"(\d+)\s*{unit}", folder_name.strip(), flags=re.IGNORECASE)
    return int(match.group(1)) if match else None


def collect(source, ds):
    """One row per photo of one dataset, plus a list of warnings."""
    rows, problems = [], []
    names = {k.lower(): v for k, v in ds["bottle_names"].items()}   # ignore upper/lower case
    if not ds["photo_dir"].exists():
        return rows, [f"Photo folder not found: {ds['photo_dir']}"]

    for bottle_dir in sorted(p for p in ds["photo_dir"].iterdir() if p.is_dir()):
        bottle_id = names.get(bottle_dir.name.lower())
        if bottle_id is None:
            problems.append(f"Unknown bottle folder skipped: {bottle_dir.name}")
            continue
        for level_dir in sorted(p for p in bottle_dir.iterdir() if p.is_dir()):
            grams = parse_level(level_dir.name, ds["unit"])
            if grams is None:
                problems.append(f"Skipped folder (not like 25{ds['unit']}): {level_dir}")
                continue
            files = [p for p in level_dir.iterdir() if p.is_file()]
            images = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
            others = [p for p in files if p.suffix.lower() not in IMAGE_EXTENSIONS]
            if others:
                problems.append(f"{len(others)} non-image file(s) ignored in {level_dir} "
                                f"(e.g. {others[0].name})")
            if len(images) < MIN_PHOTOS_PER_LEVEL:
                problems.append(f"Only {len(images)} photo(s) in {level_dir}")
            for img in sorted(images):
                rows.append({"filename": img.relative_to(ds["photo_dir"]).as_posix(),
                             "bottle_id": bottle_id, "water_g": grams, "source": source})
    return rows, problems


def main():
    all_rows = []
    for source, ds in DATASETS.items():
        rows, problems = collect(source, ds)
        all_rows += rows
        print(f"\n{source}: {len(rows)} photos from {ds['photo_dir']}")
        for p in problems:
            print("  warning:", p)

    df = pd.DataFrame(all_rows, columns=["filename", "bottle_id", "water_g", "source"])
    if df.empty:
        print("\nNo photos found. Check the paths in config.DATASETS.")
        return
    ALL_LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ALL_LABELS_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {ALL_LABELS_CSV}")

    print("\nPer dataset and bottle:")
    for (source, bottle_id), g in df.groupby(["source", "bottle_id"]):
        levels = sorted(g["water_g"].unique())
        print(f"  {source:6s} {bottle_id}: {len(g):4d} photos, {len(levels):2d} levels "
              f"({levels[0]}-{levels[-1]} g)")


if __name__ == "__main__":
    main()
