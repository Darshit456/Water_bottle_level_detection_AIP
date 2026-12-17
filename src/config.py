"""
config.py
Shared settings for all scripts. Change paths here only.
"""
from pathlib import Path

# Project folder (one level above src/)
PROJECT_DIR = Path(__file__).resolve().parent.parent

# ---------- Training datasets ----------
# Every dataset: photo folder (only read, never changed), crop folder (created by step 7),
# how its bottle folders are named, and the unit in its level folder names.
#   ours : Bottle_A/0012gm/photo.jpg
#   other: kondrauer_700ml/25ml/photo.jpg      (1 ml of water = 1 g)
# A new dataset = one more entry here; make_labels.py and step 7 handle it automatically.
DATASETS = {
    "ours": {
        "photo_dir": Path(r"D:\AI_Project\Bottle_dataset"),
        "crop_dir": Path(r"D:\AI_Project\Bottle_dataset_crops"),
        "bottle_names": {"Bottle_A": "A", "Bottle_B": "B", "Bottle_C": "C", "Bottle_D": "D"},
        "unit": "gm",
    },
    "other": {
        "photo_dir": Path(r"D:\photos"),
        "crop_dir": Path(r"D:\AI_Project\other_dataset_crops"),
        "bottle_names": {"labertaler_pet_1000ml": "A", "kondrauer_700ml": "B",
                         "fachingen_750ml": "C", "labertaler_glass_500ml": "D"},
        "unit": "ml",
    },
}

# One label file for ALL datasets (created by make_labels.py):
# columns filename, bottle_id, water_g, source
ALL_LABELS_CSV = Path(r"D:\AI_Project\labels_all.csv")

# Professor's validation set: folder with the photos and labels.txt, and its crops (step 7)
VAL_DIR = Path(r"D:\AI_Project\validation")
VAL_CROP_DIR = Path(r"D:\AI_Project\validation_crops")

# Outputs inside the project
MODELS_DIR = PROJECT_DIR / "models"      # ignored by Git
RESULTS_DIR = PROJECT_DIR / "results"    # plots and CSVs, small, in Git

# ---------- Older names, still used by some scripts ----------
# (steps 1-3, 5, 6 use our dataset only; removed once no script needs them)
DATA_DIR = DATASETS["ours"]["photo_dir"]
LABELS_CSV = DATA_DIR / "labels.csv"
CROP_DIR = DATASETS["ours"]["crop_dir"]
CACHE_DIR = Path(r"D:\AI_Project\Bottle_dataset_cache")   # small whole photos (step 1, v1-v4)
OTHER_DIR = DATASETS["other"]["photo_dir"]
OTHER_CROP_DIR = DATASETS["other"]["crop_dir"]
OTHER_LABELS_CSV = Path(r"D:\AI_Project\other_dataset\labels_other.csv")   # old step 9 file
