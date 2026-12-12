"""
config.py
Shared settings for all scripts. Change paths here only.
"""
from pathlib import Path

# Project folder (one level above src/)
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Folder that contains Bottle_A, Bottle_B, Bottle_C, Bottle_D
DATA_DIR = Path(r"D:\AI_Project\Bottle_dataset")
LABELS_CSV = DATA_DIR / "labels.csv"

# Smaller copies of the photos for fast training (created automatically).
# Kept OUTSIDE DATA_DIR so make_labels.py does not see it as a bottle folder.
CACHE_DIR = Path(r"D:\AI_Project\Bottle_dataset_cache")

# Professor's validation set: folder with the photos and labels.txt.
VAL_DIR = Path(r"D:\AI_Project\validation")

# Step 7: cropped bottles (created by step7_make_crops.py)
CROP_DIR = Path(r"D:\AI_Project\Bottle_dataset_crops")
VAL_CROP_DIR = Path(r"D:\AI_Project\validation_crops")

# Outputs inside the project
MODELS_DIR = PROJECT_DIR / "models"      # ignored by Git
RESULTS_DIR = PROJECT_DIR / "results"    # plots and CSVs, small, in Git

# Step 9: second dataset from another person (only read, never changed)
OTHER_DIR = Path(r"D:\photos")
OTHER_LABELS_CSV = Path(r"D:\AI_Project\other_dataset\labels_other.csv")
OTHER_CROP_DIR = Path(r"D:\AI_Project\other_dataset_crops")
