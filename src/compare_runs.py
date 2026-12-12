"""
compare_runs.py
Compare all evaluated models on the professor's validation set (same 40 photos for every run).

Reads every results/step5_validation_<run>.csv and shows for each run:
  - MAE: overall, by range, near-empty (< 100 g) vs rest
  - tolerance accuracy: share of photos within +-25 / 50 / 100 g
  - "is it still guessing?" checks:
      R2          1 = perfect, 0 = no better than always guessing the average
      correlation 1 = predictions follow the truth perfectly, 0 = no relation
      slope       1 = predictions rise as fast as the truth, < 1 = squeezed to the middle
      intercept   what an EMPTY bottle would be predicted as (ideal: 0 g)
  - lowest / highest prediction (how much of the 0-926 g range the model uses)

Saves results/compare_runs.csv and two plots.

Run from the project folder:
    python src/compare_runs.py
"""
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import RESULTS_DIR

RANGES = [(0, 250, "0-250 g"), (251, 520, "251-520 g"), (521, 100_000, "> 520 g")]


def run_number(path):
    """'step5_validation_resnet18_v12' -> 12, so runs are sorted v1, v2, ..., v10."""
    match = re.search(r"v(\d+)", path.stem)
    return int(match.group(1)) if match else 0


def metrics(df):
    t = df["water_g"].values.astype(float)       # true grams
    p = df["pred_g"].values.astype(float)        # predicted grams
    e = np.abs(p - t)                            # errors
    row = {"MAE all": e.mean()}
    for lo, hi, name in RANGES:
        inside = (t >= lo) & (t <= hi)
        row[f"MAE {name}"] = e[inside].mean()
    row["MAE < 100 g"] = e[t < 100].mean()
    row["MAE >= 100 g"] = e[t >= 100].mean()
    for tol in (25, 50, 100):
        row[f"within {tol} g (%)"] = (e <= tol).mean() * 100
    row["R2"] = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
    row["correlation"] = np.corrcoef(t, p)[0, 1]
    slope, intercept = np.polyfit(t, p, 1)       # best straight line: p = slope * t + intercept
    row["slope"] = slope
    row["intercept (g)"] = intercept
    row["lowest pred (g)"] = p.min()
    row["highest pred (g)"] = p.max()
    return row


def main():
    files = sorted(RESULTS_DIR.glob("step5_validation_*.csv"), key=run_number)
    if not files:
        print("No results/step5_validation_*.csv found. Run step5_evaluate.py first.")
        return

    table = {}
    for f in files:
        run = f.stem.replace("step5_validation_", "")
        table[run] = metrics(pd.read_csv(f))
    table = pd.DataFrame(table)                  # rows = metrics, columns = runs

    pd.set_option("display.width", 200)
    print("Validation comparison (professor's 40 photos):\n")
    print(table.round(2).to_string())
    table.round(3).to_csv(RESULTS_DIR / "compare_runs.csv")

    print("\nHow to read it:")
    print("  MAE           lower is better; differences below ~10 g can be chance (only 40 photos)")
    print("  within X g    share of photos with an error of at most X g; higher is better")
    print("  R2            1 = perfect, 0 = as good as always guessing the average")
    print("  slope         1 = follows the truth, 0.5 = squeezes predictions to the middle")
    print("  intercept     prediction for an empty bottle; ideal 0 g")

    # ---------- Plot 1: MAE by range for every run ----------
    groups = [f"MAE {name}" for _, _, name in RANGES] + ["MAE < 100 g", "MAE all"]
    runs = list(table.columns)
    x = np.arange(len(groups))
    width = 0.8 / len(runs)
    plt.figure(figsize=(11, 5))
    for k, run in enumerate(runs):
        plt.bar(x + k * width, table.loc[groups, run], width, label=run)
    plt.xticks(x + width * (len(runs) - 1) / 2, [g.replace("MAE ", "") for g in groups])
    plt.ylabel("average error (g), lower is better")
    plt.title("Validation error by weight range")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "compare_runs_ranges.png", dpi=120)
    plt.close()

    # ---------- Plot 2: accuracy and 'guessing' checks across runs ----------
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(runs, table.loc["within 50 g (%)"], "o-", label="within 50 g")
    axes[0].plot(runs, table.loc["within 100 g (%)"], "o-", label="within 100 g")
    axes[0].set_title("Tolerance accuracy (%)")
    axes[0].legend()
    axes[1].plot(runs, table.loc["R2"], "o-")
    axes[1].axhline(0, color="gray", ls="--")
    axes[1].set_title("R2 (0 = guessing, 1 = perfect)")
    axes[2].plot(runs, table.loc["slope"], "o-")
    axes[2].axhline(1, color="gray", ls="--")
    axes[2].set_title("Slope (1 = no squeezing)")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.tick_params(axis="x", rotation=30)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "compare_runs_trends.png", dpi=120)
    plt.close()

    print("\nSaved: results/compare_runs.csv, compare_runs_ranges.png, compare_runs_trends.png")


if __name__ == "__main__":
    main()
