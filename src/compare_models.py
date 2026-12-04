"""
compare_models.py
=================
Loads saved prediction CSVs from all three models and prints a side-by-side
accuracy comparison table.  Also generates a bar chart of MAE / RMSE / R².

Run from CAPSTONE-main/ project root:
    python src/compare_models.py

Prerequisite: run each model script first so their results CSVs exist in results/.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR    = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"

MODEL_FILES = {
    "Random Forest"     : RESULTS_DIR / "random_forest_predictions.csv",
    "ARIMA"             : RESULTS_DIR / "arima_predictions.csv",
    "Linear Regression" : RESULTS_DIR / "linear_regression_predictions.csv",
}


def compute_metrics(csv_path: Path, model_name: str):
    df = pd.read_csv(csv_path)
    # Tolerate slightly different column names
    actual_col = next((c for c in df.columns if "actual" in c.lower()), df.columns[0])
    pred_col   = next((c for c in df.columns if "predict" in c.lower()), df.columns[1])

    y_true = pd.to_numeric(df[actual_col], errors="coerce").dropna()
    y_pred = pd.to_numeric(df[pred_col],   errors="coerce").loc[y_true.index]

    return {
        "Model" : model_name,
        "MAE"   : mean_absolute_error(y_true, y_pred),
        "RMSE"  : np.sqrt(mean_squared_error(y_true, y_pred)),
        "R²"    : r2_score(y_true, y_pred),
        "N"     : len(y_true),
    }


def main():
    rows = []
    missing = []
    for name, path in MODEL_FILES.items():
        if path.exists():
            try:
                rows.append(compute_metrics(path, name))
            except Exception as e:
                print(f"  [WARN] Could not load {name}: {e}")
        else:
            missing.append(name)
            print(f"  [SKIP] {name}: {path.name} not found – run the model first.")

    if not rows:
        print("\nNo results found. Run the model scripts and try again.")
        return

    summary = pd.DataFrame(rows).set_index("Model")
    print("\n" + "=" * 60)
    print("     MODEL COMPARISON  –  Test-set Metrics")
    print("=" * 60)
    print(summary[["MAE", "RMSE", "R²", "N"]].to_string(float_format="{:.4f}".format))
    print("=" * 60)

    best_mae  = summary["MAE"].idxmin()
    best_rmse = summary["RMSE"].idxmin()
    best_r2   = summary["R²"].idxmax()
    print(f"\n  Best MAE  : {best_mae}  ({summary.loc[best_mae, 'MAE']:.4f})")
    print(f"  Best RMSE : {best_rmse}  ({summary.loc[best_rmse, 'RMSE']:.4f})")
    print(f"  Best R²   : {best_r2}  ({summary.loc[best_r2, 'R²']:.4f})")

    # ---- Bar chart ---------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(summary)]
    models = summary.index.tolist()
    x = np.arange(len(models))

    for ax, metric in zip(axes, ["MAE", "RMSE", "R²"]):
        vals = summary[metric].values
        bars = ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right", fontsize=9)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Model Comparison – MAE / RMSE / R² (Test Set)", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    out = RESULTS_DIR / "model_comparison.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Comparison chart saved → {out}")


if __name__ == "__main__":
    main()
