import os
import sys

import matplotlib
matplotlib.use("Agg")          # non-interactive backend – safe in all environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths  (resolve relative to this script so the file works from any cwd)
# ---------------------------------------------------------------------------
BASE_DIR    = Path(__file__).resolve().parent.parent
DATA_PATH   = BASE_DIR / "data" / "processed" / "IEX_COMBINED_2018_2026.csv"
RESULTS_DIR = BASE_DIR / "results"

# Column names – match what random_forest_model.py uses
TIMESTAMP_COL = "TimeStamp"
TARGET_COL    = "MCP (Rs/MWh)"


# ---------------------------------------------------------------------------
# 1.  Load & prepare data
# ---------------------------------------------------------------------------
def load_and_prepare(csv_path: Path):
    df = pd.read_csv(csv_path)

    # Parse timestamps and sort chronologically
    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    # Coerce target to numeric
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    # -----------------------------------------------------------------------
    # Feature engineering – identical set to random_forest_model.py so the
    # models are trained on exactly the same information.
    # -----------------------------------------------------------------------
    df["lag_1"]   = df[TARGET_COL].shift(1)      # previous 15-min interval
    df["lag_4"]   = df[TARGET_COL].shift(4)      # 1 hour ago
    df["lag_96"]  = df[TARGET_COL].shift(96)     # 24 hours ago
    df["lag_672"] = df[TARGET_COL].shift(672)    # 1 week ago

    df["hour"]        = df[TIMESTAMP_COL].dt.hour
    df["minute"]      = df[TIMESTAMP_COL].dt.minute
    df["day_of_week"] = df[TIMESTAMP_COL].dt.day_of_week
    df["month"]       = df[TIMESTAMP_COL].dt.month
    df["interval"]    = df["hour"] * 4 + df["minute"] // 15

    # Predict the NEXT 15-min MCP (same target as Random Forest)
    df["target_next"] = df[TARGET_COL].shift(-1)

    FEATURES = ["lag_1", "lag_4", "lag_96", "lag_672",
                "hour", "minute", "day_of_week", "month", "interval"]

    df = df.dropna(subset=FEATURES + ["target_next"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Chronological 70 / 15 / 15 split (same as Random Forest)
    # -----------------------------------------------------------------------
    n         = len(df)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)

    X = df[FEATURES]
    y = df["target_next"]
    ts = df[TIMESTAMP_COL]

    X_train, y_train = X.iloc[:train_end],  y.iloc[:train_end]
    X_val,   y_val   = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test,  y_test  = X.iloc[val_end:],    y.iloc[val_end:]
    ts_test          = ts.iloc[val_end:]

    return X_train, X_val, X_test, y_train, y_val, y_test, ts_test, FEATURES


# ---------------------------------------------------------------------------
# 2.  Metric helper
# ---------------------------------------------------------------------------
def print_metrics(label: str, y_true, y_pred):
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    print(f"\n{label}")
    print(f"  MAE      : {mae:.4f}")
    print(f"  RMSE     : {rmse:.4f}")
    print(f"  R² Score : {r2:.4f}")
    return mae, rmse, r2


# ---------------------------------------------------------------------------
# 3.  Main
# ---------------------------------------------------------------------------
def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load data ----------------------------------------------------------
    print(f"Loading data from: {DATA_PATH}")
    if not DATA_PATH.exists():
        print(f"ERROR: Data file not found at {DATA_PATH}", file=sys.stderr)
        sys.exit(1)

    X_train, X_val, X_test, y_train, y_val, y_test, ts_test, features = \
        load_and_prepare(DATA_PATH)

    print(f"\nDataset split")
    print(f"  Training   : {len(X_train):,} records")
    print(f"  Validation : {len(X_val):,} records")
    print(f"  Test       : {len(X_test):,} records")
    print(f"\nFeatures used ({len(features)}): {features}")

    # --- Build & train model ------------------------------------------------
    # StandardScaler normalises features before passing to LinearRegression,
    # making coefficients comparable and improving numerical stability.
    model = make_pipeline(StandardScaler(), LinearRegression())

    print("\nTraining Linear Regression model...")
    model.fit(X_train, y_train)

    # --- Evaluate -----------------------------------------------------------
    val_pred  = model.predict(X_val)
    test_pred = model.predict(X_test)

    print("=" * 45)
    print("=== Linear Regression Evaluation ===")
    print("=" * 45)
    print_metrics("VALIDATION RESULTS", y_val, val_pred)
    val_mae, val_rmse, val_r2 = (
        mean_absolute_error(y_val, val_pred),
        np.sqrt(mean_squared_error(y_val, val_pred)),
        r2_score(y_val, val_pred),
    )

    test_mae, test_rmse, test_r2 = print_metrics(
        "TEST RESULTS", y_test, test_pred
    )

    # --- Save predictions CSV -----------------------------------------------
    pred_df = pd.DataFrame({
        "TimeStamp"     : ts_test.values,
        "Actual MCP"    : y_test.values,
        "Predicted MCP" : test_pred,
        "Error"         : y_test.values - test_pred,
    })
    pred_csv = RESULTS_DIR / "linear_regression_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"\nPredictions saved  → {pred_csv}")

    # --- Plot actual vs predicted -------------------------------------------
    # Sample 2 000 points for a readable chart (the full test set can be huge)
    sample_n = min(2000, len(pred_df))
    sample   = pred_df.iloc[:sample_n]

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # Top panel: time-series overlay
    axes[0].plot(sample["TimeStamp"], sample["Actual MCP"],
                 label="Actual MCP", alpha=0.85, linewidth=1)
    axes[0].plot(sample["TimeStamp"], sample["Predicted MCP"],
                 label="LR Predicted", alpha=0.85, linewidth=1, linestyle="--")
    axes[0].set_title("Linear Regression – Actual vs Predicted MCP (Rs/MWh)",
                      fontsize=13)
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("MCP (Rs/MWh)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bottom panel: scatter (actual vs predicted)
    axes[1].scatter(sample["Actual MCP"], sample["Predicted MCP"],
                    alpha=0.3, s=5, color="steelblue")
    mn = min(sample["Actual MCP"].min(), sample["Predicted MCP"].min())
    mx = max(sample["Actual MCP"].max(), sample["Predicted MCP"].max())
    axes[1].plot([mn, mx], [mn, mx], "r--", label="Perfect prediction")
    axes[1].set_title(f"Scatter – Actual vs Predicted  (R² = {test_r2:.4f})",
                      fontsize=12)
    axes[1].set_xlabel("Actual MCP (Rs/MWh)")
    axes[1].set_ylabel("Predicted MCP (Rs/MWh)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = RESULTS_DIR / "linear_regression_actual_vs_predicted.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot saved         → {plot_path}")

    # --- Comparison summary (matches existing results files) ----------------
    print("\n" + "=" * 55)
    print("MODEL COMPARISON SUMMARY  (Test-set metrics)")
    print("=" * 55)
    print(f"{'Model':<22} {'MAE':>10} {'RMSE':>10} {'R²':>10}")
    print("-" * 55)

    # Try to load saved metrics from other models for comparison
    rf_csv   = RESULTS_DIR / "random_forest_predictions.csv"
    arima_csv = RESULTS_DIR / "arima_predictions.csv"

    if rf_csv.exists():
        try:
            rf_df   = pd.read_csv(rf_csv)
            # Support both column-name styles
            actual_col = "Actual MCP" if "Actual MCP" in rf_df.columns else rf_df.columns[0]
            pred_col   = "Predicted MCP" if "Predicted MCP" in rf_df.columns else rf_df.columns[1]
            rf_mae  = mean_absolute_error(rf_df[actual_col], rf_df[pred_col])
            rf_rmse = np.sqrt(mean_squared_error(rf_df[actual_col], rf_df[pred_col]))
            rf_r2   = r2_score(rf_df[actual_col], rf_df[pred_col])
            print(f"{'Random Forest':<22} {rf_mae:>10.4f} {rf_rmse:>10.4f} {rf_r2:>10.4f}")
        except Exception as e:
            print(f"{'Random Forest':<22} {'(error reading CSV)':>32}  {e}")
    else:
        print(f"{'Random Forest':<22} {'(results CSV not found)':>32}")

    if arima_csv.exists():
        try:
            ar_df    = pd.read_csv(arima_csv)
            ac_col   = "Actual MCP" if "Actual MCP" in ar_df.columns else ar_df.columns[0]
            pc_col   = "Predicted MCP" if "Predicted MCP" in ar_df.columns else ar_df.columns[1]
            ar_mae   = mean_absolute_error(ar_df[ac_col], ar_df[pc_col])
            ar_rmse  = np.sqrt(mean_squared_error(ar_df[ac_col], ar_df[pc_col]))
            ar_r2    = r2_score(ar_df[ac_col], ar_df[pc_col])
            print(f"{'ARIMA':<22} {ar_mae:>10.4f} {ar_rmse:>10.4f} {ar_r2:>10.4f}")
        except Exception as e:
            print(f"{'ARIMA':<22} {'(error reading CSV)':>32}  {e}")
    else:
        print(f"{'ARIMA':<22} {'(results CSV not found)':>32}")

    print(f"{'Linear Regression':<22} {test_mae:>10.4f} {test_rmse:>10.4f} {test_r2:>10.4f}")
    print("=" * 55)
    print("\nDone.")


if __name__ == "__main__":
    main()
