# ============================================================
# KNN REGRESSION - ELECTRICITY PRICE PREDICTION
# Dataset: IEX_COMBINED_2018_2026.csv | Target: MCP 
# ============================================================

import os
import warnings
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "Dataset", "IEX_COMBINED_2018_2026.csv")
RESULTS_PATH = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_PATH, exist_ok=True)


def save_plot(filename, title, xlabel="", ylabel=""):
    plt.title(title)
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_PATH, filename))
    plt.show()


# Load & preprocess data
df = pd.read_csv(DATA_PATH)
df["TimeStamp"] = pd.to_datetime(df["TimeStamp"], errors="coerce")
df = (
    df.dropna(subset=["TimeStamp"])
    .drop_duplicates()
    .sort_values("TimeStamp")
    .dropna()
    .reset_index(drop=True)
)

# Feature engineering (time + lag features)
df["Hour"] = df["TimeStamp"].dt.hour
df["Month"] = df["TimeStamp"].dt.month
df["DayOfWeek"] = df["TimeStamp"].dt.dayofweek
df["Hour_Sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
df["Hour_Cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
df["Month_Sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["Month_Cos"] = np.cos(2 * np.pi * df["Month"] / 12)

lag_steps = [1, 4, 96, 672]  # 15-min, 1-hour, 24-hour (1-day), and 7-day (1-week) lags
lag_features = []
for lag in lag_steps:
    col = f"MCP_Lag_{lag}"
    df[col] = df["MCP (Rs/MWh)"].shift(lag)
    lag_features.append(col)

# Target: MCP value of the next 15-minute interval
df["Target_MCP"] = df["MCP (Rs/MWh)"].shift(-1)

df = df.dropna().reset_index(drop=True)

# EDA plots (distribution & boxplots)
plt.figure(figsize=(10, 5))
sns.histplot(df["MCP (Rs/MWh)"], bins=50, kde=True)
save_plot("mcp_distribution.png", "Distribution of Market Clearing Price", "MCP (Rs/MWh)", "Frequency")

plt.figure(figsize=(10, 4))
sns.boxplot(x=df["MCP (Rs/MWh)"], color="#4C72B0")
save_plot("mcp_boxplot.png", "Boxplot of Market Clearing Price (Outlier Detection)", "MCP (Rs/MWh)")

plt.figure(figsize=(14, 6))
sns.boxplot(x="Hour", y="MCP (Rs/MWh)", data=df, hue="Hour", palette="coolwarm", legend=False)
save_plot("hourly_mcp_boxplot.png", "Hourly Variation of Market Clearing Price (MCP)", "Hour of Day (0-23)", "MCP (Rs/MWh)")

volume_features = ["Purchase Bid (MW)", "Sell Bid (MW)", "MCV (MW)", "Final Scheduled Volume (MW)"]
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[volume_features], palette="Set2")
plt.xticks(rotation=15)
save_plot("features_boxplot.png", "Boxplot of Market Volume Features", ylabel="Volume (MW)")

# Features, target & chronological split
features = volume_features + ["MCP (Rs/MWh)"] + lag_features + ["Hour_Sin", "Hour_Cos", "Month_Sin", "Month_Cos", "DayOfWeek"]
X = df[features]
y = df["Target_MCP"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, shuffle=False)

# Train KNN model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsRegressor(n_neighbors=5, weights="distance", metric="minkowski", p=2, n_jobs=-1)),
])
model.fit(X_train, y_train)

# Predict & evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# Save metrics, predictions & model
pd.DataFrame({"Metric": ["MAE", "MSE", "RMSE", "R2 Score"], "Value": [mae, mse, rmse, r2]}).to_csv(
    os.path.join(RESULTS_PATH, "evaluation_metrics.csv"), index=False
)
pd.DataFrame({"Actual MCP": y_test.values, "Predicted MCP": y_pred}).to_csv(
    os.path.join(RESULTS_PATH, "predictions.csv"), index=False
)
joblib.dump(model, os.path.join(RESULTS_PATH, "knn_regression_model.pkl"))

# Prediction & residual plots
plt.figure(figsize=(15, 6))
plt.plot(y_test.values[:500], label="Actual MCP")
plt.plot(y_pred[:500], label="Predicted MCP")
plt.grid(True)
plt.legend(loc="lower left")
save_plot("actual_vs_predicted.png", "KNN: Actual vs Predicted MCP", "15-Minute Test Intervals", "MCP (Rs/MWh)")

plt.figure(figsize=(10, 5))
sns.histplot(y_test.values - y_pred, bins=50, kde=True)
save_plot("residual_distribution.png", "Prediction Error Distribution", "Residual (Actual - Predicted)", "Frequency")

print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f} | R2: {r2:.4f}")
