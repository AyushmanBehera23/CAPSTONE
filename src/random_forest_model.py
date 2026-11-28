
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data/processed/IEX_COMBINED_2018_2026.csv")

# 2. Prepare timestamp and sort data
df["TimeStamp"] = pd.to_datetime(df["TimeStamp"])
df = df.sort_values("TimeStamp").reset_index(drop=True)

# 3. Select target column
target = "MCP (Rs/MWh)"
df[target] = pd.to_numeric(df[target], errors="coerce")

# 4. Create historical price features
df["lag_1"] = df[target].shift(1)
df["lag_4"] = df[target].shift(4)
df["lag_96"] = df[target].shift(96)
df["lag_672"] = df[target].shift(672)

# 5. Create time-based features
df["hour"] = df["TimeStamp"].dt.hour
df["minute"] = df["TimeStamp"].dt.minute
df["day_of_week"] = df["TimeStamp"].dt.day_of_week
df["month"] = df["TimeStamp"].dt.month
df["interval"] = df["hour"] * 4 + df["minute"] // 15

# 6. Predict the next 15-minute MCP
df["target_next"] = df[target].shift(-1)

features = [
    "lag_1",
    "lag_4",
    "lag_96",
    "lag_672",
    "hour",
    "minute",
    "day_of_week",
    "month",
    "interval"
]

# 7. Remove rows with missing feature or target values
df = df.dropna(subset=features + ["target_next"]).reset_index(drop=True)

X = df[features]
y = df["target_next"]

# 8. Chronological train-validation-test split
n = len(df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# 9. Train Random Forest
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=2,
    n_jobs=-1,
    random_state=42
)

print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# 10. Evaluate on validation data
val_predictions = model.predict(X_val)

print("\nVALIDATION RESULTS")
print("MAE:", mean_absolute_error(y_val, val_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_val, val_predictions)))
print("R2 Score:", r2_score(y_val, val_predictions))

# 11. Final evaluation on test data
test_predictions = model.predict(X_test)

print("\nTEST RESULTS")
print("MAE:", mean_absolute_error(y_test, test_predictions))
print("RMSE:", np.sqrt(mean_squared_error(y_test, test_predictions)))
print("R2 Score:", r2_score(y_test, test_predictions))

# 12. Save predictions
results = pd.DataFrame({
    "Actual MCP": y_test.values,
    "Predicted MCP": test_predictions
})

results.to_csv("results/random_forest_predictions.csv", index=False)

# 13. Save trained model
import joblib
joblib.dump(model, "models/random_forest_mcp.pkl")

print("\nModel saved successfully.")
print("Predictions saved successfully.")
