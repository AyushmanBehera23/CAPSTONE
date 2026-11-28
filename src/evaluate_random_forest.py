
import pandas as pd
import matplotlib.pyplot as plt

# Load test predictions
df = pd.read_csv("results/random_forest_predictions.csv")

# Display sample predictions
print("\nFIRST 10 PREDICTIONS")
print(df.head(10).round(2))

# Calculate prediction errors
df["Error"] = df["Actual MCP"] - df["Predicted MCP"]
df["Absolute Error"] = df["Error"].abs()

print("\nERROR ANALYSIS")
print("Mean absolute error:", round(df["Absolute Error"].mean(), 2))
print("Maximum absolute error:", round(df["Absolute Error"].max(), 2))

# Plot a sample of 500 test observations
sample = df.head(500)

plt.figure(figsize=(14, 6))
plt.plot(sample["Actual MCP"].values, label="Actual MCP")
plt.plot(sample["Predicted MCP"].values, label="Predicted MCP")

plt.title("Random Forest: Actual vs Predicted MCP")
plt.xlabel("15-Minute Test Intervals")
plt.ylabel("MCP (Rs/MWh)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/random_forest_actual_vs_predicted.png", dpi=300)
plt.show()

print("\nGraph saved in results folder.")

from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Persistence baseline:
# Next interval price = current interval price
# lag_1 is the current MCP used to predict target_next.

# Reload the original dataset and recreate the test target/features
original = pd.read_csv("data/processed/IEX_COMBINED_2018_2026.csv")
original["TimeStamp"] = pd.to_datetime(original["TimeStamp"])
original = original.sort_values("TimeStamp").reset_index(drop=True)

target = "MCP (Rs/MWh)"

original["lag_1"] = original[target].shift(1)
original["lag_4"] = original[target].shift(4)
original["lag_96"] = original[target].shift(96)
original["lag_672"] = original[target].shift(672)
original["target_next"] = original[target].shift(-1)

features = [
    "lag_1", "lag_4", "lag_96", "lag_672"
]

original = original.dropna(
    subset=features + ["target_next"]
).reset_index(drop=True)

# Match the same chronological test split
test_start = int(len(original) * 0.85)
test_data = original.iloc[test_start:]

actual = test_data["target_next"]
baseline_predictions = test_data["lag_1"]

print("\nPERSISTENCE BASELINE RESULTS")
print("MAE:", mean_absolute_error(actual, baseline_predictions))
print(
    "RMSE:",
    np.sqrt(mean_squared_error(actual, baseline_predictions))
)
