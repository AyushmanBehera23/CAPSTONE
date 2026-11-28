
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("data/processed/IEX_COMBINED_2018_2026.csv")

# 2. Prepare timestamp and MCP
df["TimeStamp"] = pd.to_datetime(df["TimeStamp"])

df = df.sort_values("TimeStamp")

# 3. Convert 15-minute MCP into daily average MCP
df = df.set_index("TimeStamp")

daily_mcp = df["MCP (Rs/MWh)"].resample("D").mean()

# 4. Check missing values
daily_mcp = daily_mcp.dropna()

print("Total daily records:", len(daily_mcp))
print("Date range:", daily_mcp.index.min(), "to", daily_mcp.index.max())

# 5. Chronological train-test split (80:20)
split_index = int(len(daily_mcp) * 0.80)

train = daily_mcp.iloc[:split_index]
test = daily_mcp.iloc[split_index:]

print("Training records:", len(train))
print("Testing records:", len(test))

# 6. Build ARIMA model
model = ARIMA(train, order=(2, 1, 2))

model_fit = model.fit()

print(model_fit.summary())

# 7. Forecast test period
forecast = model_fit.forecast(steps=len(test))

# 8. Evaluate model
mae = mean_absolute_error(test, forecast)
rmse = np.sqrt(mean_squared_error(test, forecast))
r2 = r2_score(test, forecast)

print("\nARIMA TEST RESULTS")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

# 9. Save predictions
results = pd.DataFrame({
    "Actual MCP": test.values,
    "Predicted MCP": np.asarray(forecast)
}, index=test.index)

results.to_csv("results/arima_predictions.csv")

# 10. Plot actual vs predicted
plt.figure(figsize=(14, 6))

plt.plot(test.index, test.values, label="Actual MCP")
plt.plot(test.index, forecast.values, label="ARIMA Forecast")

plt.title("ARIMA - Actual vs Predicted Daily IEX MCP")
plt.xlabel("Date")
plt.ylabel("MCP (Rs/MWh)")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("results/arima_actual_vs_predicted.png")
plt.show()

print("\nARIMA experiment completed.")
