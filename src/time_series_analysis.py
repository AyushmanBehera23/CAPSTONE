
import os
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# ---------------------------------------
# 1. SETUP
# ---------------------------------------

os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/processed/IEX_COMBINED_2018_2026.csv")

df["TimeStamp"] = pd.to_datetime(df["TimeStamp"])
df = df.sort_values("TimeStamp")
df = df.set_index("TimeStamp")

mcp = df["MCP (Rs/MWh)"].astype(float)

print("\n========== DATA INFORMATION ==========")
print("Total 15-minute records:", len(mcp))
print("Start date:", mcp.index.min())
print("End date:", mcp.index.max())

# Daily average for long-term trend analysis
daily_mcp = mcp.resample("D").mean().dropna()


# ---------------------------------------
# 2. TREND ANALYSIS
# ---------------------------------------

print("\n========== 1. TREND ANALYSIS ==========")

rolling_mean = daily_mcp.rolling(window=30).mean()

plt.figure(figsize=(14, 6))
plt.plot(daily_mcp.index, daily_mcp, alpha=0.4,
         label="Daily Average MCP")
plt.plot(rolling_mean.index, rolling_mean,
         label="30-Day Rolling Average", linewidth=2)

plt.title("IEX MCP Long-Term Trend Analysis")
plt.xlabel("Date")
plt.ylabel("MCP (Rs/MWh)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("results/tsa_trend_analysis.png")
plt.close()

print("Trend graph saved.")


# ---------------------------------------
# 3. SEASONALITY ANALYSIS
# ---------------------------------------

print("\n========== 2. SEASONALITY ANALYSIS ==========")

# Use a manageable recent continuous period of 15-minute data.
# Period 96 = one day (96 intervals of 15 minutes).

seasonal_data = mcp.loc["2025-01-01":"2025-12-31"]

if len(seasonal_data) < 96 * 14:
    raise ValueError("Not enough observations for seasonal decomposition.")

decomposition = seasonal_decompose(
    seasonal_data,
    model="additive",
    period=96
)

fig = decomposition.plot()
fig.set_size_inches(14, 10)
fig.suptitle("IEX MCP Seasonal Decomposition (15-Minute Data)",
             fontsize=14)
fig.tight_layout()
fig.savefig("results/tsa_seasonal_decomposition.png")
plt.close(fig)

print("Seasonal decomposition graph saved.")
print("Seasonal period: 96 observations (one day).")


# ---------------------------------------
# 4. STATIONARITY TEST (ADF)
# ---------------------------------------

print("\n========== 3. STATIONARITY TEST ==========")

# Test daily average MCP to make the initial statistical
# analysis computationally manageable.

adf_data = daily_mcp

adf_result = adfuller(adf_data, autolag="AIC")

print("ADF Statistic:", adf_result[0])
print("p-value:", adf_result[1])
print("Used Lags:", adf_result[2])
print("Observations:", adf_result[3])

print("Critical Values:")
for key, value in adf_result[4].items():
    print(key, ":", value)

if adf_result[1] < 0.05:
    print("Result: Reject the null hypothesis.")
    print("The series is stationary according to this ADF test.")
else:
    print("Result: Fail to reject the null hypothesis.")
    print("The series is non-stationary according to this ADF test.")


# ---------------------------------------
# 5. ACF AND PACF ANALYSIS
# ---------------------------------------

print("\n========== 4. ACF AND PACF ANALYSIS ==========")

# Use daily average MCP for manageable initial ACF/PACF plots.

fig, axes = plt.subplots(2, 1, figsize=(14, 9))

plot_acf(adf_data, lags=60, ax=axes[0])
axes[0].set_title("Autocorrelation Function (ACF)")

plot_pacf(adf_data, lags=60, method="ywm", ax=axes[1])
axes[1].set_title("Partial Autocorrelation Function (PACF)")

plt.tight_layout()
plt.savefig("results/tsa_acf_pacf.png")
plt.close()

print("ACF and PACF graphs saved.")


# ---------------------------------------
# 6. SAVE STATISTICAL RESULTS
# ---------------------------------------

summary = pd.DataFrame({
    "Metric": [
        "Total 15-minute records",
        "Daily observations",
        "ADF Statistic",
        "ADF p-value",
        "ADF Used Lags",
        "ADF Observations"
    ],
    "Value": [
        len(mcp),
        len(daily_mcp),
        adf_result[0],
        adf_result[1],
        adf_result[2],
        adf_result[3]
    ]
})

summary.to_csv("results/tsa_statistical_summary.csv", index=False)

print("\n========== COMPLETED ==========")
print("All four time series analyses completed.")
print("Check the results folder for graphs and statistical results.")
