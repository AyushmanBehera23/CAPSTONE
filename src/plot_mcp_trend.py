
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv(
    "data/processed/IEX_COMBINED_2018_2026.csv",
    parse_dates=["TimeStamp"]
)

# Set timestamp as index
df = df.set_index("TimeStamp")

# Calculate daily average MCP
daily_mcp = df["MCP (Rs/MWh)"].resample("D").mean()

# Calculate 30-day rolling average
rolling_mcp = daily_mcp.rolling(window=30).mean()

# Create results folder if needed
import os
os.makedirs("results", exist_ok=True)

# Plot graph
plt.figure(figsize=(16, 7))

plt.plot(
    daily_mcp.index,
    daily_mcp,
    linewidth=0.7,
    alpha=0.5,
    label="Daily Average MCP"
)

plt.plot(
    rolling_mcp.index,
    rolling_mcp,
    linewidth=2,
    label="30-Day Rolling Average"
)

plt.title("Indian Electricity Market MCP Price Trend (2018–2026)")
plt.xlabel("Year")
plt.ylabel("MCP (Rs/MWh)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save graph
plt.savefig("results/mcp_daily_trend.png", dpi=300)

plt.show()

print("Graph saved: results/mcp_daily_trend.png")
