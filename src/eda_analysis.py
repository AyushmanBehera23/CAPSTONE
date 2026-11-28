
import pandas as pd

# Load the combined IEX dataset
df = pd.read_csv(
    "data/processed/IEX_COMBINED_2018_2026.csv",
    parse_dates=["TimeStamp"]
)

# Correct MCP column name
mcp = "MCP (Rs/MWh)"

print("\n========== MCP PRICE STATISTICS ==========")

print("Total records:", len(df))
print("Average MCP:", round(df[mcp].mean(), 2))
print("Median MCP:", round(df[mcp].median(), 2))
print("Minimum MCP:", round(df[mcp].min(), 2))
print("Maximum MCP:", round(df[mcp].max(), 2))
print("Standard deviation:", round(df[mcp].std(), 2))

print("\n========== TOP 10 HIGHEST MCP PRICES ==========")

highest = df.nlargest(10, mcp)[["TimeStamp", mcp]]
print(highest.to_string(index=False))

print("\n========== TOP 10 LOWEST MCP PRICES ==========")

lowest = df.nsmallest(10, mcp)[["TimeStamp", mcp]]
print(lowest.to_string(index=False))
