
import pandas as pd
from pathlib import Path

RAW = Path("data/raw")
OUTPUT = Path("data/processed")
OUTPUT.mkdir(parents=True, exist_ok=True)

# Standard column names
columns = [
    "TimeStamp",
    "Purchase Bid (MW)",
    "Sell Bid (MW)",
    "MCV (MW)",
    "Final Scheduled Volume (MW)",
    "MCP (Rs/MWh)"
]

# -----------------------------------
# DATASET 1: DAM 2018–2024
# -----------------------------------

print("Loading first dataset...")

dam = pd.read_excel(RAW / "DAM_2018_2024.xlsx")

dam = dam[
    [
        "TimeStamp",
        "Purchase Bid (MW)",
        "Sell Bid (MW)",
        "MCV (MW)",
        "Final Scheduled Volume (MW)",
        "MCP (Rs/MWh) *"
    ]
].copy()

dam.columns = columns

dam["TimeStamp"] = pd.to_datetime(
    dam["TimeStamp"], errors="coerce"
)

# -----------------------------------
# DATASET 2: IEX SEP 2024–NOV 2026
# -----------------------------------

print("Loading second dataset...")

iex = pd.read_excel(
    RAW / "IEX_SEP2024_NOV2026.xlsx",
    header=4
)

iex = iex.rename(columns={
    "Date": "Date",
    "Time Block": "Time Block",
    "Purchase Bid (MW)": "Purchase Bid (MW)",
    "Sell Bid (MW)": "Sell Bid (MW)",
    "MCV (MW)": "MCV (MW)",
    "Final Scheduled Volume (MW)": "Final Scheduled Volume (MW)",
    "MCP (Rs/MWh) *": "MCP (Rs/MWh)"
})

# Keep only actual 15-minute records.
iex = iex[
    iex["Time Block"].astype(str).str.match(
        r"^\d{2}:\d{2}\s*-\s*\d{2}:\d{2}$",
        na=False
    )
].copy()

iex["TimeStamp"] = pd.to_datetime(
    iex["Date"].astype(str).str.strip()
    + " "
    + iex["Time Block"].astype(str).str.strip().str[:5],
    format="%d-%m-%Y %H:%M",
    errors="coerce"
)

iex = iex[columns].copy()

# -----------------------------------
# COMBINE DATASETS
# -----------------------------------

print("Combining datasets...")

combined = pd.concat(
    [dam, iex],
    ignore_index=True
)

# Convert numeric columns
numeric_columns = [
    "Purchase Bid (MW)",
    "Sell Bid (MW)",
    "MCV (MW)",
    "Final Scheduled Volume (MW)",
    "MCP (Rs/MWh)"
]

for col in numeric_columns:
    combined[col] = pd.to_numeric(
        combined[col], errors="coerce"
    )

# Remove invalid records
combined = combined.dropna(
    subset=["TimeStamp", "MCP (Rs/MWh)"]
)

# Sort chronologically
combined = combined.sort_values("TimeStamp")

# Detect duplicate timestamps
duplicates = combined.duplicated(
    subset=["TimeStamp"], keep=False
)

print("\nDuplicate timestamp records:", duplicates.sum())

if duplicates.any():
    print("Duplicate examples:")
    print(
        combined.loc[duplicates]
        .sort_values("TimeStamp")
        .head(10)
    )

# Do not silently discard conflicting timestamps.
combined = combined.drop_duplicates(
    subset=["TimeStamp"],
    keep="first"
)

# Save cleaned output
output_file = OUTPUT / "IEX_COMBINED_2018_2026.csv"

combined.to_csv(output_file, index=False)

# -----------------------------------
# SUMMARY
# -----------------------------------

print("\n========== CLEANING SUMMARY ==========")

print("Final records:", len(combined))
print("Start date:", combined["TimeStamp"].min())
print("End date:", combined["TimeStamp"].max())

print("\nMissing values:")
print(combined.isnull().sum())

print("\nMCP statistics:")
print(combined["MCP (Rs/MWh)"].describe())

print("\nSaved file:", output_file)

print("\nCLEANING COMPLETED")
