
import pandas as pd
from pathlib import Path

files = [
    Path("data/raw/DAM_2018_2024.xlsx"),
    Path("data/raw/IEX_SEP2024_NOV2026.xlsx")
]

for file in files:
    print("\n" + "=" * 65)
    print("FILE:", file.name)
    print("=" * 65)

    if not file.exists():
        print("File not found!")
        continue

    df = pd.read_excel(file)

    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 records:")
    print(df.head())

    print("\nLast 5 records:")
    print(df.tail())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    # Identify timestamp column
    timestamp_col = next(
        (col for col in df.columns
         if "timestamp" in col.lower() or "date" in col.lower()),
        None
    )

    if timestamp_col:
        dates = pd.to_datetime(
            df[timestamp_col], errors="coerce"
        )

        print("\nDate range:")
        print("Start:", dates.min())
        print("End:", dates.max())

        print("\nInvalid timestamps:", dates.isna().sum())

    # Identify MCP column
    mcp_col = next(
        (col for col in df.columns if "mcp" in col.lower()),
        None
    )

    if mcp_col:
        print("\nMCP statistics:")
        print(df[mcp_col].describe())

print("\nINSPECTION COMPLETED")
