
import pandas as pd
from pathlib import Path

file = Path("data/processed/IEX_COMBINED_2018_2026.csv")

df = pd.read_csv(file, parse_dates=["TimeStamp"])

print("\n========== TIMESTAMP VALIDATION ==========")

# Sort timestamps
df = df.sort_values("TimeStamp")

# Check duplicate timestamps
print("Duplicate timestamps:", df["TimeStamp"].duplicated().sum())

# Generate all expected 15-minute timestamps
expected = pd.date_range(
    start=df["TimeStamp"].min(),
    end=df["TimeStamp"].max(),
    freq="15min"
)

actual = pd.DatetimeIndex(df["TimeStamp"])

# Find missing and unexpected timestamps
missing = expected.difference(actual)
unexpected = actual.difference(expected)

print("Expected intervals:", len(expected))
print("Actual intervals:", len(actual))
print("Missing intervals:", len(missing))
print("Unexpected intervals:", len(unexpected))

if len(missing) > 0:
    print("\nFirst 20 missing timestamps:")
    print(missing[:20])

if len(unexpected) > 0:
    print("\nFirst 20 unexpected timestamps:")
    print(unexpected[:20])

# Check daily record counts
df["Date"] = df["TimeStamp"].dt.date

daily_counts = df.groupby("Date").size()

print("\n========== DAILY RECORD VALIDATION ==========")
print("Number of days:", len(daily_counts))
print("Minimum records in a day:", daily_counts.min())
print("Maximum records in a day:", daily_counts.max())

incomplete_days = daily_counts[daily_counts != 96]

print("Days without exactly 96 records:", len(incomplete_days))

if not incomplete_days.empty:
    print("\nIncomplete days:")
    print(incomplete_days.head(20))

# Check timestamp intervals
intervals = df["TimeStamp"].diff()

print("\n========== INTERVAL DISTRIBUTION ==========")
print(intervals.value_counts().head())

# Final result
print("\n========== VALIDATION RESULT ==========")

if (
    len(missing) == 0
    and len(unexpected) == 0
    and df["TimeStamp"].is_unique
    and len(incomplete_days) == 0
):
    print("SUCCESS: All timestamps are continuous at 15-minute intervals.")
else:
    print("WARNING: Data quality issues require investigation.")

print("\nVALIDATION COMPLETED")
