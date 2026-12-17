import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "supplychain_cleaned.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("Loading cleaned supply chain dataset...")

df = pd.read_csv(INPUT_PATH)

date_col = "order_date_(dateorders)"
target_col = "order_item_quantity"

df[date_col] = pd.to_datetime(
    df[date_col],
    errors="coerce"
)

df[target_col] = pd.to_numeric(
    df[target_col],
    errors="coerce"
)

df = df.dropna(subset=[date_col, target_col])

# --------------------------------------------------
# FILTER RELIABLE FORECASTING PERIOD
# --------------------------------------------------

START_DATE = "2015-01-01"
END_DATE = "2017-09-30"

df = df[
    (df[date_col] >= START_DATE)
    & (df[date_col] < "2017-10-01")
].copy()

print("\nFORECASTING PERIOD")
print("Start:", df[date_col].min())
print("End:  ", df[date_col].max())
print("Records:", len(df))

# --------------------------------------------------
# AGGREGATE DAILY DEMAND
# --------------------------------------------------

df["date"] = df[date_col].dt.normalize()

daily = (
    df.groupby("date")
    .agg(
        total_demand=(target_col, "sum"),
        order_lines=("order_id", "size"),
        unique_orders=("order_id", "nunique")
    )
)

# Include calendar dates with no recorded transactions.
daily = daily.asfreq("D", fill_value=0)

daily.index.name = "date"

# --------------------------------------------------
# ADD TIME FEATURES
# --------------------------------------------------

daily["day_of_week"] = daily.index.dayofweek
daily["day_name"] = daily.index.day_name()
daily["month"] = daily.index.month
daily["year"] = daily.index.year
daily["is_weekend"] = (
    daily["day_of_week"] >= 5
).astype(int)

# --------------------------------------------------
# SAVE DATASET
# --------------------------------------------------

output_path = OUTPUT_DIR / "daily_demand.csv"

daily.to_csv(output_path)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\nDAILY DEMAND DATASET CREATED")

print("Total days:", len(daily))
print("Total units sold:", daily["total_demand"].sum())

print(
    "Average daily demand:",
    round(daily["total_demand"].mean(), 2)
)

print(
    "Minimum daily demand:",
    daily["total_demand"].min()
)

print(
    "Maximum daily demand:",
    daily["total_demand"].max()
)

print(
    "Days with zero demand:",
    (daily["total_demand"] == 0).sum()
)

print("\nFIRST 5 RECORDS")
print(daily.head())

print("\nLAST 5 RECORDS")
print(daily.tail())

print("\nSaved to:", output_path)